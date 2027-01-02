import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.5, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]
AMX_MOE_HEADER = KT_KERNEL_ROOT / "operators" / "amx" / "moe.hpp"
AMX_AWQ_MOE_HEADER = KT_KERNEL_ROOT / "operators" / "amx" / "awq-moe.hpp"
MOE_KERNEL_HEADER = KT_KERNEL_ROOT / "operators" / "moe_kernel" / "moe.hpp"


def _extract_method_body(source: str, method_signature_regex: str) -> str:
    match = re.search(method_signature_regex, source)
    if match is None:
        raise AssertionError(f"Could not find {method_signature_regex}")
    brace_open = source.find("{", match.end() - 1)
    if brace_open < 0:
        raise AssertionError(f"Missing opening brace for {method_signature_regex}")
    depth = 0
    for idx in range(brace_open, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[match.start() : idx + 1]
    raise AssertionError(f"Unclosed method body for {method_signature_regex}")


class TestAmxOnlineQuantPhysicalToLogicalMap(unittest.TestCase):
    def test_online_quant_writes_physical_slot_from_mapped_logical_source(self):
        for header in (AMX_MOE_HEADER, AMX_AWQ_MOE_HEADER, MOE_KERNEL_HEADER):
            body = _extract_method_body(header.read_text(encoding="utf-8"), r"void\s+load_weights\s*\(\s*\)\s*\{")
            self.assertNotIn("gate_bb_[logical_expert_id]", body, msg=f"logical slot destination in {header.name}")
            self.assertNotIn("up_bb_[logical_expert_id]", body, msg=f"logical slot destination in {header.name}")
            self.assertNotIn("down_bb_[logical_expert_id]", body, msg=f"logical slot destination in {header.name}")
            self.assertIn("gate_bb_[expert_idx]->from_mat(", body, msg=f"missing physical gate_bb_ in {header.name}")
            self.assertIn("up_bb_[expert_idx]->from_mat(", body, msg=f"missing physical up_bb_ in {header.name}")
            self.assertIn("down_bb_[expert_idx]->from_mat(", body, msg=f"missing physical down_bb_ in {header.name}")

        for header in (AMX_MOE_HEADER, MOE_KERNEL_HEADER):
            body = _extract_method_body(header.read_text(encoding="utf-8"), r"void\s+load_weights\s*\(\s*\)\s*\{")
            self.assertNotIn(
                "expert_idx = expert_map(physical_to_logical_map, expert_idx);",
                body,
                msg=f"save block overwrote physical expert_idx in {header.name}",
            )
            self.assertRegex(
                body,
                r'write_weights\(prefix,\s*"_up_",\s*\(char\*\)up_bb_\[expert_idx\]->b(?:_pack\[0\])?,\s*logical_expert_id,',
            )
            self.assertRegex(
                body,
                r'write_weights\(prefix,\s*"_gate_",\s*\(char\*\)gate_bb_\[expert_idx\]->b(?:_pack\[0\])?,\s*logical_expert_id,',
            )
            self.assertRegex(
                body,
                r'write_weights\(prefix,\s*"_down_",\s*\(char\*\)down_bb_\[expert_idx\]->b(?:_pack\[0\])?,\s*logical_expert_id,',
            )

    def test_native_cpp_load_weights_permutation_redundant_map_and_save_load_roundtrip(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            return

        amx_body = _extract_method_body(
            AMX_MOE_HEADER.read_text(encoding="utf-8"), r"void\s+load_weights\s*\(\s*\)\s*\{"
        )

        harness = f"""
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using ggml_bf16_t = uint16_t;
#define expert_map(m, x) ((m) != nullptr ? (m)[(x)] : static_cast<uint64_t>(x))

struct FakeSubpool {{
  void do_work_stealing_job(int n, std::nullptr_t, std::function<void(int)> fn, std::nullptr_t) {{
    for (int i = 0; i < n; ++i) fn(i);
  }}
  void do_work_stealing_job(int n, std::function<void(int)> fn) {{
    for (int i = 0; i < n; ++i) fn(i);
  }}
}};

struct FakePool {{
  FakeSubpool sub;
  FakeSubpool* get_subpool(int) {{ return &sub; }}
}};

struct FakeTraits {{
  struct BufferB {{
    static constexpr bool SCALE = true;
    std::vector<ggml_bf16_t> storage;
    std::vector<float> scales;
    ggml_bf16_t* b = nullptr;
    float* d = nullptr;
    size_t elems = 0;

    BufferB(size_t rows, size_t cols) : storage(rows * cols + cols * 2, 0xFFFF), scales(rows, 1.0f), elems(rows * cols) {{
      b = storage.data();
      d = scales.data();
    }}
    static size_t required_size(size_t rows, size_t cols) {{
      return rows * cols * sizeof(ggml_bf16_t) + rows * sizeof(float);
    }}
    void from_mat(ggml_bf16_t* src, int ith, int nth) {{
      size_t chunk = elems / static_cast<size_t>(nth);
      size_t start = static_cast<size_t>(ith) * chunk;
      size_t end = (ith + 1 == nth) ? elems : start + chunk;
      std::memcpy(b + start, src + start, (end - start) * sizeof(ggml_bf16_t));
    }}
  }};
  static int recommended_nth(int) {{ return 2; }}
}};

struct FakeConfig {{
  FakePool* pool = nullptr;
  const void* physical_to_logical_map = nullptr;
  std::vector<std::vector<void*>> gate_projs, up_projs, down_projs;
  std::vector<std::vector<void*>> gate_scales, up_scales, down_scales;
  int expert_num = 3;
  int hidden_size = 4;
  int intermediate_size = 4;
  int layer_idx = 0;
  std::string path = "fake";
  bool load = false;
  bool save = false;
  void* gate_proj = nullptr;
  void* up_proj = nullptr;
  void* down_proj = nullptr;
}};

template <typename T>
struct HarnessMoE {{
  FakeConfig config_;
  int tp_part_idx = 0;
  std::vector<std::unique_ptr<typename T::BufferB>> gate_bb_, up_bb_, down_bb_;
  std::map<std::pair<std::string, uint64_t>, std::vector<char>> disk;
  std::map<std::pair<std::string, uint64_t>, int> write_counts;

  HarnessMoE(FakeConfig cfg) : config_(cfg) {{
    for (int e = 0; e < config_.expert_num; ++e) {{
      gate_bb_.push_back(std::make_unique<typename T::BufferB>(config_.intermediate_size, config_.hidden_size));
      up_bb_.push_back(std::make_unique<typename T::BufferB>(config_.intermediate_size, config_.hidden_size));
      down_bb_.push_back(std::make_unique<typename T::BufferB>(config_.hidden_size, config_.intermediate_size));
    }}
  }}

  void write_weights(const std::filesystem::path&, const std::string& tag, char* src, uint64_t expert_id, size_t size,
                     size_t) {{
    auto key = std::make_pair(tag, expert_id);
    write_counts[key] += 1;
    disk[key].assign(src, src + size);
  }}

  std::string read_weights(const std::filesystem::path&, const std::string& tag, char* dst, uint64_t expert_id,
                           size_t size, size_t, uint8_t, uint8_t) {{
    auto it = disk.find(std::make_pair(tag, expert_id));
    if (it == disk.end()) return "missing";
    std::memcpy(dst, it->second.data(), size);
    return "";
  }}

  {amx_body}
}};

int main() {{
  FakePool pool;
  const int E = 3, H = 4, I = 4;
  std::vector<ggml_bf16_t> gate(E * I * H), up(E * I * H), down(E * H * I);
  for (int e = 0; e < E; ++e) {{
    for (int k = 0; k < I * H; ++k) {{
      gate[e * I * H + k] = static_cast<ggml_bf16_t>(100 * (e + 1) + k);
      up[e * I * H + k] = static_cast<ggml_bf16_t>(200 * (e + 1) + k);
      down[e * H * I + k] = static_cast<ggml_bf16_t>(300 * (e + 1) + k);
    }}
  }}

  // 1. Non-identity permutation [1, 2, 0] + save
  uint64_t perm[3] = {{1, 2, 0}};
  FakeConfig cfg;
  cfg.pool = &pool;
  cfg.physical_to_logical_map = perm;
  cfg.gate_proj = gate.data();
  cfg.up_proj = up.data();
  cfg.down_proj = down.data();
  cfg.save = true;

  HarnessMoE<FakeTraits> online(cfg);
  online.load_weights();

  for (int phys = 0; phys < E; ++phys) {{
    uint64_t logi = perm[phys];
    for (int k = 0; k < I * H; ++k) {{
      if (online.gate_bb_[phys]->b[k] != gate[logi * I * H + k]) return 10 + phys;
      if (online.up_bb_[phys]->b[k] != up[logi * I * H + k]) return 20 + phys;
      if (online.down_bb_[phys]->b[k] != down[logi * H * I + k]) return 30 + phys;
    }}
  }}

  // 2. Reload saved logical expert files under a different permutation [2, 0, 1]
  uint64_t perm2[3] = {{2, 0, 1}};
  FakeConfig load_cfg = cfg;
  load_cfg.physical_to_logical_map = perm2;
  load_cfg.load = true;
  load_cfg.save = false;
  HarnessMoE<FakeTraits> reloaded(load_cfg);
  reloaded.disk = online.disk;
  reloaded.load_weights();

  for (int phys = 0; phys < E; ++phys) {{
    uint64_t logi = perm2[phys];
    for (int k = 0; k < I * H; ++k) {{
      if (reloaded.gate_bb_[phys]->b[k] != gate[logi * I * H + k]) return 40 + phys;
      if (reloaded.up_bb_[phys]->b[k] != up[logi * I * H + k]) return 50 + phys;
      if (reloaded.down_bb_[phys]->b[k] != down[logi * H * I + k]) return 60 + phys;
    }}
  }}

  // 3. Redundant EPLB map [2, 2, 0] populates both duplicate physical slots and writes logical 2 once
  uint64_t eplb[3] = {{2, 2, 0}};
  FakeConfig eplb_cfg = cfg;
  eplb_cfg.physical_to_logical_map = eplb;
  HarnessMoE<FakeTraits> eplb_moe(eplb_cfg);
  eplb_moe.load_weights();
  for (int phys = 0; phys < E; ++phys) {{
    uint64_t logi = eplb[phys];
    if (eplb_moe.gate_bb_[phys]->b[0] != gate[logi * I * H]) return 70 + phys;
    if (eplb_moe.up_bb_[phys]->b[0] != up[logi * I * H]) return 80 + phys;
    if (eplb_moe.down_bb_[phys]->b[0] != down[logi * H * I]) return 90 + phys;
  }}
  if (eplb_moe.write_counts[{{"_gate_", 2}}] != 1) return 95;
  if (eplb_moe.write_counts[{{"_up_", 2}}] != 1) return 96;
  if (eplb_moe.write_counts[{{"_down_", 2}}] != 1) return 97;
  return 0;
}}
"""
        with TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "harness.cpp"
            exe_path = Path(tmp) / ("harness.exe" if os.name == "nt" else "harness")
            src_path.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                [cxx, "-std=c++17", "-O2", str(src_path), "-o", str(exe_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, msg=comp.stderr)
            run = subprocess.run([str(exe_path)], check=False, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=f"rc={run.returncode} stderr={run.stderr}")


if __name__ == "__main__":
    unittest.main()
