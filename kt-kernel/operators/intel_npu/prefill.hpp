// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>

struct GeneralMOEConfig;

namespace kt::intel_npu {

enum class Profile { Vnni, Xmx };

// Borrowed VNNI BufferB or XMX blocked views (gate, up, down). The local layer
// owns the storage and must keep it alive until the last forward completes.
struct PackedProjection {
  const void* codes;
  const float* scales;
  bool blocked = false;  // XMX: [N/16, K/8 or K/group, 16]
};
using PackedExpert = std::array<PackedProjection, 3>;
using PackedLookup = std::function<PackedExpert(int)>;

// One shared pool of static-capacity OpenVINO requests.
class Prefill {
 public:
  static constexpr int rows = 2048;
  static constexpr int topk = 8;
  static constexpr bool hot_rows(int n) { return n == 512 || n == 1024 || n == rows; }
  using ParallelFor = std::function<void(int, const std::function<void(int)>&)>;
  explicit Prefill(const GeneralMOEConfig& config, Profile profile);
  ~Prefill();
  Prefill(const Prefill&) = delete;
  Prefill& operator=(const Prefill&) = delete;

  void load_weights(const GeneralMOEConfig& config, const PackedLookup& packed);
  // Returns false if the caller must compute all routes locally. The input
  // and routing arrays remain untouched even if device inference fails.
  bool run(const int64_t* ids, const float* scores, const uint16_t* input, float* local_output, uint16_t* output,
           const uint8_t* gpu_mask, const std::function<void(const int64_t*)>& local_forward, int tokens,
           const ParallelFor& parallel);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace kt::intel_npu
