#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Usage: $0 [SUBCOMMAND] [BUILD_OPTIONS]

Two-step installation in one file. Choose a subcommand:

SUBCOMMANDS:
  deps            Install system prerequisites only
  build           Build and install kt-kernel (no dependency install)
  all             Run deps then build (default when no subcommand)
  -h, --help      Show this help message

BUILD_OPTIONS (for "build" or "all"):
  (none)          Auto-detect CPU and configure automatically (recommended)
  --manual        Skip auto-detection, use manual configuration (see below)
  --no-clean      Do not delete local build/ before building (default cleans)

AUTO-DETECTION (Default):
  The script will automatically detect your CPU and use ALL available features:
  - CPUINFER_CPU_INSTRUCT = NATIVE (uses -march=native)
  - CPUINFER_ENABLE_AMX   = ON/OFF (based on detection)
  - CPUINFER_ENABLE_AVX512_VNNI = ON/OFF (with fallback if OFF)
  - CPUINFER_ENABLE_AVX512_BF16 = ON/OFF (with fallback if OFF)
  - CPUINFER_ENABLE_AVX512_VBMI = ON/OFF (required for FP8 MoE)

  ✓ Best performance on YOUR machine
  ✗ Binary may NOT work on different/older CPUs

  Use this when: Installing for local use only

MANUAL CONFIGURATION:
  Use --manual flag when building for DISTRIBUTION or different machines.
  Set these environment variables before running:

  CPUINFER_CPU_INSTRUCT   - Target CPU instruction set
                            Options: AVX512, AVX2, FANCY, NATIVE
  CPUINFER_ENABLE_AMX     - Enable Intel AMX support
                            Options: ON, OFF

Distribution examples (portable binaries):

┌──────────────────────────────────────────────────────────────────────────┐
│ Configuration          │ Target CPUs              │ Use Case             │
├────────────────────────┼──────────────────────────┼──────────────────────┤
│ AVX512 + AMX=OFF       │ Skylake-X, Ice Lake,     │ General distribution │
│                        │ Cascade Lake, Zen 4      │ (recommended)        │
├────────────────────────┼──────────────────────────┼──────────────────────┤
│ AVX2 + AMX=OFF         │ Haswell (2013) and newer │ Maximum compatibility│
├────────────────────────┼──────────────────────────┼──────────────────────┤
│ FANCY + AMX=OFF        │ Ice Lake+, Zen 4+        │ Modern CPUs only     │
│                        │ (with full AVX512 ext)   │                      │
└────────────────────────┴──────────────────────────┴──────────────────────┘

  Use this when: Building Docker images, PyPI packages, or deploying to clusters

  Example: Build for general distribution
    export CPUINFER_CPU_INSTRUCT=AVX512
    export CPUINFER_ENABLE_AMX=OFF
    $0 build --manual
    # Result: Works on any CPU with AVX512 (2017+)

  Example: Build for maximum compatibility
    export CPUINFER_CPU_INSTRUCT=AVX2
    export CPUINFER_ENABLE_AMX=OFF
    $0 build --manual
    # Result: Works on any CPU with AVX2 (2013+)

Optional variables (with defaults):
  CPUINFER_BUILD_TYPE=Release           Build type (Debug/RelWithDebInfo/Release)
  CPUINFER_PARALLEL=8                   Number of parallel build jobs
  CPUINFER_VERBOSE=1                    Verbose build output (0/1)
  CPUINFER_ENABLE_AVX512_VNNI=ON/OFF    Override VNNI detection (auto if unset)
  CPUINFER_ENABLE_AVX512_BF16=ON/OFF    Override BF16 detection (auto if unset)
  CPUINFER_ENABLE_AVX512_VBMI=ON/OFF    Override VBMI detection (auto if unset)
  CPUINFER_ENABLE_CPPTRACE=ON/OFF       Enable native crash tracing (default OFF)
  CPUINFER_PIP_NO_DEPS=0/1              Install the built wheel without changing the image's Python stack
  CPUINFER_USE_XPU=0/1                  Intel XPU (torch.xpu) SYCL/Level Zero stream bridge (auto-detected if unset)
  CPUINFER_SYCL_ROOT=/path              oneAPI compiler root with include/sycl/sycl.hpp (if setvars.sh is not sourced)

Software Fallback Support:
  ✓ If VNNI not available: Uses AVX512BW fallback (2-3x slower but works)
  ✓ If BF16 not available: Uses AVX512F fallback (5-10x slower but works)
  → Old CPUs with only AVX512F+BW can run all code (slower but functional)

EOF
  exit 1
}

install_dependencies() {
  echo "Checking and installing system dependencies..."
  if [ "${CPUINFER_USE_SYCL:-0}" = "1" ] && command -v cmake >/dev/null 2>&1 && command -v pkg-config >/dev/null 2>&1 && pkg-config --exists hwloc numa; then
    echo "CMake, hwloc and NUMA development dependencies are already installed."
    return 0
  fi

  # Determine if we need to use sudo
  SUDO=""
  if [ "${EUID:-0}" -ne 0 ]; then
    if command -v sudo &> /dev/null; then
      SUDO="sudo"
    else
      echo "Warning: Not running as root and sudo not found. Package installation may fail."
      echo "Please run as root or install sudo."
    fi
  fi

  if command -v conda &> /dev/null; then
    echo "Installing cmake via conda..."
    conda install -y cmake
  else
    echo "Warning: conda not found. Skipping cmake installation via conda."
    echo "Please install conda or manually install cmake."
  fi

  # Detect OS type
  if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$ID
  elif [ -f /etc/debian_version ]; then
    OS="debian"
  elif [ -f /etc/redhat-release ]; then
    OS="rhel"
  else
    echo "Warning: Unable to detect OS type. Skipping dependency installation."
    return 0
  fi

  # Install dependencies based on OS
  case "$OS" in
    debian|ubuntu|linuxmint|pop)
      echo "Detected Debian-based system. Installing libhwloc-dev, libnuma-dev and pkg-config..."
      $SUDO apt update
      $SUDO apt install -y libhwloc-dev libnuma-dev pkg-config
      ;;
    fedora|rhel|centos|rocky|almalinux)
      echo "Detected Red Hat-based system. Installing hwloc-devel, numactl-devel and pkgconfig..."
      $SUDO dnf install -y hwloc-devel numactl-devel pkgconfig || $SUDO yum install -y hwloc-devel numactl-devel pkgconfig
      ;;
    arch|manjaro)
      echo "Detected Arch-based system. Installing hwloc, numactl and pkgconf..."
      $SUDO pacman -S --noconfirm hwloc numactl pkgconf
      ;;
    opensuse*|sles)
      echo "Detected openSUSE-based system. Installing hwloc-devel, libnuma-devel and pkg-config..."
      $SUDO zypper install -y hwloc-devel libnuma-devel pkg-config
      ;;
    *)
      echo "Warning: Unsupported OS '$OS'. Please manually install libhwloc-dev, libnuma-dev and pkg-config."
      ;;
  esac
}

# Function to detect ARM (aarch64) features from /proc/cpuinfo "Features:" line.
# Returns: "has_dotprod has_fp16 has_sve has_bf16 has_i8mm" (space-separated 0/1 values).
detect_arm_features() {
  local has_dotprod=0 has_fp16=0 has_sve=0 has_bf16=0 has_i8mm=0
  if [ -f /proc/cpuinfo ]; then
    local feats
    feats=$(grep -m1 -E "^Features\s*:" /proc/cpuinfo | tr ' ' '\n')
    echo "$feats" | grep -qE "^asimddp$" && has_dotprod=1
    echo "$feats" | grep -qE "^(asimdhp|fphp)$" && has_fp16=1
    echo "$feats" | grep -qE "^sve$" && has_sve=1
    echo "$feats" | grep -qE "^bf16$" && has_bf16=1
    echo "$feats" | grep -qE "^i8mm$" && has_i8mm=1
  fi
  echo "$has_dotprod $has_fp16 $has_sve $has_bf16 $has_i8mm"
}

# Detect Ascend CANN install. Echoes the toolkit root if found, else empty.
detect_cann_root() {
  for cand in "${ASCEND_TOOLKIT_HOME:-}" "${CANN_HOME:-}" "/usr/local/Ascend/ascend-toolkit/latest"; do
    if [ -n "$cand" ] && [ -f "$cand/include/acl/acl_rt.h" ]; then
      echo "$cand"
      return 0
    fi
  done
  echo ""
}

# Detect an Intel XPU in the active Python env: returns 0 iff torch.xpu.is_available() is true.
# Missing torch, a CPU-only torch, no device, or a hung probe all count as "not detected".
detect_torch_xpu() {
  local probe="import sys, torch; sys.exit(0 if getattr(torch, 'xpu', None) and torch.xpu.is_available() else 1)"
  if command -v timeout &> /dev/null; then
    timeout 120 python3 -c "$probe" > /dev/null 2>&1
  else
    python3 -c "$probe" > /dev/null 2>&1
  fi
}

# Prints 1, 0 or nothing for the variable named $1, reading it the way setup.py's _env_get_bool()
# does (surrounding whitespace ignored, case-insensitive); nothing means unset or unrecognised.
env_bool() {
  local value
  eval "value=\${$1:-}"
  value="$(printf '%s' "$value" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' | tr '[:upper:]' '[:lower:]')"
  case "$value" in
    1|on|true|yes|y|enable|enabled) echo 1 ;;
    0|off|false|no|n|disable|disabled) echo 0 ;;
  esac
}

# What CMAKE_ARGS sets the CMake option $1 to: 1, 0, or nothing if it does not set it. Same rule as
# setup.py's _cmake_args_bool(): -D<option>[:TYPE]=<value> or -D <option>=<value>, the last one wins,
# falsy as CMake's if() sees it.
cmake_args_bool() {
  local option="$1" value="" prev="" token name raw
  local -a tokens=()
  # -d '': the whole value, newlines included (they separate arguments, as in setup.py's split()).
  read -r -d '' -a tokens <<< "${CMAKE_ARGS:-}" || true
  for token in ${tokens[@]+"${tokens[@]}"}; do
    if [ "$prev" = "-D" ]; then token="-D$token"; fi
    prev="$token"
    case "$token" in -D?*=*) ;; *) continue ;; esac
    name="${token#-D}"; raw="${name#*=}"; name="${name%%=*}"; name="${name%%:*}"
    [ "$name" = "$option" ] || continue
    raw="$(printf '%s' "$raw" | tr '[:lower:]' '[:upper:]')"
    case "$raw" in
      ""|0|OFF|NO|FALSE|N|IGNORE|NOTFOUND|*-NOTFOUND) value=0 ;;
      *) value=1 ;;
    esac
  done
  if [ -n "$value" ]; then echo "$value"; fi
}

# A backend switch in CMAKE_ARGS is an explicit choice too, and the one CMake ends up with (CMAKE_ARGS come
# last on its command line). Export it as the CPUINFER_USE_* variable before any auto-detection below, as
# setup.py does, so that detection cannot enable a second backend next to it.
adopt_cmake_args_backends() {
  local pair option name chosen
  for pair in CUDA:CPUINFER_USE_CUDA SYCL:CPUINFER_USE_SYCL ROCM:CPUINFER_USE_ROCM MUSA:CPUINFER_USE_MUSA \
              MACA:CPUINFER_USE_MACA ASCEND_NPU:CPUINFER_USE_ASCEND_NPU XPU:CPUINFER_USE_XPU; do
    option="KTRANSFORMERS_USE_${pair%%:*}"
    name="${pair#*:}"
    chosen="$(cmake_args_bool "$option")"
    if [ -n "$chosen" ] && [ "$(env_bool "$name")" != "$chosen" ]; then
      echo "ℹ CMAKE_ARGS sets $option=$([ "$chosen" = 1 ] && echo ON || echo OFF); using it for $name"
      export "$name=$chosen"
    fi
  done
}

# True iff another GPU backend was explicitly requested; sets KT_OTHER_GPU_BACKEND for the message.
KT_OTHER_GPU_BACKEND=""
other_gpu_backend_requested() {
  local name
  for name in CPUINFER_USE_CUDA CPUINFER_USE_ROCM CPUINFER_USE_MUSA CPUINFER_USE_MACA \
              CPUINFER_USE_ASCEND_NPU CPUINFER_USE_SYCL; do
    if [ "$(env_bool "$name")" = 1 ]; then
      KT_OTHER_GPU_BACKEND="$name"; return 0
    fi
  done
  # setup.py auto-detects CUDA, but only when CPUINFER_USE_CUDA does not decide it and
  # CPUINFER_USE_XPU is not already set; exporting the latter here would pre-empt that and silently
  # turn a CUDA host's build into an XPU one. An explicit CUDA opt-out is respected, as in setup.py.
  if [ -z "$(env_bool CPUINFER_USE_CUDA)" ]; then
    if [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then
      KT_OTHER_GPU_BACKEND="a CUDA toolkit (\$CUDA_HOME)"; return 0
    fi
    if command -v nvcc &> /dev/null || [ -x /usr/local/cuda/bin/nvcc ]; then
      KT_OTHER_GPU_BACKEND="a CUDA toolkit (nvcc)"; return 0
    fi
  fi
  KT_OTHER_GPU_BACKEND=""
  return 1
}

# True iff CPUINFER_BUILD_ALL_VARIANTS asks for a multi-variant (distribution) build.
multi_variant_build_requested() {
  [ "$(env_bool CPUINFER_BUILD_ALL_VARIANTS)" = 1 ]
}

# True iff the dev files the KTRANSFORMERS_USE_XPU CMake branch requires are present: the SYCL
# headers, the Level Zero headers and the ze_loader link library. Sets KT_XPU_MISSING for the
# caller's message. (setup.py's find_xpu_prerequisites() applies the same test.)
KT_XPU_MISSING=""
detect_sycl_headers() {
  KT_XPU_MISSING=""
  local root py_prefix found_sycl=0 found_ze_h=0 found_ze_lib=0
  local -a ze_header_dirs ze_lib_dirs
  # Keep these lists in step with find_xpu_prerequisites() in setup.py and with the
  # KTRANSFORMERS_USE_XPU block in CMakeLists.txt: a Level Zero from conda, pip (the build
  # interpreter's prefix) or a oneAPI root is as valid as a distro one.
  py_prefix="$(python3 -c 'import sys; print(sys.prefix)' 2> /dev/null || true)"
  ze_header_dirs=("${LEVEL_ZERO_ROOT:+$LEVEL_ZERO_ROOT/include}" "${CONDA_PREFIX:+$CONDA_PREFIX/include}"
                  "${py_prefix:+$py_prefix/include}")
  ze_lib_dirs=("${CONDA_PREFIX:+$CONDA_PREFIX/lib}" "${py_prefix:+$py_prefix/lib}" /usr/lib/x86_64-linux-gnu
               /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/local/lib /usr/lib)
  for root in "${CPUINFER_SYCL_ROOT:-}" "${SYCL_ROOT:-}" "${CMPLR_ROOT:-}" \
              "${ONEAPI_ROOT:+$ONEAPI_ROOT/compiler/latest}" /opt/intel/oneapi/compiler/latest; do
    [ -n "$root" ] || continue
    [ -f "$root/include/sycl/sycl.hpp" ] && found_sycl=1
    ze_header_dirs+=("$root/include")
    ze_lib_dirs+=("$root/lib" "$root/lib64")
  done
  ze_header_dirs+=(/usr/include /usr/local/include)
  for root in "${ze_header_dirs[@]}"; do
    [ -n "$root" ] && [ -f "$root/level_zero/ze_api.h" ] && found_ze_h=1
  done
  for root in "${ze_lib_dirs[@]}"; do
    [ -n "$root" ] && [ -e "$root/libze_loader.so" ] && found_ze_lib=1
  done
  [ "$found_sycl" = 1 ] || KT_XPU_MISSING="$KT_XPU_MISSING sycl/sycl.hpp"
  [ "$found_ze_h" = 1 ] || KT_XPU_MISSING="$KT_XPU_MISSING level_zero/ze_api.h"
  [ "$found_ze_lib" = 1 ] || KT_XPU_MISSING="$KT_XPU_MISSING libze_loader.so"
  KT_XPU_MISSING="${KT_XPU_MISSING# }"
  [ -z "$KT_XPU_MISSING" ]
}

# Function to detect CPU features
# Returns: "has_amx has_avx512f has_avx512_vnni has_avx512_bf16 has_avx512_vbmi" (space-separated 0/1 values)
detect_cpu_features() {
  local has_amx=0
  local has_avx512f=0
  local has_avx512_vnni=0
  local has_avx512_bf16=0
  local has_avx512_vbmi=0

  if [ -f /proc/cpuinfo ]; then
    local cpu_flags
    cpu_flags=$(grep -m1 "^flags" /proc/cpuinfo | tr ' ' '\n')

    # Check for AMX support on Linux
    if echo "$cpu_flags" | grep -qE "amx_tile|amx_int8|amx_bf16"; then
      has_amx=1
    fi

    # Check for AVX512F (foundation)
    if echo "$cpu_flags" | grep -qE "avx512f"; then
      has_avx512f=1
    fi

    # Check for AVX512_VNNI support
    if echo "$cpu_flags" | grep -qE "avx512_vnni|avx512vnni"; then
      has_avx512_vnni=1
    fi

    # Check for AVX512_BF16 support
    if echo "$cpu_flags" | grep -qE "avx512_bf16|avx512bf16"; then
      has_avx512_bf16=1
    fi

    # Check for AVX512_VBMI support
    if echo "$cpu_flags" | grep -qE "avx512_vbmi|avx512vbmi"; then
      has_avx512_vbmi=1
    fi
  elif [ "$(uname)" = "Darwin" ]; then
    # macOS doesn't have AMX (ARM or Intel without AMX)
    has_amx=0
    has_avx512f=0
    has_avx512_vnni=0
    has_avx512_bf16=0
    has_avx512_vbmi=0
  fi

  echo "$has_amx $has_avx512f $has_avx512_vnni $has_avx512_bf16 $has_avx512_vbmi"
}

build_step() {
  # Parse build-only flags from arguments to this function
  local MANUAL_MODE=0
  local CLEAN_BUILD=1
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --manual) MANUAL_MODE=1; shift ;;
      --no-clean) CLEAN_BUILD=0; shift ;;
      -h|--help) usage ;;
      *) break ;;
    esac
  done

  # Clean local build directory to ensure a fresh CMake/configure
  local REPO_ROOT
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [[ "$CLEAN_BUILD" -eq 1 ]]; then
    if [[ -d "$REPO_ROOT/build" ]]; then
      echo "Cleaning previous build directory: $REPO_ROOT/build"
      rm -rf "$REPO_ROOT/build"
    fi
  else
    echo "Skipping clean of $REPO_ROOT/build (requested by --no-clean)"
  fi

  adopt_cmake_args_backends

  if [ "$MANUAL_MODE" = "0" ]; then
  # Auto-detection mode
  echo "=========================================="
  echo "Auto-detecting CPU capabilities..."
  echo "=========================================="
  echo ""

  HOST_ARCH="$(uname -m)"
  echo "Host arch: $HOST_ARCH"

  if [ "$HOST_ARCH" = "aarch64" ] || [ "$HOST_ARCH" = "arm64" ]; then
    # ARM (aarch64) auto-detect path: Kunpeng / Neoverse / Apple Silicon.
    # Returns "dotprod fp16 sve bf16 i8mm"
    ARM_FEATURES=$(detect_arm_features)
    HAS_DOTPROD=$(echo "$ARM_FEATURES" | cut -d' ' -f1)
    HAS_FP16=$(echo "$ARM_FEATURES"   | cut -d' ' -f2)
    HAS_SVE=$(echo "$ARM_FEATURES"    | cut -d' ' -f3)
    HAS_BF16=$(echo "$ARM_FEATURES"   | cut -d' ' -f4)
    HAS_I8MM=$(echo "$ARM_FEATURES"   | cut -d' ' -f5)

    echo "ARM features: DOTPROD=$HAS_DOTPROD FP16=$HAS_FP16 SVE=$HAS_SVE BF16=$HAS_BF16 I8MM=$HAS_I8MM"

    export CPUINFER_CPU_INSTRUCT=NATIVE
    export CPUINFER_ENABLE_AMX=OFF
    [ "$HAS_DOTPROD" = "1" ] && export CPUINFER_ARM_DOTPROD=ON || export CPUINFER_ARM_DOTPROD=OFF
    [ "$HAS_FP16" = "1" ]    && export CPUINFER_ARM_FP16=ON    || export CPUINFER_ARM_FP16=OFF
    [ "$HAS_SVE" = "1" ]     && export CPUINFER_ARM_SVE=ON     || export CPUINFER_ARM_SVE=OFF
    [ "$HAS_BF16" = "1" ]    && export CPUINFER_ARM_BF16=ON    || export CPUINFER_ARM_BF16=OFF
    [ "$HAS_I8MM" = "1" ]    && export CPUINFER_ARM_I8MM=ON    || export CPUINFER_ARM_I8MM=OFF

    # CANN auto-detection. If found, enable Ascend NPU backend; otherwise
    # build pure CPU and rely on the LLAMA_MOE_TP / llamafile NEON+SDOT path.
    CANN_ROOT="$(detect_cann_root)"
    if [ "$(env_bool CPUINFER_USE_XPU)" = 1 ]; then
      # GPU backends are mutually exclusive: enabling Ascend next to an explicit XPU request would make
      # setup.py abort. (XPU auto-detection itself only runs on x86.) Only an unset Ascend switch defaults
      # to off, as in setup.py; an explicit one is kept, so asking for both is reported, not overridden.
      if [ -z "$(env_bool CPUINFER_USE_ASCEND_NPU)" ]; then
        echo "ℹ CPUINFER_USE_XPU=$CPUINFER_USE_XPU requested; skipping Ascend NPU auto-detection"
        export CPUINFER_USE_ASCEND_NPU=0
      else
        echo "ℹ CPUINFER_USE_XPU=$CPUINFER_USE_XPU requested; keeping CPUINFER_USE_ASCEND_NPU=$CPUINFER_USE_ASCEND_NPU"
      fi
    elif [ -n "$CANN_ROOT" ]; then
      echo "✓ CANN detected at: $CANN_ROOT"
      export ASCEND_TOOLKIT_HOME="$CANN_ROOT"
      export CPUINFER_USE_ASCEND_NPU=1
    else
      echo "ℹ CANN not detected; building CPU-only (no NPU host callback support)"
      export CPUINFER_USE_ASCEND_NPU=0
    fi

    # K920 / Cortex-A76 cannot run the SVE micro-kernels in kt-kernel's KML path.
    # Keep KML / BLIS off unless the user explicitly opts in.
    : "${CPUINFER_ENABLE_KML:=OFF}"
    : "${CPUINFER_ENABLE_BLIS:=OFF}"
    export CPUINFER_ENABLE_KML CPUINFER_ENABLE_BLIS

    echo ""
    echo "Configuration (aarch64):"
    echo "  CPUINFER_USE_ASCEND_NPU = $CPUINFER_USE_ASCEND_NPU"
    echo "  CPUINFER_ARM_SVE        = $CPUINFER_ARM_SVE"
    echo "  CPUINFER_ARM_BF16       = $CPUINFER_ARM_BF16"
    echo "  CPUINFER_ARM_I8MM       = $CPUINFER_ARM_I8MM"
    echo "  CPUINFER_ENABLE_KML     = $CPUINFER_ENABLE_KML  (forced OFF unless SVE present)"
    echo ""
    # Skip the x86-only AMX/AVX512 detection below.
    :
  else

  # detect_cpu_features returns "has_amx has_avx512f has_avx512_vnni has_avx512_bf16 has_avx512_vbmi"
  CPU_FEATURES=$(detect_cpu_features)
  HAS_AMX=$(echo "$CPU_FEATURES" | cut -d' ' -f1)
  HAS_AVX512F=$(echo "$CPU_FEATURES" | cut -d' ' -f2)
  HAS_AVX512_VNNI=$(echo "$CPU_FEATURES" | cut -d' ' -f3)
  HAS_AVX512_BF16=$(echo "$CPU_FEATURES" | cut -d' ' -f4)
  HAS_AVX512_VBMI=$(echo "$CPU_FEATURES" | cut -d' ' -f5)

  export CPUINFER_CPU_INSTRUCT=NATIVE

  if [ "$HAS_AMX" = "1" ]; then
    echo "✓ AMX instructions detected"
    export CPUINFER_ENABLE_AMX=ON
    echo ""
    echo "Configuration: NATIVE + AMX=ON"
    echo "  ✓ Best performance on this machine"
    echo "  ✗ Binary requires Sapphire Rapids or newer CPU"
  else
    echo "ℹ AMX instructions not detected"
    export CPUINFER_ENABLE_AMX=OFF
    echo ""
    echo "Configuration: NATIVE + AMX=OFF"
    echo "  ✓ Using AVX512/AVX2 instructions"
  fi

  echo ""
  echo "  ⚠️  IMPORTANT: This binary is optimized for THIS CPU only"
  echo "     To build portable binaries for distribution, use:"
  echo "       export CPUINFER_CPU_INSTRUCT=AVX512  # or AVX2"
  echo "       export CPUINFER_ENABLE_AMX=OFF"
  echo "       ./install.sh build --manual"

  # Fine-grained AVX512 subset detection (with fallback support)
  echo ""
  echo "AVX512 Feature Detection:"

  # AVX512F: Foundation (required for all AVX512 variants)
  if [ "$HAS_AVX512F" = "1" ]; then
    echo "  AVX512F: ✓ Detected (foundation)"
  else
    echo "  AVX512F: ✗ Not detected (AVX512 not available)"
  fi

  # VNNI: Check if user manually set it, otherwise auto-detect
  if [ -n "${CPUINFER_ENABLE_AVX512_VNNI:-}" ]; then
    echo "  VNNI: User override = $CPUINFER_ENABLE_AVX512_VNNI"
  else
    if [ "$HAS_AVX512_VNNI" = "1" ]; then
      echo "  VNNI: ✓ Detected (hardware acceleration enabled)"
      export CPUINFER_ENABLE_AVX512_VNNI=ON
    else
      echo "  VNNI: ✗ Not detected (will use software fallback, 2-3x slower)"
      export CPUINFER_ENABLE_AVX512_VNNI=OFF
    fi
  fi

  # BF16: Check if user manually set it, otherwise auto-detect
  if [ -n "${CPUINFER_ENABLE_AVX512_BF16:-}" ]; then
    echo "  BF16: User override = $CPUINFER_ENABLE_AVX512_BF16"
  else
    if [ "$HAS_AVX512_BF16" = "1" ]; then
      echo "  BF16: ✓ Detected (hardware acceleration enabled)"
      export CPUINFER_ENABLE_AVX512_BF16=ON
    else
      echo "  BF16: ✗ Not detected (will use software fallback, 5-10x slower)"
      export CPUINFER_ENABLE_AVX512_BF16=OFF
    fi
  fi

  # VBMI: Check if user manually set it, otherwise auto-detect
  if [ -n "${CPUINFER_ENABLE_AVX512_VBMI:-}" ]; then
    echo "  VBMI: User override = $CPUINFER_ENABLE_AVX512_VBMI"
  else
    if [ "$HAS_AVX512_VBMI" = "1" ]; then
      echo "  VBMI: ✓ Detected (byte permutation enabled)"
      export CPUINFER_ENABLE_AVX512_VBMI=ON
    else
      echo "  VBMI: ✗ Not detected (FP8 MoE may not work)"
      export CPUINFER_ENABLE_AVX512_VBMI=OFF
    fi
  fi

  echo ""
  echo "  Note: Software fallbacks ensure all code works on older CPUs"
  echo "  Note: FP8 MoE requires AVX512F + BF16 + VNNI + VBMI"
  echo "  Tip: Override with CPUINFER_ENABLE_AVX512_[VNNI|BF16|VBMI]=ON/OFF"

  # Intel XPU (torch.xpu) detection, like the CANN flow above: honour an explicit CPUINFER_USE_XPU,
  # otherwise probe the active Python env and enable the SYCL/Level Zero stream bridge if it has an XPU.
  echo ""
  echo "Intel XPU Detection:"
  if [ -n "$(env_bool CPUINFER_USE_XPU)" ]; then
    echo "  XPU: User override = $CPUINFER_USE_XPU"
  elif other_gpu_backend_requested; then
    # Backends are mutually exclusive; auto-enabling XPU next to an explicitly requested one
    # would abort the build with "GPU backends are mutually exclusive".
    echo "  XPU: ✗ Skipped ($KT_OTHER_GPU_BACKEND was requested explicitly)"
    export CPUINFER_USE_XPU=0
  elif multi_variant_build_requested; then
    # Distribution builds must stay portable: a wheel linked against libsycl cannot be imported on
    # a host without a SYCL runtime, even for CPU-only use. Exporting 1 here would also bypass
    # setup.py's own multi-variant guard, which only runs when CPUINFER_USE_XPU is unset.
    echo "  XPU: ✗ Skipped (multi-variant build; set CPUINFER_USE_XPU=1 to build the bridge into every variant)"
    export CPUINFER_USE_XPU=0
  elif detect_torch_xpu; then
    # torch.xpu alone is not enough: CMake needs the SYCL and Level Zero dev files too. Enabling
    # the bridge without them would turn a build that used to succeed (CPU-only) into a hard
    # error, so leave it off and say what is missing.
    if detect_sycl_headers; then
      echo "  XPU: ✓ Detected (torch.xpu.is_available() and SYCL/Level Zero dev files); enabling the stream bridge"
      export CPUINFER_USE_XPU=1
    else
      echo "  XPU: ⚠️  torch.xpu is available but the SYCL/Level Zero dev files are incomplete; building without the stream bridge"
      echo "       Missing: $KT_XPU_MISSING"
      echo "       Fix: 'source /opt/intel/oneapi/setvars.sh' (or export CPUINFER_SYCL_ROOT=<oneAPI compiler root>)"
      echo "            and 'sudo apt install level-zero-dev'. Set CPUINFER_USE_XPU=1 to require the bridge anyway."
      export CPUINFER_USE_XPU=0
    fi
  else
    echo "  XPU: ✗ Not detected (torch.xpu unavailable in this Python env); building without the stream bridge"
    export CPUINFER_USE_XPU=0
  fi

  echo ""
  echo "To use manual configuration instead, run: $0 build --manual"
  echo ""
  fi  # end aarch64-vs-x86 branch
  else
  # Manual mode - validate user configuration (no exports)
  if [ -z "$CPUINFER_CPU_INSTRUCT" ] || [ -z "$CPUINFER_ENABLE_AMX" ]; then
    echo "Error: Manual mode requires CPUINFER_CPU_INSTRUCT and CPUINFER_ENABLE_AMX to be set."
    echo ""
    usage
  fi

  # Validate CPUINFER_CPU_INSTRUCT
  case "$CPUINFER_CPU_INSTRUCT" in
    NATIVE|FANCY|AVX512|AVX2)
      ;;
    *)
      echo "Error: Invalid CPUINFER_CPU_INSTRUCT='$CPUINFER_CPU_INSTRUCT'"
      echo "Must be one of: NATIVE, FANCY, AVX512, AVX2"
      exit 1
      ;;
  esac

  # Validate CPUINFER_ENABLE_AMX
  case "$CPUINFER_ENABLE_AMX" in
    ON|OFF)
      ;;
    *)
      echo "Error: Invalid CPUINFER_ENABLE_AMX='$CPUINFER_ENABLE_AMX'"
      echo "Must be either: ON or OFF"
      exit 1
      ;;
  esac

  # Warn about problematic configuration
  if [ "$CPUINFER_CPU_INSTRUCT" = "NATIVE" ] && [ "$CPUINFER_ENABLE_AMX" = "OFF" ]; then
    CPU_FEATURES=$(detect_cpu_features)
    HAS_AMX=$(echo "$CPU_FEATURES" | cut -d' ' -f1)
    if [ "$HAS_AMX" = "1" ]; then
      echo "=========================================="
      echo "⚠️  WARNING: Risky Configuration"
      echo "=========================================="
      echo ""
      echo "Your configuration:"
      echo "  CPUINFER_CPU_INSTRUCT = NATIVE"
      echo "  CPUINFER_ENABLE_AMX   = OFF"
      echo ""
      echo "Your CPU HAS AMX support!"
      echo ""
      echo "Problem:"
      echo "  • NATIVE uses -march=native which auto-enables ALL CPU features"
      echo "  • This may IGNORE your AMX=OFF setting"
      echo "  • The binary may still contain AMX instructions"
      echo ""
      echo "Recommended fixes:"
      echo "  1) For portable build (recommended for distribution):"
      echo "       export CPUINFER_CPU_INSTRUCT=AVX512"
      echo ""
      echo "  2) If you want best performance on this CPU:"
      echo "       export CPUINFER_ENABLE_AMX=ON"
      echo ""
      read -p "Continue with risky configuration? (y/N) " -n 1 -r
      echo
      if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
      fi
    fi
  fi

# Close MANUAL_MODE conditional
  fi

echo "=========================================="
echo "Building kt-kernel with configuration:"
echo "=========================================="
echo "  CPUINFER_CPU_INSTRUCT        = $CPUINFER_CPU_INSTRUCT"
echo "  CPUINFER_ENABLE_AMX          = $CPUINFER_ENABLE_AMX"
echo "  CPUINFER_ENABLE_AVX512_VNNI  = ${CPUINFER_ENABLE_AVX512_VNNI:-AUTO}"
echo "  CPUINFER_ENABLE_AVX512_BF16  = ${CPUINFER_ENABLE_AVX512_BF16:-AUTO}"
echo "  CPUINFER_ENABLE_AVX512_VBMI  = ${CPUINFER_ENABLE_AVX512_VBMI:-AUTO}"
echo "  CPUINFER_ENABLE_CPPTRACE     = ${CPUINFER_ENABLE_CPPTRACE:-OFF}"
echo "  CPUINFER_USE_XPU             = ${CPUINFER_USE_XPU:-AUTO}"
echo "  CPUINFER_BUILD_TYPE          = ${CPUINFER_BUILD_TYPE:-Release}"
echo "  CPUINFER_PARALLEL            = ${CPUINFER_PARALLEL:-AUTO}"
echo "  CPUINFER_VERBOSE             = ${CPUINFER_VERBOSE:-1}"
echo ""

PIP_DEP_ARGS=()
if [ "${CPUINFER_PIP_NO_DEPS:-0}" = "1" ]; then
  PIP_DEP_ARGS+=(--no-deps)
  echo "  pip dependency resolution disabled (CPUINFER_PIP_NO_DEPS=1)"
fi

if [ ${CPUINFER_VERBOSE:-1} = "0" ]; then
  python3 -m pip install "${PIP_DEP_ARGS[@]}" .
else
  python3 -m pip install "${PIP_DEP_ARGS[@]}" . -v
fi
}

# Subcommand dispatcher: default to "all"
SUBCMD="all"
if [[ $# -gt 0 ]]; then
  case "$1" in
    deps|build|all) SUBCMD="$1"; shift ;;
    -h|--help) usage ;;
    *) SUBCMD="build" ;; # backward compatibility: flags-only => build
  esac
fi

case "$SUBCMD" in
  deps)
    install_dependencies
    ;;
  build)
    build_step "$@"
    ;;
  all)
    install_dependencies
    build_step "$@"
    ;;
esac
