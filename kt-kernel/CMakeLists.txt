cmake_minimum_required(VERSION 3.16)

# Toggle: default to system compilers; optionally use conda toolchain
option(USE_CONDA_TOOLCHAIN "Use C/C++ compilers and libraries from active conda env" OFF)
option(LLAMA_NATIVE "llama: enable -march=native flag" OFF)
option(LLAMA_AVX "llama: enable AVX" OFF)
option(LLAMA_AVX2 "llama: enable AVX2" OFF)
# AVX512 options will be auto-detected by cmake/DetectCPU.cmake
# Users can override with -DLLAMA_AVX512=OFF etc.
option(LLAMA_FMA "llama: enable FMA" OFF)
# in MSVC F16C is implied with AVX2/AVX512
if(NOT MSVC)
    option(LLAMA_F16C "llama: enable F16C" OFF)
endif()
option(LLAMA_AVX512_FANCY_SIMD "llama: enable AVX512-VL, AVX512-BW, AVX512-DQ, AVX512-VNNI" OFF)
option(KTRANSFORMERS_USE_CUDA "ktransformers: use CUDA" OFF)
option(KTRANSFORMERS_USE_MUSA "ktransformers: use MUSA" OFF)
option(KTRANSFORMERS_USE_ROCM "ktransformers: use ROCM" OFF)
option(KTRANSFORMERS_USE_MACA "ktransformers: use MACA" OFF)
option(KTRANSFORMERS_USE_SYCL "ktransformers: use SYCL GPTQ INT4 MoE" OFF)
option(KTRANSFORMERS_USE_INTEL_NPU "Experimental OpenVINO NPU expert prefill with packed VNNI or SYCL XMX" OFF)
option(KTRANSFORMERS_USE_ASCEND_NPU "ktransformers: use Ascend NPU (CANN)" OFF)
option(KTRANSFORMERS_CUDA_STATIC_RUNTIME "ktransformers: statically link CUDA runtime" ON)
option(LLAMA_ARM_DOTPROD "llama: enable ARM NEON SDOT/UDOT" ON)
option(LLAMA_ARM_FP16 "llama: enable ARM NEON FP16" ON)
option(LLAMA_ARM_SVE "llama: enable ARM SVE" OFF)
option(LLAMA_ARM_BF16 "llama: enable ARM BF16" OFF)
option(LLAMA_ARM_I8MM "llama: enable ARM I8MM" OFF)
option(KTRANSFORMERS_CPU_ARM_SFT "Enable CPU expert training on AArch64" OFF)
option(KTRANSFORMERS_CPU_ARM_SFT_NEON "Use NEON for ARM SFT on CPUs without SVE BF16" OFF)
option(KTRANSFORMERS_CPU_ARM_SFT_NATIVE_GEMM256 "Enable the optional native SVE256 BF16 SFT GEMM" OFF)
set(KTRANSFORMERS_SIMDE_INCLUDE_DIR "" CACHE PATH "Directory containing simde/x86/avx512.h")
option(KTRANSFORMERS_CPU_USE_KML "ktransformers: CPU use KML" OFF)
option(KTRANSFORMERS_CPU_USE_AMX_AVX512 "ktransformers: CPU use AMX or AVX512" OFF)
option(KTRANSFORMERS_CPU_USE_AMX "ktransformers: CPU use AMX" OFF)
option(KTRANSFORMERS_CPU_DEBUG "ktransformers: DEBUG CPU use AMX" OFF)
option(KTRANSFORMERS_CPU_MLA "ktransformers: CPU use MLA" OFF)
option(KTRANSFORMERS_CPU_MOE_KERNEL "ktransformers: CPU use moe kernel" OFF)
option(KTRANSFORMERS_CPU_MOE_AMD "ktransformers: CPU use moe kernel for amd" OFF)
option(KTRANSFORMERS_ENABLE_CPPTRACE "Enable native crash tracing in kt-kernel" OFF)
option(KTRANSFORMERS_CPU_USE_ONEDNN_VNNI "Use oneDNN BRGEMM for AVX512-VNNI INT8 kernels" OFF)
set(KTRANSFORMERS_ONEDNN_SOURCE_DIR "" CACHE PATH "Optional oneDNN source tree (version 3.9 or newer)")
# LTO control
option(CPUINFER_ENABLE_LTO "Enable link time optimization (IPO)" OFF)

set(_KT_GPU_BACKEND_COUNT 0)
foreach(_KT_GPU_BACKEND IN ITEMS
        KTRANSFORMERS_USE_CUDA
        KTRANSFORMERS_USE_SYCL
        KTRANSFORMERS_USE_ROCM
        KTRANSFORMERS_USE_MUSA
        KTRANSFORMERS_USE_MACA
        KTRANSFORMERS_USE_ASCEND_NPU)
    if(${_KT_GPU_BACKEND})
        math(EXPR _KT_GPU_BACKEND_COUNT "${_KT_GPU_BACKEND_COUNT} + 1")
    endif()
endforeach()
if(_KT_GPU_BACKEND_COUNT GREATER 1)
    message(FATAL_ERROR "CUDA, SYCL, ROCm, MUSA, MACA, and Ascend backends are mutually exclusive")
endif()

# Choose compilers BEFORE project() so CMake honors them
if(KTRANSFORMERS_USE_SYCL)
    find_program(SYCL_CXX_COMPILER NAMES icpx dpcpp)
    if(NOT SYCL_CXX_COMPILER)
        message(FATAL_ERROR "KTRANSFORMERS_USE_SYCL=ON but no SYCL C++ compiler was found (expected icpx or dpcpp). Source the oneAPI environment before configuring.")
    endif()
    find_program(SYCL_C_COMPILER NAMES icx clang gcc)
    if(SYCL_C_COMPILER)
        set(CMAKE_C_COMPILER ${SYCL_C_COMPILER} CACHE FILEPATH "C compiler" FORCE)
    endif()
    set(CMAKE_CXX_COMPILER ${SYCL_CXX_COMPILER} CACHE FILEPATH "C++ compiler" FORCE)
    message(STATUS "SYCL GPTQ INT4 enabled: using CXX compiler ${SYCL_CXX_COMPILER}")
elseif(USE_CONDA_TOOLCHAIN)
    if(NOT DEFINED ENV{CONDA_PREFIX} OR NOT EXISTS "$ENV{CONDA_PREFIX}")
        message(FATAL_ERROR "USE_CONDA_TOOLCHAIN=ON but CONDA_PREFIX is not set. Activate your conda env or pass -DCONDA_PREFIX=/path")
    endif()
    # Locate conda GCC wrappers
    find_program(CONDA_CC NAMES x86_64-conda-linux-gnu-cc HINTS "$ENV{CONDA_PREFIX}/bin")
    find_program(CONDA_CXX NAMES x86_64-conda-linux-gnu-c++ HINTS "$ENV{CONDA_PREFIX}/bin")
    if(NOT CONDA_CC OR NOT CONDA_CXX)
        message(FATAL_ERROR "Conda compilers not found in $ENV{CONDA_PREFIX}/bin (expected x86_64-conda-linux-gnu-cc/c++).")
    endif()
    set(CMAKE_C_COMPILER   ${CONDA_CC}  CACHE FILEPATH "C compiler" FORCE)
    set(CMAKE_CXX_COMPILER ${CONDA_CXX} CACHE FILEPATH "C++ compiler" FORCE)
else()
    # RISC-V: the default system gcc may be too old for RVV (e.g. gcc 12 on
    # openEuler 24.03 lacks riscv_vector.h); honor env CC/CXX if the user
    # selected gcc-toolset-14 before configuring.
    if(DEFINED CACHE{CMAKE_C_COMPILER} AND DEFINED CACHE{CMAKE_CXX_COMPILER})
        # user passed -DCMAKE_{C,CXX}_COMPILER on the command line: keep them
    elseif(DEFINED ENV{CC} AND EXISTS "$ENV{CC}" AND DEFINED ENV{CXX} AND EXISTS "$ENV{CXX}")
        set(CMAKE_C_COMPILER   "$ENV{CC}" CACHE FILEPATH "C compiler" FORCE)
        set(CMAKE_CXX_COMPILER "$ENV{CXX}" CACHE FILEPATH "C++ compiler" FORCE)
    elseif(DEFINED ENV{KT_RV_TOOLCHAIN_PREFIX} AND EXISTS "$ENV{KT_RV_TOOLCHAIN_PREFIX}/g++")
        set(CMAKE_C_COMPILER   "$ENV{KT_RV_TOOLCHAIN_PREFIX}/gcc" CACHE FILEPATH "C compiler" FORCE)
        set(CMAKE_CXX_COMPILER "$ENV{KT_RV_TOOLCHAIN_PREFIX}/g++" CACHE FILEPATH "C++ compiler" FORCE)
    elseif(EXISTS "/usr/bin/gcc" AND EXISTS "/usr/bin/g++")
        # Prefer system compilers explicitly to avoid accidentally picking conda wrappers from PATH
        set(CMAKE_C_COMPILER   "/usr/bin/gcc" CACHE FILEPATH "C compiler" FORCE)
        set(CMAKE_CXX_COMPILER "/usr/bin/g++" CACHE FILEPATH "C++ compiler" FORCE)
    endif()
endif()

project(kt_kernel_ext VERSION 0.6.1)

if(KTRANSFORMERS_CPU_ARM_SFT_NEON AND (NOT KTRANSFORMERS_CPU_ARM_SFT OR KTRANSFORMERS_CPU_ARM_SFT_NATIVE_GEMM256))
    message(FATAL_ERROR "ARM SFT NEON requires ARM SFT and is incompatible with native SVE256 GEMM")
endif()
if(KTRANSFORMERS_CPU_ARM_SFT_NATIVE_GEMM256 AND NOT KTRANSFORMERS_CPU_ARM_SFT)
    message(FATAL_ERROR "Native SVE256 SFT GEMM requires KTRANSFORMERS_CPU_ARM_SFT")
endif()

if(KTRANSFORMERS_CPU_ARM_SFT)
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR MSVC)
        message(FATAL_ERROR "ARM SFT currently requires Linux AArch64")
    endif()
    if(KTRANSFORMERS_CPU_ARM_SFT_NEON)
        add_compile_definitions(KT_ARM_SFT_NEON=1)
        set(LLAMA_ARM_SVE OFF)
        set(LLAMA_ARM_BF16 OFF)
    else()
        set(LLAMA_ARM_SVE ON)
        set(LLAMA_ARM_BF16 ON)
    endif()
    add_compile_definitions(KT_ARM_SFT=1)
    if(KTRANSFORMERS_CPU_ARM_SFT_NATIVE_GEMM256)
        add_compile_definitions(KT_ARM_SFT_NATIVE_GEMM256=1)
    endif()
    if(NOT KTRANSFORMERS_SIMDE_INCLUDE_DIR)
        include(FetchContent)
        FetchContent_Declare(kt_simde
            URL https://github.com/simd-everywhere/simde-no-tests/archive/251cec8d0c85f3a9c04c96b65a7991f758ed819d.tar.gz
            URL_HASH SHA256=9604b8be5b9b0a28a6066043844fe45cc2903f6051b14f19ad8f836039b214e4
            SOURCE_DIR "${CMAKE_BINARY_DIR}/third_party/simde")
        FetchContent_MakeAvailable(kt_simde)
        set(KTRANSFORMERS_SIMDE_INCLUDE_DIR "${CMAKE_BINARY_DIR}/third_party")
    endif()
    if(NOT EXISTS "${KTRANSFORMERS_SIMDE_INCLUDE_DIR}/simde/x86/avx512.h")
        message(FATAL_ERROR "SIMDe headers not found in KTRANSFORMERS_SIMDE_INCLUDE_DIR")
    endif()
    include_directories(SYSTEM "${KTRANSFORMERS_SIMDE_INCLUDE_DIR}")
    include_directories("${CMAKE_CURRENT_SOURCE_DIR}")
endif()

# Auto-detect CPU features early (unless building with LLAMA_NATIVE)
if(NOT LLAMA_NATIVE AND NOT MSVC)
    include(cmake/DetectCPU.cmake)
endif()

if(KTRANSFORMERS_USE_SYCL)
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        message(FATAL_ERROR "The SYCL GPTQ INT4 backend currently requires an x86-64 host for AVX2 routing and result merging")
    endif()
    if(NOT LLAMA_NATIVE AND NOT LLAMA_AVX2)
        set(LLAMA_AVX2 ON CACHE BOOL "Enable AVX2 required by the SYCL host path" FORCE)
        message(STATUS "SYCL GPTQ INT4: enabling AVX2 for host routing and result merging")
    endif()
endif()


# If explicitly using conda toolchain, prefer its libraries/headers and RPATH
if(USE_CONDA_TOOLCHAIN)
    message(STATUS "Conda prefix detected: $ENV{CONDA_PREFIX}; prioritizing it for search paths and RPATH")
    # Make conda come first for CMake package discovery
    list(PREPEND CMAKE_PREFIX_PATH
        "$ENV{CONDA_PREFIX}"
        "$ENV{CONDA_PREFIX}/lib/cmake"
        "$ENV{CONDA_PREFIX}/share/cmake"
    )
    # Also hint direct include/lib searches
    list(PREPEND CMAKE_LIBRARY_PATH "$ENV{CONDA_PREFIX}/lib")
    list(PREPEND CMAKE_INCLUDE_PATH "$ENV{CONDA_PREFIX}/include")

    # Ensure pkg-config prefers conda .pc files
    set(ENV{PKG_CONFIG_PATH} "$ENV{CONDA_PREFIX}/lib/pkgconfig:$ENV{CONDA_PREFIX}/share/pkgconfig:$ENV{PKG_CONFIG_PATH}")
    # Make FindPkgConfig also search CMAKE_PREFIX_PATH
    set(PKG_CONFIG_USE_CMAKE_PREFIX_PATH ON)

    # Configure RPATH so the built extension prefers conda's shared libs at runtime
    # Use install RPATH during build to avoid mixing with implicit system paths
    set(CMAKE_SKIP_BUILD_RPATH FALSE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
    set(CMAKE_BUILD_RPATH "$ENV{CONDA_PREFIX}/lib")
    set(CMAKE_INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
    # Do not auto-append link directories to RPATH; we want only conda path here
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH OFF)
endif()

## Ensure git hooks are installed when configuring the project (monorepo-aware)
# If we are inside a git worktree (repo root is outside kt-kernel now), invoke the installer
# which will link kt-kernel/.githooks into the top-level .git/hooks. Otherwise, skip.
find_program(GIT_BIN git)
if(GIT_BIN)
    execute_process(
        COMMAND "${GIT_BIN}" rev-parse --show-toplevel
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE _GIT_TOP
        RESULT_VARIABLE _GIT_RV
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_GIT_RV EQUAL 0 AND EXISTS "${_GIT_TOP}/.git" AND IS_DIRECTORY "${_GIT_TOP}/.git")
        if(EXISTS "${CMAKE_SOURCE_DIR}/scripts/install-git-hooks.sh")
            message(STATUS "Detected git worktree at ${_GIT_TOP}; installing hooks from kt-kernel/.githooks")
            execute_process(
                COMMAND sh "${CMAKE_SOURCE_DIR}/scripts/install-git-hooks.sh"
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                RESULT_VARIABLE _INSTALL_GIT_HOOKS_RESULT
                OUTPUT_VARIABLE _INSTALL_GIT_HOOKS_OUT
                ERROR_VARIABLE _INSTALL_GIT_HOOKS_ERR
            )
            if(NOT _INSTALL_GIT_HOOKS_RESULT EQUAL 0)
                message(FATAL_ERROR "Installing git hooks failed (exit ${_INSTALL_GIT_HOOKS_RESULT}).\nOutput:\n${_INSTALL_GIT_HOOKS_OUT}\nError:\n${_INSTALL_GIT_HOOKS_ERR}")
            endif()
        else()
            message(FATAL_ERROR "Required script 'scripts/install-git-hooks.sh' not found in kt-kernel; cannot install hooks.")
        endif()
    else()
        message(STATUS "No git worktree detected; skipping git hooks installation")
    endif()
else()
    message(STATUS "git not found; skipping git hooks installation")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use header-only fmt to avoid needing to link libfmt (fix undefined symbol vprint)
add_compile_definitions(FMT_HEADER_ONLY)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
if(KTRANSFORMERS_CPU_ARM_SFT)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-fast-math -ffp-contract=off")
elseif(NOT KTRANSFORMERS_USE_SYCL)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffast-math")
    # llama.cpp b3173+'s vec.h #errors under -ffinite-math-only; relax just
    # that sub-flag so ggml-cpu keeps compiling with fast math elsewhere.
    if(HOST_IS_RISCV)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-finite-math-only")
    endif()
endif()
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -fsanitize=address -fno-omit-frame-pointer")
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(OpenMP REQUIRED)
message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")


include(CheckCXXCompilerFlag)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)



# instruction set specific
if(LLAMA_NATIVE)
    set(INS_ENB OFF)
else()
    set(INS_ENB ON)
endif()
# Architecture specific
# TODO: probably these flags need to be tweaked on some architectures
#       feel free to update the Makefile for your architecture and send a pull request or issue
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")

set(ARCH_FLAGS "")

if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64" OR CMAKE_GENERATOR_PLATFORM_LWR STREQUAL "arm64" OR
    (NOT CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_GENERATOR_PLATFORM_LWR AND
         CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm.*|ARM64)$"))
    message(STATUS "ARM detected")
    if(MSVC)
        add_compile_definitions(__aarch64__) # MSVC defines _M_ARM64 instead
        add_compile_definitions(__ARM_NEON)
        add_compile_definitions(__ARM_FEATURE_FMA)

        set(CMAKE_REQUIRED_FLAGS_PREV ${CMAKE_REQUIRED_FLAGS})
        string(JOIN " " CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS} "/arch:armv8.2")
        check_cxx_source_compiles("#include <arm_neon.h>\nint main() { int8x16_t _a, _b; int32x4_t _s = vdotq_s32(_s, _a, _b); return 0; }" GGML_COMPILER_SUPPORT_DOTPROD)
        if(GGML_COMPILER_SUPPORT_DOTPROD)
            add_compile_definitions(__ARM_FEATURE_DOTPROD)
        endif()
        check_cxx_source_compiles("#include <arm_neon.h>\nint main() { float16_t _a; float16x8_t _s = vdupq_n_f16(_a); return 0; }" GGML_COMPILER_SUPPORT_FP16_VECTOR_ARITHMETIC)
        if(GGML_COMPILER_SUPPORT_FP16_VECTOR_ARITHMETIC)
            add_compile_definitions(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        endif()
        set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_PREV})
    else()
        check_cxx_compiler_flag(-mfp16-format=ieee COMPILER_SUPPORTS_FP16_FORMAT_I3E)
        if(NOT "${COMPILER_SUPPORTS_FP16_FORMAT_I3E}" STREQUAL "")
            list(APPEND ARCH_FLAGS -mfp16-format=ieee)
        endif()
        if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "armv6")
            # Raspberry Pi 1, Zero
            list(APPEND ARCH_FLAGS -mfpu=neon-fp-armv8 -mno-unaligned-access)
        endif()
        if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "armv7")
            if("${CMAKE_SYSTEM_NAME}" STREQUAL "Android")
                # Android armeabi-v7a
                list(APPEND ARCH_FLAGS -mfpu=neon-vfpv4 -mno-unaligned-access -funsafe-math-optimizations)
            else()
                # Raspberry Pi 2
                list(APPEND ARCH_FLAGS -mfpu=neon-fp-armv8 -mno-unaligned-access -funsafe-math-optimizations)
            endif()
        endif()
        if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "armv8")
            # Android arm64-v8a
            # Raspberry Pi 3, 4, Zero 2 (32-bit)
            list(APPEND ARCH_FLAGS -mno-unaligned-access)
        endif()
        # ARM extensions are selected dynamically. K920 / Cortex-A76 = armv8.2-a + fp16 + dotprod
        # (NEON only). K930+ / Neoverse-V1+ add SVE/BF16/I8MM. Toggle via -DLLAMA_ARM_SVE=ON etc.
        set(_kt_arm_arch "armv8.2-a")
        if(LLAMA_ARM_FP16)
            set(_kt_arm_arch "${_kt_arm_arch}+fp16")
        endif()
        if(LLAMA_ARM_DOTPROD)
            set(_kt_arm_arch "${_kt_arm_arch}+dotprod")
        endif()
        if(LLAMA_ARM_SVE)
            set(_kt_arm_arch "${_kt_arm_arch}+sve")
        endif()
        if(LLAMA_ARM_BF16)
            set(_kt_arm_arch "${_kt_arm_arch}+bf16")
        endif()
        if(LLAMA_ARM_I8MM)
            set(_kt_arm_arch "${_kt_arm_arch}+i8mm")
        endif()
        list(APPEND ARCH_FLAGS "-march=${_kt_arm_arch}")
        message(STATUS "ARM target: -march=${_kt_arm_arch}")
    endif()
elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64" OR CMAKE_GENERATOR_PLATFORM_LWR MATCHES "^(x86_64|i686|amd64|x64|win32)$" OR
    (NOT CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_GENERATOR_PLATFORM_LWR AND
         CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|i686|AMD64)$"))
    message(STATUS "x86 detected")
    set(HOST_IS_X86 TRUE)
    add_compile_definitions(__x86_64__)
    if(MSVC)
        # instruction set detection for MSVC only
        if(LLAMA_NATIVE)
            include(cmake/FindSIMD.cmake)
        endif()
        if(LLAMA_AVX512)
            list(APPEND ARCH_FLAGS /arch:AVX512)
            # MSVC has no compile-time flags enabling specific
            # AVX512 extensions, neither it defines the
            # macros corresponding to the extensions.
            # Do it manually.
            if(LLAMA_AVX512_VBMI)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512VBMI__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512VBMI__>)
            endif()
            if(LLAMA_AVX512_VNNI)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512VNNI__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512VNNI__>)
            endif()
            if(LLAMA_AVX512_FANCY_SIMD)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512VL__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512VL__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512BW__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512BW__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512DQ__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512DQ__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512VNNI__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512VNNI__>)
            endif()
            if(LLAMA_AVX512_BF16)
                add_compile_definitions($<$<COMPILE_LANGUAGE:C>:__AVX512BF16__>)
                add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX512BF16__>)
            endif()
        elseif(LLAMA_AVX2)
            list(APPEND ARCH_FLAGS /arch:AVX2)
        elseif(LLAMA_AVX)
            list(APPEND ARCH_FLAGS /arch:AVX)
        endif()
    else()
        if(LLAMA_NATIVE)
            list(APPEND ARCH_FLAGS -mfma -mavx -mavx2)
            list(APPEND ARCH_FLAGS -march=native)
        endif()
        if(LLAMA_F16C)
            list(APPEND ARCH_FLAGS -mf16c)
        endif()
        if(LLAMA_FMA)
            list(APPEND ARCH_FLAGS -mfma)
        endif()
        if(LLAMA_AVX)
            list(APPEND ARCH_FLAGS -mavx -mfma -msse3 -mf16c)
            message(WARNING "pure AVX is not supported at least avx2")
        endif()
        if(LLAMA_AVX2)
            list(APPEND ARCH_FLAGS -mavx2 -mfma -msse3 -mf16c)
        endif()
        if(LLAMA_AVX512)
            list(APPEND ARCH_FLAGS -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -msse3)
        endif()
        if(LLAMA_AVX512_VBMI)
            list(APPEND ARCH_FLAGS -mavx512vbmi)
        endif()
        if(LLAMA_AVX512_VNNI)
            list(APPEND ARCH_FLAGS -mavx512vnni)
        endif()
        if(LLAMA_AVX512_FANCY_SIMD)
            message(STATUS "AVX512-VL, AVX512-BW, AVX512-DQ, AVX512-VNNI enabled")
            list(APPEND ARCH_FLAGS -mavx512vl)
            list(APPEND ARCH_FLAGS -mavx512bw)
            list(APPEND ARCH_FLAGS -mavx512dq)
            list(APPEND ARCH_FLAGS -mavx512vnni)
            list(APPEND ARCH_FLAGS -mavx512vpopcntdq)
        endif()
        if(LLAMA_AVX512_BF16)
            list(APPEND ARCH_FLAGS -mavx512bf16)
        endif()
    endif()
elseif(${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc64")
    message(STATUS "PowerPC detected")
    if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc64le")
        list(APPEND ARCH_FLAGS -mcpu=powerpc64le)
    else()
        list(APPEND ARCH_FLAGS -mcpu=native -mtune=native)
        #TODO: Add  targets for Power8/Power9 (Altivec/VSX) and Power10(MMA) and query for big endian systems (ppc64/le/be)
    endif()
elseif(${CMAKE_SYSTEM_PROCESSOR} MATCHES "^(riscv64|riscv)")
    message(STATUS "RISC-V detected")
    set(HOST_IS_RISCV TRUE)
    add_compile_definitions(__riscv)
    # RVV 1.0 (Vector Extension) is required by the rv64 operator backends.
    # GCC >= 14 is required as well: the operators use the fixed-point
    # narrowing intrinsic in its 4-argument form
    # __riscv_vnclipu_wx_u16mf2(v, shamt, vxrm, vl), while GCC 13 only
    # provides the older 3-argument form.
    # gcc-toolset-14's assembler is also needed on openEuler: the system
    # binutils 2.41 assembler rejects `zaamo` in -march=isa specs derived
    # from /proc/cpuinfo defaults, while gcc-toolset-14 ships binutils 2.42.
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_FLAGS "-march=rv64gcv")
    if(DEFINED ENV{KT_RV_TOOLCHAIN_PREFIX})
        string(APPEND CMAKE_REQUIRED_FLAGS " -B$ENV{KT_RV_TOOLCHAIN_PREFIX}")
    endif()
    check_cxx_source_compiles("#include <riscv_vector.h>\nint main() { vfloat32m1_t v = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvlmax_e32m1()); return (int)__riscv_vfmv_f_s_f32m1_f32(v); }" KT_COMPILER_SUPPORTS_RVV)
    unset(CMAKE_REQUIRED_FLAGS)
    if(NOT KT_COMPILER_SUPPORTS_RVV)
        message(FATAL_ERROR "RISC-V build requires RVV 1.0 intrinsics (riscv_vector.h). "
            "On openEuler use gcc-toolset-14 and its bundled assembler, e.g.:\n"
            "  export CC=/opt/openEuler/gcc-toolset-14/root/usr/bin/gcc\n"
            "  export CXX=/opt/openEuler/gcc-toolset-14/root/usr/bin/g++\n"
            "  export KT_RV_TOOLCHAIN_PREFIX=/opt/openEuler/gcc-toolset-14/root/usr/bin")
    endif()
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
        message(FATAL_ERROR "RISC-V build requires GCC >= 14 for the RVV intrinsic API, "
            "but ${CMAKE_CXX_COMPILER} reports version ${CMAKE_CXX_COMPILER_VERSION}. "
            "On openEuler use gcc-toolset-14, e.g.:\n"
            "  export CC=/opt/openEuler/gcc-toolset-14/root/usr/bin/gcc\n"
            "  export CXX=/opt/openEuler/gcc-toolset-14/root/usr/bin/g++\n"
            "  export KT_RV_TOOLCHAIN_PREFIX=/opt/openEuler/gcc-toolset-14/root/usr/bin")
    endif()
    message(STATUS "RISC-V toolchain: ${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION} (GCC >= 14 OK)")
    list(APPEND ARCH_FLAGS -march=rv64gcv)
    if(DEFINED ENV{KT_RV_TOOLCHAIN_PREFIX})
        list(APPEND ARCH_FLAGS "-B$ENV{KT_RV_TOOLCHAIN_PREFIX}")
    endif()
    message(STATUS "RISC-V target: rv64gcv (RVV 1.0)")
else()
    message(STATUS "Unknown architecture")
endif()

if(NOT EXISTS $ENV{ROCM_PATH})
    if(NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if(NOT EXISTS $ENV{MUSA_PATH})
    if(NOT EXISTS /opt/musa)
        set(MUSA_PATH /usr/local/musa)
    else()
        set(MUSA_PATH /opt/musa)
    endif()
else()
    set(MUSA_PATH $ENV{MUSA_PATH})
endif()

list(APPEND CMAKE_MODULE_PATH "${MUSA_PATH}/cmake")

if(NOT DEFINED MACA_PATH OR MACA_PATH STREQUAL "")
    if(DEFINED ENV{MACA_PATH} AND EXISTS "$ENV{MACA_PATH}")
        set(MACA_PATH $ENV{MACA_PATH})
    elseif(EXISTS /opt/maca)
        set(MACA_PATH /opt/maca)
    else()
        set(MACA_PATH /usr/local/maca)
    endif()
endif()

if(KTRANSFORMERS_CPU_MOE_AMD)
    set(BLIS_ROOT "" CACHE PATH "Root directory of BLIS installation")
    set(_BLIS_SEARCH_DIRS)
    if(BLIS_ROOT)
        list(APPEND _BLIS_SEARCH_DIRS "${BLIS_ROOT}")
    endif()
    list(APPEND _BLIS_SEARCH_DIRS "/usr/local" "/usr")

    find_path(BLIS_INCLUDE_DIR
        NAMES blis.h
        HINTS ${_BLIS_SEARCH_DIRS}
        PATH_SUFFIXES include include/blis
    )
    find_library(BLIS_LIBRARY
        NAMES blis
        HINTS ${_BLIS_SEARCH_DIRS}
        PATH_SUFFIXES lib lib64
    )

    if(NOT BLIS_INCLUDE_DIR OR NOT BLIS_LIBRARY)
        message(WARNING "BLIS not found; set BLIS_ROOT or specify BLIS_INCLUDE_DIR/BLIS_LIBRARY")
    else()
        message(STATUS "Found BLIS include at ${BLIS_INCLUDE_DIR}")
        message(STATUS "Found BLIS library ${BLIS_LIBRARY}")
        set(_KT_BLIS_INCLUDE_DIR ${BLIS_INCLUDE_DIR})
        set(_KT_BLIS_LIBRARY ${BLIS_LIBRARY})
    endif()
    # The Python extension target (${PROJECT_NAME}) is created later by
    # pybind11_add_module(). Calling target_include_directories/target_link_libraries
    # here would fail because the target doesn't exist yet. Save the discovered
    # BLIS paths and apply them after the module target is created.
endif()

if(KTRANSFORMERS_CPU_DEBUG)
    find_package(Threads REQUIRED)
    add_executable(
        test_task_queue
        ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend/test/test_task_queue.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend/task_queue.cpp
    )
    target_link_libraries(test_task_queue PRIVATE Threads::Threads)
    add_executable(
        test_shared_mem_buffer_lifetime
        ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend/test/test_shared_mem_buffer_lifetime.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend/shared_mem_buffer.cpp
    )
    target_link_libraries(test_shared_mem_buffer_lifetime PRIVATE Threads::Threads numa)
endif()


if(HOST_IS_X86)
    if(KTRANSFORMERS_CPU_USE_AMX_AVX512)
        add_compile_definitions(USE_AMX_AVX_KERNEL=1)
        if(KTRANSFORMERS_CPU_USE_AMX)
            add_compile_definitions(HAVE_AMX=1)
            list(APPEND ARCH_FLAGS -mamx-tile -mamx-bf16 -mamx-int8)
            message(STATUS "AMX enabled")
        endif()
        if(NOT MSVC)
            # AMX/SFT kernels use 256-bit AVX512 masked load/store intrinsics.
            # GCC requires AVX512VL in addition to AVX512BW for those intrinsics.
            list(APPEND ARCH_FLAGS -mavx512vl)
        endif()
        # add_executable(amx-test ${CMAKE_CURRENT_SOURCE_DIR}/operators/amx/amx-test.cpp)
        # target_link_libraries(amx-test llama)
        if(KTRANSFORMERS_CPU_DEBUG)
            file(GLOB AMX_TEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/operators/amx/test/*.cpp")
            foreach(test_src ${AMX_TEST_SOURCES})
                # 获取不带扩展名的文件名作为 target 名
                get_filename_component(test_name ${test_src} NAME_WE)
                add_executable(${test_name} ${test_src} ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend/shared_mem_buffer.cpp)
                target_compile_options(${test_name} PRIVATE ${ARCH_FLAGS})
                target_link_libraries(${test_name} PRIVATE llama OpenMP::OpenMP_CXX numa)
            endforeach()
        endif()

        # AVX512 extensions are auto-detected by cmake/DetectCPU.cmake
        # Users can override with -DLLAMA_AVX512_BF16=OFF etc.
        # Only add -mf16c if LLAMA_F16C is not already enabled.
        if(NOT LLAMA_F16C)
            list(APPEND ARCH_FLAGS -mf16c)
        endif()
        message(STATUS "AVX512 extensions: F=${LLAMA_AVX512}, BF16=${LLAMA_AVX512_BF16}, VNNI=${LLAMA_AVX512_VNNI}, VBMI=${LLAMA_AVX512_VBMI}")
    endif()
endif()

message(STATUS "ARCH_FLAGS: ${ARCH_FLAGS}")

add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${ARCH_FLAGS}>")
add_compile_options("$<$<COMPILE_LANGUAGE:C>:${ARCH_FLAGS}>")

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/pybind11 ${CMAKE_CURRENT_BINARY_DIR}/third_party/pybind11)

# ---------------------------------------------------------------------------
# third_party/llama.cpp patches
#
# The llama.cpp submodule is pinned to an upstream commit (tag b3173) so that
# `git clone --recursive` works for everyone.  That tag predates MXFP4, which
# DeepSeek-V4 GGUF experts require, so the delta is kept as a patch series in
# kt-kernel/third_party_patches/llama.cpp and applied here, before the
# add_subdirectory() below configures llama.cpp.
#
# Idempotency without a marker file (a marker inside the submodule would show
# up as untracked forever): an already-applied patch fails `git apply --check`
# but succeeds `git apply --reverse --check`.
# ---------------------------------------------------------------------------
set(KT_LLAMA_CPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp)
option(KTRANSFORMERS_LLAMA_BUILD_COPY "Apply vendored llama.cpp patches to a build-local copy" OFF)
if(KTRANSFORMERS_LLAMA_BUILD_COPY)
    set(KT_LLAMA_CPP_COPY_ROOT ${CMAKE_CURRENT_BINARY_DIR}/patched_deps)
    if(NOT EXISTS "${KT_LLAMA_CPP_COPY_ROOT}/llama.cpp/CMakeLists.txt")
        file(COPY "${KT_LLAMA_CPP_DIR}" DESTINATION "${KT_LLAMA_CPP_COPY_ROOT}" PATTERN ".git" EXCLUDE)
    endif()
    set(KT_LLAMA_CPP_DIR "${KT_LLAMA_CPP_COPY_ROOT}/llama.cpp")
    # Headers in the patched copy must precede the original third_party path.
    include_directories(BEFORE "${KT_LLAMA_CPP_COPY_ROOT}")
endif()
set(KT_LLAMA_CPP_PATCH_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party_patches/llama.cpp)
file(GLOB KT_LLAMA_CPP_PATCHES "${KT_LLAMA_CPP_PATCH_DIR}/*.patch")
list(SORT KT_LLAMA_CPP_PATCHES)

if(KT_LLAMA_CPP_PATCHES)
    find_package(Git QUIET)
    if(NOT GIT_EXECUTABLE)
        set(GIT_EXECUTABLE git)
    endif()
endif()

set(KT_LLAMA_GIT_COMMAND ${GIT_EXECUTABLE})
if(KTRANSFORMERS_LLAMA_BUILD_COPY)
    # Otherwise git discovers the outer repository and can silently skip
    # patches whose paths are inside the ignored build directory.
    set(KT_LLAMA_GIT_COMMAND ${CMAKE_COMMAND} -E env
        "GIT_CEILING_DIRECTORIES=${KT_LLAMA_CPP_COPY_ROOT}" ${GIT_EXECUTABLE})
endif()

foreach(KT_PATCH IN LISTS KT_LLAMA_CPP_PATCHES)
    execute_process(
        COMMAND ${KT_LLAMA_GIT_COMMAND} apply --check "${KT_PATCH}"
        WORKING_DIRECTORY ${KT_LLAMA_CPP_DIR}
        RESULT_VARIABLE KT_PATCH_CHECK
        OUTPUT_QUIET
        ERROR_QUIET)
    if(KT_PATCH_CHECK EQUAL 0)
        execute_process(
            COMMAND ${KT_LLAMA_GIT_COMMAND} apply "${KT_PATCH}"
            WORKING_DIRECTORY ${KT_LLAMA_CPP_DIR}
            RESULT_VARIABLE KT_PATCH_APPLY
            ERROR_VARIABLE KT_PATCH_APPLY_ERR)
        if(NOT KT_PATCH_APPLY EQUAL 0)
            message(FATAL_ERROR
                "Failed to apply llama.cpp patch ${KT_PATCH}:\n${KT_PATCH_APPLY_ERR}")
        endif()
        message(STATUS "llama.cpp: applied patch ${KT_PATCH}")
    else()
        execute_process(
            COMMAND ${KT_LLAMA_GIT_COMMAND} apply --reverse --check "${KT_PATCH}"
            WORKING_DIRECTORY ${KT_LLAMA_CPP_DIR}
            RESULT_VARIABLE KT_PATCH_REVERSE_CHECK
            OUTPUT_QUIET
            ERROR_QUIET)
        if(KT_PATCH_REVERSE_CHECK EQUAL 0)
            message(STATUS "llama.cpp: patch already applied, skipping ${KT_PATCH}")
        else()
            if(KTRANSFORMERS_LLAMA_BUILD_COPY)
                message(FATAL_ERROR
                    "llama.cpp patch ${KT_PATCH} neither applies nor is already applied to the build copy.\n"
                    "Remove ${KT_LLAMA_CPP_DIR} and reconfigure to refresh it from the submodule.")
            endif()
            message(FATAL_ERROR
                "llama.cpp patch ${KT_PATCH} neither applies nor is already applied.\n"
                "third_party/llama.cpp is probably not at the pinned commit or has local edits.\n"
                "Reset it and retry:\n"
                "  git submodule update --init --force third_party/llama.cpp\n"
                "  cd third_party/llama.cpp && git apply ${KT_PATCH}")
        endif()
    endif()
endforeach()

if(HOST_IS_RISCV)
    # llama.cpp b3173+'s ggml-cpu/vec.h hard-errors when the compiler assumes
    # finite math (implied by -ffast-math set above).  The flags set after
    # this point only apply to targets defined later, so explicitly relax the
    # flag for the llama.cpp subtree via its build-type agnostic var.
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fno-finite-math-only")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-finite-math-only")
endif()
add_subdirectory(${KT_LLAMA_CPP_DIR} ${CMAKE_CURRENT_BINARY_DIR}/third_party/llama.cpp)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
if(HOST_IS_RISCV)
    # llama.cpp b3173+ no longer propagates its private include dirs; the
    # llamafile/tt sources include "llama.cpp/ggml-impl.h" style paths that
    # resolve against third_party/ (line above) plus these two:
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp/ggml/src)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp/ggml/include)
    # kt_ggml_compat.h: b3173+-compat declarations (task type enum, fp16
    # table, ggml_compute_params) used by cpuinfer.h and the llamafile tree.
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llamafile)
endif()
if(KTRANSFORMERS_USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        message(STATUS "CUDA detected")
        find_package(CUDAToolkit REQUIRED)
        include_directories(${CUDAToolkit_INCLUDE_DIRS})
    else()
        message(FATAL_ERROR "KTRANSFORMERS_USE_CUDA=ON but CUDA compiler not found")
    endif()
    message(STATUS "enabling CUDA")
    enable_language(CUDA)
    add_compile_definitions(KTRANSFORMERS_USE_CUDA=1)

    # Set default CUDA architectures if not specified
    # Target: SM 80/86 (Ampere), 89 (Ada), 90 (Hopper)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
        message(STATUS "CUDA architectures (default): ${CMAKE_CUDA_ARCHITECTURES}")
    else()
        message(STATUS "CUDA architectures (user): ${CMAKE_CUDA_ARCHITECTURES}")
    endif()

    # Optimization flags
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA toolkit: ${CUDAToolkit_VERSION}")
    message(STATUS "CUDA flags: ${CMAKE_CUDA_FLAGS}")
elseif(KTRANSFORMERS_USE_ROCM)
    find_package(HIP REQUIRED)
    if(HIP_FOUND)
        include_directories("${HIP_INCLUDE_DIRS}")
        add_compile_definitions(KTRANSFORMERS_USE_ROCM=1)
    endif()
elseif(KTRANSFORMERS_USE_MUSA)
    if(NOT EXISTS $ENV{MUSA_PATH})
        if(NOT EXISTS /opt/musa)
            set(MUSA_PATH /usr/local/musa)
        else()
            set(MUSA_PATH /opt/musa)
        endif()
    else()
        set(MUSA_PATH $ENV{MUSA_PATH})
    endif()

    list(APPEND CMAKE_MODULE_PATH "${MUSA_PATH}/cmake")

    find_package(MUSAToolkit)
    if(MUSAToolkit_FOUND)
        message(STATUS "MUSA Toolkit found")
        add_compile_definitions(KTRANSFORMERS_USE_MUSA=1)
    endif()
elseif(KTRANSFORMERS_USE_MACA)
    find_path(MACA_INCLUDE_DIR
        NAMES mcr/maca.h
        HINTS "${MACA_PATH}"
        PATH_SUFFIXES include
    )
    find_library(MACA_RUNTIME_LIBRARY
        NAMES mcruntime
        HINTS "${MACA_PATH}"
        PATH_SUFFIXES lib lib64
    )
    find_library(MACA_BLAS_LIBRARY
        NAMES mcblas
        HINTS "${MACA_PATH}"
        PATH_SUFFIXES lib lib64
    )

    if(NOT MACA_INCLUDE_DIR OR NOT MACA_RUNTIME_LIBRARY OR NOT MACA_BLAS_LIBRARY)
        message(FATAL_ERROR "KTRANSFORMERS_USE_MACA=ON but MACA SDK was not found. Set MACA_PATH to the MACA SDK root.")
    endif()

    message(STATUS "MACA SDK found at ${MACA_PATH}")
    message(STATUS "MACA include: ${MACA_INCLUDE_DIR}")
    message(STATUS "MACA runtime: ${MACA_RUNTIME_LIBRARY}")
    message(STATUS "MACA BLAS: ${MACA_BLAS_LIBRARY}")
    include_directories(${MACA_INCLUDE_DIR})
    add_compile_definitions(KTRANSFORMERS_USE_MACA=1)
elseif(KTRANSFORMERS_USE_SYCL)
    message(STATUS "SYCL GPTQ INT4 support enabled")
elseif(KTRANSFORMERS_USE_ASCEND_NPU)
    message(STATUS "Ascend NPU (CANN) backend selected")
    add_compile_definitions(KTRANSFORMERS_USE_ASCEND_NPU=1)
    add_compile_definitions(USE_ASCEND_NPU=1)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(_kt_cann_root "$ENV{ASCEND_TOOLKIT_HOME}")
    elseif(DEFINED ENV{CANN_HOME})
        set(_kt_cann_root "$ENV{CANN_HOME}")
    else()
        set(_kt_cann_root "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
    find_path(ACL_INCLUDE_DIR acl/acl_rt.h
        HINTS "${_kt_cann_root}/include"
        REQUIRED)
    find_library(ASCEND_CL_LIBRARY NAMES ascendcl
        HINTS "${_kt_cann_root}/lib64" "${_kt_cann_root}/runtime/lib64"
        REQUIRED)
    message(STATUS "CANN root: ${_kt_cann_root}")
    message(STATUS "Ascend CL include: ${ACL_INCLUDE_DIR}")
    message(STATUS "Ascend CL library: ${ASCEND_CL_LIBRARY}")
    include_directories(${ACL_INCLUDE_DIR})
elseif(KTRANSFORMERS_CPU_USE_KML)
    message(STATUS "KML CPU detected")
else()
    message(STATUS "No GPU support enabled, building for CPU only")
    add_compile_definitions(KTRANSFORMERS_CPU_ONLY=1)
endif()

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} SOURCE_DIR1)
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend SOURCE_DIR2)
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/operators/llamafile SOURCE_DIR3)
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llamafile SOURCE_DIR4)
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/operators/kvcache SOURCE_DIR5)
# message(STATUS "SOURCE_DIR3: ${SOURCE_DIR3}")

# riscv64: RVV MoE operator backends (rv64_*), the RISC-V counterpart of the
# x86 operators/avx2 directory.  The .hpp files there are header-only and are
# pulled in via ext_bindings.cpp / rv64_moe_base.hpp; no .cpp needed, but the
# include path must exist so headers resolve.
if(HOST_IS_RISCV)
    add_compile_definitions(KT_RVV=1)
endif()

# arm64
if(NOT HOST_IS_X86 AND KTRANSFORMERS_CPU_USE_KML)
    aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/operators/kml SOURCE_DIR6)
    if(NOT KTRANSFORMERS_CPU_MLA)
        list(REMOVE_ITEM SOURCE_DIR6 ${CMAKE_CURRENT_SOURCE_DIR}/operators/kml/mla/)
    endif()
endif()
# message(STATUS "SOURCE_DIR6: ${SOURCE_DIR6}")

if(KTRANSFORMERS_CPU_MOE_KERNEL)
    aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/la SOURCE_DIR7)
    if(KTRANSFORMERS_CPU_MOE_AMD)
        aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mat_kernel/aocl_kernel SOURCE_DIR7_KERNEL)
        add_compile_definitions(USE_MOE_KERNEL_AMD=1)
    elseif(NOT HOST_IS_X86 AND KTRANSFORMERS_CPU_USE_KML)
        aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mat_kernel/kml_kernel SOURCE_DIR7_KERNEL)
    endif()
    list(APPEND SOURCE_DIR7 ${SOURCE_DIR7_KERNEL})
    if(NOT KTRANSFORMERS_CPU_MLA)
        list(REMOVE_ITEM SOURCE_DIR7 ${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mla/)
    endif()
    add_compile_definitions(USE_MOE_KERNEL=1)
endif()
message(STATUS "SOURCE_DIR7: ${SOURCE_DIR7}")



set(ALL_SOURCES ${SOURCE_DIR1} ${SOURCE_DIR2} ${SOURCE_DIR3} ${SOURCE_DIR4} ${SOURCE_DIR5} ${SOURCE_DIR6} ${SOURCE_DIR7})

# Gradient clipping must propagate NaN/Inf even though the other KT kernels use fast-math.
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/bf16_sumsq.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math")

file(GLOB_RECURSE FMT_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
)
# Exclude third_party directory
list(FILTER FMT_SOURCES EXCLUDE REGEX "/third_party/")

## Locate a specific clang-format executable to avoid version drift
## Prefer newer versions first to support modern .clang-format keys
## You can override by passing -DCLANG_FORMAT_BIN=/full/path/to/clang-format
if(NOT DEFINED CLANG_FORMAT_BIN)
    set(_CF_HINTS
        $ENV{CONDA_PREFIX}/bin
        $ENV{MAMBA_ROOT_PREFIX}/envs/$ENV{CONDA_DEFAULT_ENV}/bin
        $ENV{VIRTUAL_ENV}/bin
        $ENV{HOME}/.local/bin
    )
    find_program(CLANG_FORMAT_BIN
        NAMES clang-format-20 clang-format-19 clang-format-18 clang-format-17 clang-format-16 clang-format-15 clang-format
        HINTS ${_CF_HINTS}
    )
endif()
if(NOT CLANG_FORMAT_BIN)
    message(WARNING "ONLY for developer: clang-format not found. Please install clang-format (>=18) or pass -DCLANG_FORMAT_BIN=/full/path and reconfigure.")
else()
    execute_process(
        COMMAND ${CLANG_FORMAT_BIN} --version
        OUTPUT_VARIABLE _CLANG_FORMAT_VER
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    # message(STATUS "CMake PATH: $ENV{PATH}")
    # Parse version string, e.g. "Ubuntu clang-format version 19.1.0" or "clang-format version 18.1.8"
    string(REGEX MATCH "version[ ]+([0-9]+(\\.[0-9]+)*)" _CF_VER_MATCH "${_CLANG_FORMAT_VER}")
    if(NOT _CF_VER_MATCH)
        message(WARNING "Failed to parse clang-format version from: ${_CLANG_FORMAT_VER}")
    endif()
    set(CLANG_FORMAT_VERSION "${CMAKE_MATCH_1}")
    message(STATUS "Using clang-format ${CLANG_FORMAT_VERSION} at ${CLANG_FORMAT_BIN}")
    if(CLANG_FORMAT_VERSION VERSION_LESS "18.0.0")
        message(WARNING "clang-format >=18.0.0 required (found ${CLANG_FORMAT_VERSION} at ${CLANG_FORMAT_BIN}).\n"
                            "Tip: Ensure your desired clang-format (e.g., conda's ${CONDA_PREFIX}/bin/clang-format) is earlier in PATH when running CMake,\n"
                            "or pass -DCLANG_FORMAT_BIN=/full/path/to/clang-format.")
    endif()
    add_custom_target(
        format
        COMMAND ${CLANG_FORMAT_BIN}
                -i
                -style=file
                -fallback-style=none
                ${FMT_SOURCES}
        COMMENT "Running clang-format on all source files"
    )

    # Optional: target to check formatting without modifying files (CI-friendly)
    add_custom_target(
        format-check
        COMMAND ${CLANG_FORMAT_BIN}
                -n --Werror
                -style=file
                -fallback-style=none
                ${FMT_SOURCES}
        COMMENT "Checking clang-format on all source files"
    )
endif()

include(FindPkgConfig)
if(PKG_CONFIG_FOUND)
    pkg_search_module(HWLOC REQUIRED IMPORTED_TARGET hwloc)
else(PKG_CONFIG_FOUND)
    message(FATAL_ERROR "FindHWLOC needs pkg-config program and PKG_CONFIG_PATH must contain the path to hwloc.pc file.")
endif(PKG_CONFIG_FOUND)


add_library(llamafile STATIC ${SOURCE_DIR4})


if(CPUINFER_ENABLE_LTO)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    # Use THIN_LTO keyword only if supported compiler (Clang). GCC ignores it.
    pybind11_add_module(${PROJECT_NAME} MODULE THIN_LTO ${ALL_SOURCES})
    message(STATUS "LTO: enabled")
else()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
    pybind11_add_module(${PROJECT_NAME} MODULE ${ALL_SOURCES})
    message(STATUS "LTO: disabled")
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE ${CMAKE_DL_LIBS})

if(KTRANSFORMERS_CPU_USE_ONEDNN_VNNI)
    if(KTRANSFORMERS_ONEDNN_SOURCE_DIR)
        if(NOT EXISTS "${KTRANSFORMERS_ONEDNN_SOURCE_DIR}/CMakeLists.txt")
            message(FATAL_ERROR "KTRANSFORMERS_ONEDNN_SOURCE_DIR is not a oneDNN source tree: ${KTRANSFORMERS_ONEDNN_SOURCE_DIR}")
        endif()
        set(DNNL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(DNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(DNNL_BUILD_GRAPH OFF CACHE BOOL "" FORCE)
        set(DNNL_CPU_RUNTIME SEQ CACHE STRING "" FORCE)
        set(DNNL_GPU_RUNTIME NONE CACHE STRING "" FORCE)
        set(DNNL_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
        set(DNNL_EXPERIMENTAL_UKERNEL ON CACHE BOOL "" FORCE)
        add_subdirectory("${KTRANSFORMERS_ONEDNN_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/third_party/onednn" EXCLUDE_FROM_ALL)
        set(_KT_ONEDNN_TARGET dnnl)
    else()
        find_package(dnnl 3.9 CONFIG REQUIRED)
        set(_KT_ONEDNN_TARGET DNNL::dnnl)
    endif()
    target_compile_definitions(${PROJECT_NAME} PRIVATE KTRANSFORMERS_USE_ONEDNN_VNNI=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${_KT_ONEDNN_TARGET})
    if(TARGET test_onednn_int8_brgemm)
        target_compile_definitions(test_onednn_int8_brgemm PRIVATE KTRANSFORMERS_USE_ONEDNN_VNNI=1)
        target_link_libraries(test_onednn_int8_brgemm PRIVATE ${_KT_ONEDNN_TARGET})
    endif()
    message(STATUS "INT8 AVX512-VNNI backend: oneDNN BRGEMM enabled")
endif()

if(KTRANSFORMERS_USE_SYCL)
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_SYCL=1)
    target_compile_options(${PROJECT_NAME} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fsycl>"
        "$<$<COMPILE_LANGUAGE:CXX>:-fsycl-targets=spir64>"
        "$<$<COMPILE_LANGUAGE:CXX>:-fp-model=precise>"
    )
    target_link_options(${PROJECT_NAME} PRIVATE -fsycl -fsycl-targets=spir64)

    # The Python MoE path schedules CPUInfer work from a CUDA stream. SYCL
    # supplies the expert kernels, while cudart supplies only this host callback
    # bridge; no CUDA kernels or CUDA language compilation are enabled here.
    find_package(CUDAToolkit QUIET)
    if(NOT CUDAToolkit_FOUND)
        message(FATAL_ERROR "KTRANSFORMERS_USE_SYCL=ON requires the CUDA toolkit for CPUInfer host-stream scheduling. Set CUDAToolkit_ROOT or CUDA_HOME.")
    endif()
    target_compile_definitions(${PROJECT_NAME} PRIVATE KTRANSFORMERS_USE_CUDA_HOST_CALLBACKS=1)
    target_include_directories(${PROJECT_NAME} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)
    message(STATUS "SYCL GPTQ INT4: CUDA host-stream bridge enabled with cudart ${CUDAToolkit_VERSION}")
endif()

if(KTRANSFORMERS_ENABLE_CPPTRACE)
    include(FetchContent)
    FetchContent_Declare(
      cpptrace
      GIT_REPOSITORY https://github.com/jeremy-rifkin/cpptrace.git
      GIT_TAG        v1.0.4
    )
    FetchContent_MakeAvailable(cpptrace)
    target_link_libraries(${PROJECT_NAME} PRIVATE cpptrace::cpptrace)
    target_compile_definitions(${PROJECT_NAME} PRIVATE KTRANSFORMERS_ENABLE_CPPTRACE=1)
    message(STATUS "cpptrace: enabled")
endif()

# If BLIS was detected earlier, apply its include directory and library to the
# created Python extension target. We only do this after the module target
# (${PROJECT_NAME}) has been created by pybind11_add_module().
if(DEFINED _KT_BLIS_INCLUDE_DIR AND DEFINED _KT_BLIS_LIBRARY)
    if(TARGET ${PROJECT_NAME})
        target_include_directories(${PROJECT_NAME} PRIVATE ${_KT_BLIS_INCLUDE_DIR})
        target_link_libraries(${PROJECT_NAME} PRIVATE ${_KT_BLIS_LIBRARY})
    else()
        message(WARNING "BLIS was detected earlier but ${PROJECT_NAME} target was not found when attempting to apply BLIS link/include settings.")
    endif()
endif()

# Ensure the module target also has correct RPATH when conda is active
if(TARGET ${PROJECT_NAME} AND DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}")
    set_target_properties(${PROJECT_NAME} PROPERTIES
        BUILD_RPATH "$ENV{CONDA_PREFIX}/lib"
        INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib"
        SKIP_BUILD_RPATH OFF
    )
endif()
if(KTRANSFORMERS_USE_SYCL)
    include(cmake/SYCLRuntime.cmake)
    kt_add_sycl_runtime_rpath(${PROJECT_NAME})
endif()
if(KTRANSFORMERS_USE_INTEL_NPU)
    if(NOT HOST_IS_X86 OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "Intel NPU expert prefill requires x86 Linux")
    endif()
    # Keep OpenVINO's compilation settings local to the host-side backend.
    add_subdirectory(operators/intel_npu)
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_INTEL_NPU=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE kt_intel_npu_prefill)
    if(KTRANSFORMERS_USE_SYCL)
        find_path(KT_LEVEL_ZERO_INCLUDE level_zero/ze_api.h REQUIRED)
        find_library(KT_LEVEL_ZERO_LOADER ze_loader REQUIRED)
        target_include_directories(${PROJECT_NAME} PRIVATE "${KT_LEVEL_ZERO_INCLUDE}")
        target_link_libraries(${PROJECT_NAME} PRIVATE "${KT_LEVEL_ZERO_LOADER}")
    endif()
endif()
if(NOT HOST_IS_X86 AND KTRANSFORMERS_CPU_USE_KML)
    message(STATUS "KML CPU detected")

    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mat_kernel/kml_kernel/prefillgemm)
    target_link_libraries(${PROJECT_NAME} PRIVATE prefillint8gemm)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mat_kernel/kml_kernel/prefillgemm_int4)
    target_link_libraries(${PROJECT_NAME} PRIVATE prefillint4gemm)

    set(DECODE_GEMM_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mat_kernel/kml_kernel/batch_gemm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/operators/moe_kernel/mat_kernel/kml_kernel/batch_gemm_kernels.cpp
    )
    add_library(decode_gemm SHARED ${DECODE_GEMM_SOURCES})
    target_link_libraries(${PROJECT_NAME} PRIVATE decode_gemm)  
    if(KTRANSFORMERS_CPU_MLA)
        target_link_libraries(${PROJECT_NAME} PRIVATE kml_rt)
    endif()
    target_compile_definitions(${PROJECT_NAME} PRIVATE CPU_USE_KML)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE llama PkgConfig::HWLOC OpenMP::OpenMP_CXX)
if(KTRANSFORMERS_USE_ASCEND_NPU AND ASCEND_CL_LIBRARY)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${ASCEND_CL_LIBRARY})
    target_include_directories(${PROJECT_NAME} PRIVATE ${ACL_INCLUDE_DIR})
endif()
if(NOT HOST_IS_X86 AND KTRANSFORMERS_CPU_USE_KML)
    if(KTRANSFORMERS_CPU_DEBUG)
        # add_executable(convert-test ${CMAKE_CURRENT_SOURCE_DIR}/operators/kml/convert-test.cpp)
        # target_link_libraries(convert-test llama)
        file(GLOB KML_TEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/operators/kml/test/*.cpp")
        foreach(test_src ${KML_TEST_SOURCES})
            # 获取不带扩展名的文件名作为 target 名
            get_filename_component(test_name ${test_src} NAME_WE)
            add_executable(${test_name} ${test_src} ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend/shared_mem_buffer.cpp)
            if(KTRANSFORMERS_CPU_MLA)
                target_link_libraries(${test_name} llama OpenMP::OpenMP_CXX numa kml_rt)
            endif()
        endforeach()
    endif()
endif()



if(KTRANSFORMERS_USE_CUDA)
    add_compile_definitions(USE_CUDA=1)
    # Link CUDA runtime (static or dynamic)
    if(KTRANSFORMERS_CUDA_STATIC_RUNTIME)
        # Platform-aware static library path
        if(WIN32)
            set(CUDART_STATIC_LIB "${CUDAToolkit_LIBRARY_DIR}/cudart_static.lib")
        else()
            set(CUDART_STATIC_LIB "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a")
        endif()

        if(EXISTS "${CUDART_STATIC_LIB}")
            target_link_libraries(${PROJECT_NAME} PRIVATE "${CUDART_STATIC_LIB}")
            message(STATUS "CUDA runtime: static (${CUDART_STATIC_LIB})")

            # Linux needs additional libs for static cudart
            if(UNIX AND NOT APPLE)
                target_link_libraries(${PROJECT_NAME} PRIVATE rt pthread dl)
            endif()
        else()
            message(WARNING "Static CUDA runtime not found, using dynamic")
            target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)
        endif()
    else()
        # Dynamic linking
        target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)
        message(STATUS "CUDA runtime: dynamic")
    endif()
endif()
if(KTRANSFORMERS_USE_ROCM)
    add_compile_definitions(USE_HIP=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE "${ROCM_PATH}/lib/libamdhip64.so")
    message(STATUS "Building for HIP")
endif()
if(KTRANSFORMERS_USE_MUSA)
    add_compile_definitions(USE_MUSA=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE MUSA::musart)
    message(STATUS "Building for MUSA")
endif()
if(KTRANSFORMERS_USE_MACA)
    add_compile_definitions(USE_MACA=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${MACA_RUNTIME_LIBRARY} ${MACA_BLAS_LIBRARY})
    message(STATUS "Building for MACA")
endif()



find_library(NUMA_LIBRARY NAMES numa)
if(NUMA_LIBRARY)
    message(STATUS "NUMA library found: ${NUMA_LIBRARY} - enabling NUMA support")
    target_link_libraries(${PROJECT_NAME} PRIVATE ${NUMA_LIBRARY})
else()
    message(FATAL_ERROR "NUMA library not found, please install NUMA, sudo apt install libnuma-dev")
endif()
