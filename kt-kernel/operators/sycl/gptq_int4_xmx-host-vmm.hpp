// SPDX-License-Identifier: Apache-2.0
// Weight-only CPU-visible Level Zero virtual ranges.
#pragma once

#include <level_zero/ze_api.h>

#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <vector>

#include "gptq_int4_sycl-runtime.hpp"

namespace sycl_xmx {
inline bool low_memory_enabled() {
  const char* mode = std::getenv("KT_SYCL_NPU_PREFILL");
  const char* setting = std::getenv("KT_SYCL_XMX_LOW_MEMORY");
  return (mode && std::string_view(mode) == "hot") || (setting && std::string_view(setting) == "1");
}
template <class T>
class WeightUSM {
 public:
  T* data = nullptr;
  WeightUSM() = default;
  WeightUSM(const WeightUSM&) = delete;
  WeightUSM& operator=(const WeightUSM&) = delete;
  ~WeightUSM() { release(); }

  void reserve(size_t count) {
    if (count <= capacity_) return;
    if (!low_memory_enabled()) {
      release();
      ctx_ = nullptr;
      data = sycl_int4::usm_alloc<T>(count, "XMX weight");
      capacity_ = count;
      return;
    }
    release();
    auto& q = sycl_int4::queue();
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero)
      throw std::runtime_error("Low-memory XMX weights require the Level Zero SYCL backend");
    ctx_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    auto dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    size_t page = 0;
    check(zeVirtualMemQueryPageSize(ctx_, dev, chunk, &page), "query page size");
    if (!page || chunk % page) throw std::runtime_error("XMX VMM unsupported page size");
    auto pieces = (count * sizeof(T) + chunk - 1) / chunk;
    mem_.reserve(pieces);
    size_ = pieces * chunk;
    void* ptr = nullptr;
    check(zeVirtualMemReserve(ctx_, nullptr, size_, &ptr), "reserve");
    data = static_cast<T*>(ptr);
    try {
      ze_physical_mem_desc_t desc{ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC, nullptr, ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_HOST,
                                  chunk};
      for (size_t i = 0; i < pieces; ++i) {
        ze_physical_mem_handle_t h = nullptr;
        check(zePhysicalMemCreate(ctx_, dev, &desc, &h), "allocate");
        mem_.push_back(h);
        check(zeVirtualMemMap(ctx_, bytes(i), chunk, h, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE), "map");
        ++mapped_;
      }
    } catch (...) {
      release();
      throw;
    }
    capacity_ = count;
  }

 private:
  static constexpr size_t chunk = 512 * 1024;
  size_t capacity_ = 0, size_ = 0, mapped_ = 0;
  ze_context_handle_t ctx_ = nullptr;
  std::vector<ze_physical_mem_handle_t> mem_;
  char* bytes(size_t i) { return reinterpret_cast<char*>(data) + i * chunk; }
  static void check(ze_result_t status, const char* op) {
    if (status != ZE_RESULT_SUCCESS)
      throw std::runtime_error(std::string("XMX host VMM ") + op + ": " + std::to_string(status));
  }
  void release() {
    if (!data) return;
    if (ctx_) {
      for (size_t i = 0; i < mapped_; ++i) zeVirtualMemUnmap(ctx_, bytes(i), chunk);
      for (auto h : mem_) zePhysicalMemDestroy(ctx_, h);
      zeVirtualMemFree(ctx_, data, size_);
      mem_.clear();
    } else {
      sycl_int4::usm_free(data);
    }
    data = nullptr;
    ctx_ = nullptr;
    capacity_ = mapped_ = 0;
  }
};
}  // namespace sycl_xmx
