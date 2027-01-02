// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "operators/amx/la/amx_kernels.hpp"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
namespace {

using KUnblk = amx::GemmKernel224Int4SmallKGroup;
using KBlk = amx::GemmKernel224Int4SmallKGroupBlocked;

static void* alloc64(size_t bytes) {
  void* p = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) std::abort();
  return p;
}

static double scalar_dot_unblk(KUnblk::BufferA& ba, KUnblk::BufferB& bb, int row, int col, int m, int k) {
  const int groups = k / 32;
  double acc = 0.0;
  for (int g = 0; g < groups; ++g) {
    int32_t dot = 0;
    for (int o = 0; o < 32; ++o) {
      const int kk = g * 32 + o;
      const uint8_t packed = bb.b[size_t(col) * k / 2 + kk / 2];
      const int w = ((packed >> ((kk & 1) * 4)) & 15) - 8;
      dot += int(*ba.get_submat(m, k, row, kk)) * w;
    }
    acc += double(dot) * double(ba.d[size_t(row) * groups + g]) * double(bb.d[size_t(col) * groups + g]);
  }
  return acc;
}

static double scalar_dot_blk(KBlk::BufferA& ba, KBlk::BufferB& bb, int row, int col, int m, int k) {
  const int groups = k / 32;
  double acc = 0.0;
  for (int g = 0; g < groups; ++g) {
    int32_t dot = 0;
    const uint8_t* b_tile = bb.get_kblock(col, g * 32) + ((g & 1) * 16);
    for (int o = 0; o < 32; ++o) {
      const uint8_t packed = b_tile[o / 2];
      const int w = ((packed >> ((o & 1) * 4)) & 15) - 8;
      dot += int(*ba.get_submat(m, k, row, g * 32 + o)) * w;
    }
    acc += double(dot) * double(ba.d[size_t(row) * groups + g]) * double(bb.d[size_t(col) * groups + g]);
  }
  return acc;
}

template <class K>
static int test_kernel(bool blocked, bool use_vec_entry) {
  std::mt19937 rng(blocked ? 2027 : 2026);
  struct Shape {
    int m, n, k;
  };
  const Shape shapes_unblk[] = {
      {1, 32, 32},    {1, 96, 96},     {2, 32, 96},     {3, 96, 96},
      {4, 96, 128},   {7, 64, 1024},   {8, 96, 2048},   {12, 96, 1056},
      {15, 64, 1024}, {16, 96, 2048},  {17, 64, 1056},  {23, 96, 1024},
      {31, 64, 1024}, {32, 64, 1024},  {33, 96, 1056},  {48, 288, 2048},
      {1, 32, 7232},  {17, 64, 7232},  {33, 96, 7232},
  };
  const Shape shapes_blk[] = {
      {1, 32, 64},    {1, 96, 128},    {2, 32, 128},    {3, 96, 128},
      {4, 96, 128},   {7, 64, 1024},   {8, 96, 2048},   {12, 96, 1024},
      {15, 64, 1024}, {16, 96, 2048},  {17, 64, 1024},  {23, 96, 1024},
      {31, 64, 1024}, {32, 64, 1024},  {33, 96, 1024},  {48, 288, 2048},
      {1, 32, 7232},  {17, 64, 7232},  {33, 96, 7232},
  };

  const Shape* shape_list = blocked ? shapes_blk : shapes_unblk;
  const size_t shape_count = blocked ? (sizeof(shapes_blk) / sizeof(shapes_blk[0]))
                                     : (sizeof(shapes_unblk) / sizeof(shapes_unblk[0]));
  for (size_t si = 0; si < shape_count; ++si) {
    const auto& s = shape_list[si];
    constexpr int gs = 32;
    const int ng = s.k / gs;
    const size_t asz = K::BufferA::required_size(s.m, s.k, gs);
    const size_t bsz = K::BufferB::required_size(s.n, s.k, gs);
    const size_t csz = K::BufferC::required_size(s.m, s.n);

    void* ap = alloc64(asz);
    void* bp = alloc64(bsz);
    void* cp = alloc64(csz + 64);
    std::memset(ap, 0, asz);
    std::memset(bp, 0, bsz);

    typename K::BufferA ba(s.m, s.k, gs, ap);
    typename K::BufferB bb(s.n, s.k, gs, bp);
    typename K::BufferC bc(s.m, s.n, cp);

    for (int i = 0; i < s.m * s.k; ++i) ba.a[i] = int8_t(int(rng() % 255) - 127);
    for (int i = 0; i < s.m * ng; ++i) ba.d[i] = float(1 + rng() % 128) / 32768.0f;
    for (int i = 0; i < s.n * ng; ++i) bb.d[i] = float(1 + rng() % 128) / 32768.0f;

    std::vector<uint8_t> raw_b(size_t(s.n) * s.k / 2);
    for (auto& x : raw_b) x = uint8_t(rng() & 0xFF);
    const int nth_b = K::recommended_nth(s.n);
    for (int t = 0; t < nth_b; ++t) bb.from_raw_mat(raw_b.data(), t, nth_b);

    // Exercise both single-partition and multi-partition (ith/nth) splits.
    const int nth_list[] = {1, std::min(nth_b, 3)};
    for (int nth : nth_list) {
      std::memset(cp, 0x5A, csz + 64);
      for (int ith = 0; ith < nth; ++ith) {
        if (use_vec_entry) {
          if constexpr (std::is_same_v<K, KUnblk>) {
            KUnblk::integer_mat_vec_kgroup(s.m, s.n, s.k, gs, &ba, &bb, &bc, ith, nth);
          } else {
            KBlk::integer_mat_vec_kgroup(s.m, s.n, s.k, gs, &ba, &bb, &bc, ith, nth);
          }
        } else {
          if constexpr (std::is_same_v<K, KUnblk>) {
            KUnblk::integer_mat_mat_kgroup(s.m, s.n, s.k, gs, &ba, &bb, &bc, ith, nth);
          } else {
            KBlk::integer_mat_mat_kgroup(s.m, s.n, s.k, gs, &ba, &bb, &bc, ith, nth);
          }
        }
      }

      // Check guard bytes.
      const uint8_t* guard = static_cast<const uint8_t*>(cp) + csz;
      for (int i = 0; i < 64; ++i) {
        if (guard[i] != 0x5A) {
          std::fprintf(stderr, "guard byte overrun (blocked=%d vec=%d m=%d n=%d k=%d)\n", (int)blocked,
                       (int)use_vec_entry, s.m, s.n, s.k);
          std::free(ap);
          std::free(bp);
          std::free(cp);
          return 1;
        }
      }

      // Check numerical parity against exact FP64 dequantized dot product across all partitions.
      for (int ith = 0; ith < nth; ++ith) {
        auto [ns, ne] = K::split_range_n(s.n, ith, nth);
        for (int r = 0; r < s.m; ++r) {
          for (int c = ns; c < ne; ++c) {
            double ref;
            if constexpr (std::is_same_v<K, KBlk>) {
              ref = scalar_dot_blk(ba, bb, r, c, s.m, s.k);
            } else {
              ref = scalar_dot_unblk(ba, bb, r, c, s.m, s.k);
            }
            const float got = *bc.get_submat(s.m, s.n, r, c);
            const double err = std::fabs(double(got) - ref);
            const double tol = 1e-6 + 2e-5 * std::fabs(ref);
            if (!std::isfinite(got) || err > tol) {
              std::fprintf(stderr,
                           "mismatch (blocked=%d vec=%d nth=%d) m=%d n=%d k=%d (%d,%d): got=%.6g ref=%.6g err=%.3e\n",
                           (int)blocked, (int)use_vec_entry, nth, s.m, s.n, s.k, r, c, got, ref, err);
              std::free(ap);
              std::free(bp);
              std::free(cp);
              return 2;
            }
          }
        }
      }
    }

    std::free(ap);
    std::free(bp);
    std::free(cp);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 3 && (std::atoi(argv[1]) == 0 || std::atoi(argv[2]) == 0 || std::atoi(argv[3]) == 0)) {
    std::puts("SKIP: requires AVX-512F + AVX-512BW + AVX-512VNNI");
    return 0;
  }
  if (int rc = test_kernel<KUnblk>(false, false)) return rc;
  if (int rc = test_kernel<KUnblk>(false, true)) return rc;
  if (int rc = test_kernel<KBlk>(true, false)) return rc;
  if (int rc = test_kernel<KBlk>(true, true)) return rc;
  std::puts("PASS: test_amx_small_kgroup_int4");
  return 0;
}
#else
int main() {
  std::puts("SKIP: requires AVX-512F + AVX-512BW + AVX-512VNNI");
  return 0;
}
#endif
