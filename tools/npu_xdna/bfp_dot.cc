#include <aie_api/aie.hpp>
#include <cstdint>

constexpr int M = BLOCK_M;
constexpr int N = BLOCK_N;
constexpr int K = BLOCK_K;
constexpr int ROW_A = M / 8;
constexpr int COL_A = K / 8;
constexpr int COL_B = N / 8;

static_assert(M % 16 == 0, "BLOCK_M must be a multiple of 16");
static_assert(N % 16 == 0, "BLOCK_N must be a multiple of 16");
static_assert(K % 8 == 0, "BLOCK_K must be a multiple of 8");

alignas(64) static float g_acc[M * N];

extern "C" void bfp_setup() {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
}

// A and B are pre-paired in 16-row (2x8) strips along K:
//   A: [yp in 0..M/16-1][k in 0..K/8-1][sub in 0..1][72B v64bfp16ebs8]
//   B: [xp in 0..N/16-1][k in 0..K/8-1][sub in 0..1][72B v64bfp16ebs8]
// Result: ZERO pop_seek() inside the K-loop! Both lf0 (A) and lf1 (B) stream sequentially
// at 1.0 MAC/cycle with ZERO stack spills!

extern "C" void bfp_dot_first(const uint8_t *__restrict a_raw,
                              const uint8_t *__restrict b_raw) {
  const auto *__restrict pA = reinterpret_cast<const bfp16ebs8 *>(a_raw);
  const auto *__restrict pB = reinterpret_cast<const bfp16ebs8 *>(b_raw);
  float *__restrict pC = g_acc;

  constexpr unsigned ntiles = (ROW_A / 2) * (COL_B / 2);
  for (unsigned zj = 0; zj < ntiles; ++zj) {
    const unsigned yp = zj / (COL_B / 2);
    const unsigned xp = zj % (COL_B / 2);
    const unsigned y = 2 * yp;
    const unsigned x = 2 * xp;

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pAIn(pA);
    pAIn.seek(yp * 2 * COL_A);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pBIn(pB);
    pBIn.seek(xp * 2 * COL_A);

    auto A0 = pAIn.pop();
    auto A1 = pAIn.pop();
    auto B0 = pBIn.pop();
    auto B1 = pBIn.pop();

    aie::accum<accfloat, 64> c00 = mul_8x8_8x8T(A0, B0);
    aie::accum<accfloat, 64> c01 = mul_8x8_8x8T(A0, B1);
    aie::accum<accfloat, 64> c10 = mul_8x8_8x8T(A1, B0);
    aie::accum<accfloat, 64> c11 = mul_8x8_8x8T(A1, B1);

#if UNROLL
#pragma clang loop unroll(full)
#else
#pragma clang loop unroll(disable)
#endif
    for (unsigned i = 1; i < COL_A; ++i) {
      A0 = pAIn.pop();
      A1 = pAIn.pop();
      B0 = pBIn.pop();
      B1 = pBIn.pop();

      c00 = mac_8x8_8x8T(A0, B0, c00);
      c01 = mac_8x8_8x8T(A0, B1, c01);
      c10 = mac_8x8_8x8T(A1, B0, c10);
      c11 = mac_8x8_8x8T(A1, B1, c11);
    }

    float *pc0 = pC + (y * COL_B + x) * 64;
    float *pc1 = pc0 + COL_B * 64;
    aie::store_v(pc0, c00.to_vector<float>());
    aie::store_v(pc0 + 64, c01.to_vector<float>());
    aie::store_v(pc1, c10.to_vector<float>());
    aie::store_v(pc1 + 64, c11.to_vector<float>());
  }
}

extern "C" void bfp_dot_mid(const uint8_t *__restrict a_raw,
                            const uint8_t *__restrict b_raw) {
  const auto *__restrict pA = reinterpret_cast<const bfp16ebs8 *>(a_raw);
  const auto *__restrict pB = reinterpret_cast<const bfp16ebs8 *>(b_raw);
  float *__restrict pC = g_acc;

  constexpr unsigned ntiles = (ROW_A / 2) * (COL_B / 2);
  for (unsigned zj = 0; zj < ntiles; ++zj) {
    const unsigned yp = zj / (COL_B / 2);
    const unsigned xp = zj % (COL_B / 2);
    const unsigned y = 2 * yp;
    const unsigned x = 2 * xp;

    float *pc0 = pC + (y * COL_B + x) * 64;
    float *pc1 = pc0 + COL_B * 64;
    aie::accum<accfloat, 64> c00(aie::load_v<64>(pc0));
    aie::accum<accfloat, 64> c01(aie::load_v<64>(pc0 + 64));
    aie::accum<accfloat, 64> c10(aie::load_v<64>(pc1));
    aie::accum<accfloat, 64> c11(aie::load_v<64>(pc1 + 64));

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pAIn(pA);
    pAIn.seek(yp * 2 * COL_A);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pBIn(pB);
    pBIn.seek(xp * 2 * COL_A);

#if UNROLL
#pragma clang loop unroll(full)
#else
#pragma clang loop unroll(disable)
#endif
    for (unsigned i = 0; i < COL_A; ++i) {
      auto A0 = pAIn.pop();
      auto A1 = pAIn.pop();
      auto B0 = pBIn.pop();
      auto B1 = pBIn.pop();

      c00 = mac_8x8_8x8T(A0, B0, c00);
      c01 = mac_8x8_8x8T(A0, B1, c01);
      c10 = mac_8x8_8x8T(A1, B0, c10);
      c11 = mac_8x8_8x8T(A1, B1, c11);
    }

    aie::store_v(pc0, c00.to_vector<float>());
    aie::store_v(pc0 + 64, c01.to_vector<float>());
    aie::store_v(pc1, c10.to_vector<float>());
    aie::store_v(pc1 + 64, c11.to_vector<float>());
  }
}

#if defined(OUT_F32) && OUT_F32
extern "C" void bfp_dot_last(const uint8_t *__restrict a_raw,
                             const uint8_t *__restrict b_raw,
                             float *__restrict out) {
#else
extern "C" void bfp_dot_last(const uint8_t *__restrict a_raw,
                             const uint8_t *__restrict b_raw,
                             bfloat16 *__restrict out) {
#endif
  const auto *__restrict pA = reinterpret_cast<const bfp16ebs8 *>(a_raw);
  const auto *__restrict pB = reinterpret_cast<const bfp16ebs8 *>(b_raw);
  const float *__restrict pC = g_acc;

  constexpr unsigned ntiles = (ROW_A / 2) * (COL_B / 2);
  for (unsigned zj = 0; zj < ntiles; ++zj) {
    const unsigned yp = zj / (COL_B / 2);
    const unsigned xp = zj % (COL_B / 2);
    const unsigned y = 2 * yp;
    const unsigned x = 2 * xp;

    const float *pc0 = pC + (y * COL_B + x) * 64;
    const float *pc1 = pc0 + COL_B * 64;
    aie::accum<accfloat, 64> c00(aie::load_v<64>(pc0));
    aie::accum<accfloat, 64> c01(aie::load_v<64>(pc0 + 64));
    aie::accum<accfloat, 64> c10(aie::load_v<64>(pc1));
    aie::accum<accfloat, 64> c11(aie::load_v<64>(pc1 + 64));

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pAIn(pA);
    pAIn.seek(yp * 2 * COL_A);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pBIn(pB);
    pBIn.seek(xp * 2 * COL_A);

#if UNROLL
#pragma clang loop unroll(full)
#else
#pragma clang loop unroll(disable)
#endif
    for (unsigned i = 0; i < COL_A; ++i) {
      auto A0 = pAIn.pop();
      auto A1 = pAIn.pop();
      auto B0 = pBIn.pop();
      auto B1 = pBIn.pop();

      c00 = mac_8x8_8x8T(A0, B0, c00);
      c01 = mac_8x8_8x8T(A0, B1, c01);
      c10 = mac_8x8_8x8T(A1, B0, c10);
      c11 = mac_8x8_8x8T(A1, B1, c11);
    }

    auto *po0 = out + (y * COL_B + x) * 64;
    auto *po1 = po0 + COL_B * 64;
#if defined(OUT_F32) && OUT_F32
    aie::store_v(po0, c00.to_vector<float>());
    aie::store_v(po0 + 64, c01.to_vector<float>());
    aie::store_v(po1, c10.to_vector<float>());
    aie::store_v(po1 + 64, c11.to_vector<float>());
#else
    aie::store_v(po0, c00.to_vector<bfloat16>());
    aie::store_v(po0 + 64, c01.to_vector<bfloat16>());
    aie::store_v(po1, c10.to_vector<bfloat16>());
    aie::store_v(po1 + 64, c11.to_vector<bfloat16>());
#endif
  }
}
