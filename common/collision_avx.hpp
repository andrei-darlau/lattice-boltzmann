#pragma once

#if !defined(LBM_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define LBM_AVX_COLLISION 1
#endif

#ifdef LBM_AVX_COLLISION
#include <cmath>
#include <cstddef>
#include <limits>

namespace lbm_simd {

#if defined(__clang__)
#define LBM_UNROLL_STENCIL _Pragma("clang loop unroll(full)")
#else
#define LBM_UNROLL_STENCIL _Pragma("GCC unroll 19")
#endif

struct MomentsFour {
  __m256d rho, ux, uy, uz;
};

__attribute__((target("avx")))
inline MomentsFour moments_four(const __m256d (&f)[19]) {
  const __m256d rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                   +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  return {rho,
    (f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14])/rho,
    (f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18])/rho,
    (f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18])/rho};
}

__attribute__((target("avx")))
inline bool valid_density(__m256d rho) {
  const auto positive=_mm256_cmp_pd(rho,_mm256_setzero_pd(),_CMP_GT_OQ);
  const auto finite=_mm256_cmp_pd(rho,_mm256_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ);
  return _mm256_movemask_pd(_mm256_and_pd(positive,finite))==15;
}

__attribute__((target("avx")))
inline void load_four(const double* values, std::size_t pitch, __m256d (&f)[19]) {
  LBM_UNROLL_STENCIL
  for (int q=0;q<19;++q) f[q]=_mm256_loadu_pd(values+q*pitch);
}

__attribute__((target("avx")))
inline void store_four(double* values, std::size_t pitch, const __m256d (&f)[19]) {
  LBM_UNROLL_STENCIL
  for (int q=0;q<19;++q) _mm256_storeu_pd(values+q*pitch,f[q]);
}

__attribute__((target("avx")))
inline void equilibria_four(const MomentsFour& m, __m256d (&eq)[19]) {
  const auto [rho,ux,uy,uz]=m;
  const __m256d speed_term=1.5*(ux*ux+uy*uy+uz*uz);
  const __m256d axial=(1.0/18.0)*rho, diagonal=(1.0/36.0)*rho;
  const __m256d projection[]={ux,uy,uz,ux+uy,ux-uy,ux+uz,ux-uz,uy+uz,uy-uz};
  eq[0]=(1.0/3.0)*rho*(1.0-speed_term);
  LBM_UNROLL_STENCIL
  for (int pair=0;pair<9;++pair) {
    const __m256d cu=projection[pair], linear=3.0*cu, quadratic=4.5*cu*cu;
    const __m256d w=pair<3 ? axial : diagonal;
    eq[2*pair+1]=w*(1.0+linear+quadratic-speed_term);
    eq[2*pair+2]=w*(1.0-linear+quadratic-speed_term);
  }
}

// Each vector holds one D3Q19 direction from four adjacent cells.
__attribute__((target("avx")))
inline bool relax_four(const __m256d (&f)[19], double* out, std::size_t pitch,
                       double bgk_omega, double tau, double smagorinsky,
                       const int* cx, const int* cy, const int* cz) {
  constexpr int Q=19;
  const auto m=moments_four(f);
  const auto rho=m.rho;
  if (!valid_density(rho)) return false;
  __m256d eq[Q];
  equilibria_four(m,eq);
  __m256d omega=_mm256_set1_pd(bgk_omega);
  if (smagorinsky>0) {
    __m256d pxx{},pyy{},pzz{},pxy{},pxz{},pyz{};
    LBM_UNROLL_STENCIL
    for (int q=0;q<Q;++q) {
      const __m256d neq=f[q]-eq[q];
      pxx+=double(cx[q]*cx[q])*neq; pyy+=double(cy[q]*cy[q])*neq;
      pzz+=double(cz[q]*cz[q])*neq; pxy+=double(cx[q]*cy[q])*neq;
      pxz+=double(cx[q]*cz[q])*neq; pyz+=double(cy[q]*cz[q])*neq;
    }
    const __m256d norm=_mm256_sqrt_pd(pxx*pxx+pyy*pyy+pzz*pzz+2.0*(pxy*pxy+pxz*pxz+pyz*pyz));
    const double scale=36.0/std::sqrt(2.0)*(smagorinsky*smagorinsky);
    omega=1.0/(0.5*(tau+_mm256_sqrt_pd(tau*tau+scale*norm/rho)));
  }
  LBM_UNROLL_STENCIL
  for (int q=0;q<Q;++q)
    _mm256_storeu_pd(out+q*pitch,f[q]-omega*(f[q]-eq[q]));
  return true;
}

}  // namespace lbm_simd
#endif
