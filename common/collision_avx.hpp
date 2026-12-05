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

// Each vector holds one D3Q19 direction from four adjacent cells.
// Return false before writing any populations if a density is invalid.
__attribute__((target("avx")))
inline bool relax_four(const __m256d (&f)[19], double* out, std::size_t pitch,
                       double bgk_omega, double tau, double smagorinsky,
                       const int* cx, const int* cy, const int* cz) {
  constexpr int Q=19;
  const __m256d rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                   +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  const __m256d positive=_mm256_cmp_pd(rho,_mm256_setzero_pd(),_CMP_GT_OQ);
  const __m256d finite=_mm256_cmp_pd(rho,_mm256_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ);
  if (_mm256_movemask_pd(_mm256_and_pd(positive,finite)) != 15)
    return false;
  const __m256d ux=(f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14])/rho;
  const __m256d uy=(f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18])/rho;
  const __m256d uz=(f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18])/rho;
  const __m256d speed_term=1.5*(ux*ux+uy*uy+uz*uz);
  const __m256d axial=(1.0/18.0)*rho, diagonal=(1.0/36.0)*rho;
  const __m256d projection[]={ux,uy,uz,ux+uy,ux-uy,ux+uz,ux-uz,uy+uz,uy-uz};
  __m256d eq[Q];
  eq[0]=(1.0/3.0)*rho*(1.0-speed_term);
  for (int pair=0;pair<Q/2;++pair) {
    const __m256d cu=projection[pair], linear=3.0*cu, quadratic=4.5*cu*cu;
    const __m256d w=pair<3 ? axial : diagonal;
    eq[2*pair+1]=w*(1.0+linear+quadratic-speed_term);
    eq[2*pair+2]=w*(1.0-linear+quadratic-speed_term);
  }
  __m256d omega=_mm256_set1_pd(bgk_omega);
  if (smagorinsky>0) {
    __m256d pxx{},pyy{},pzz{},pxy{},pxz{},pyz{};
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
  for (int q=0;q<Q;++q)
    _mm256_storeu_pd(out+q*pitch,f[q]-omega*(f[q]-eq[q]));
  return true;
}

}  // namespace lbm_simd
#endif
