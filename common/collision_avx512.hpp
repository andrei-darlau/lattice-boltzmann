// Adapted from common/collision_avx.hpp for eight FP64 lanes.
#pragma once
#include "collision_avx.hpp"
#ifdef LBM_AVX_COLLISION
namespace lbm_simd {
struct MomentsEight {
  __m512d rho, ux, uy, uz;
};

__attribute__((target("avx512f")))
inline MomentsEight moments_eight(const __m512d (&f)[19]) {
  const __m512d rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                   +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  return {rho,
    (f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14])/rho,
    (f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18])/rho,
    (f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18])/rho};
}

__attribute__((target("avx512f")))
inline bool valid_density_eight(__m512d rho) {
  const auto positive=_mm512_cmp_pd_mask(rho,_mm512_setzero_pd(),_CMP_GT_OQ);
  const auto finite=_mm512_cmp_pd_mask(rho,_mm512_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ);
  return (positive & finite)==0xff;
}

__attribute__((target("avx512f")))
inline void equilibria_eight(const MomentsEight& m, __m512d (&eq)[19]) {
  const auto [rho,ux,uy,uz]=m;
  const __m512d speed_term=1.5*(ux*ux+uy*uy+uz*uz);
  const __m512d axial=(1.0/18.0)*rho, diagonal=(1.0/36.0)*rho;
  const __m512d projection[]={ux,uy,uz,ux+uy,ux-uy,ux+uz,ux-uz,uy+uz,uy-uz};
  eq[0]=(1.0/3.0)*rho*(1.0-speed_term);
  LBM_UNROLL_STENCIL
  for (int pair=0;pair<9;++pair) {
    const __m512d cu=projection[pair], linear=3.0*cu, quadratic=4.5*cu*cu;
    const __m512d w=pair<3 ? axial : diagonal;
    eq[2*pair+1]=w*(1.0+linear+quadratic-speed_term);
    eq[2*pair+2]=w*(1.0-linear+quadratic-speed_term);
  }
}

// Each vector holds one D3Q19 direction from eight adjacent cells.
__attribute__((target("avx512f")))
inline bool relax_eight(const __m512d (&f)[19], double* out, std::size_t pitch,
                       double bgk_omega, double tau, double smagorinsky,
                       const int* cx, const int* cy, const int* cz) {
  constexpr int Q=19;
  const auto m=moments_eight(f);
  const auto rho=m.rho;
  if (!valid_density_eight(rho)) return false;
  __m512d eq[Q];
  equilibria_eight(m,eq);
  __m512d omega=_mm512_set1_pd(bgk_omega);
  if (smagorinsky>0) {
    __m512d pxx{},pyy{},pzz{},pxy{},pxz{},pyz{};
    LBM_UNROLL_STENCIL
    for (int q=0;q<Q;++q) {
      const __m512d neq=f[q]-eq[q];
      pxx+=double(cx[q]*cx[q])*neq; pyy+=double(cy[q]*cy[q])*neq;
      pzz+=double(cz[q]*cz[q])*neq; pxy+=double(cx[q]*cy[q])*neq;
      pxz+=double(cx[q]*cz[q])*neq; pyz+=double(cy[q]*cz[q])*neq;
    }
    const __m512d norm=_mm512_sqrt_pd(pxx*pxx+pyy*pyy+pzz*pzz+2.0*(pxy*pxy+pxz*pxz+pyz*pyz));
    const double scale=36.0/std::sqrt(2.0)*(smagorinsky*smagorinsky);
    omega=1.0/(0.5*(tau+_mm512_sqrt_pd(tau*tau+scale*norm/rho)));
  }
  LBM_UNROLL_STENCIL
  for (int q=0;q<Q;++q)
    _mm512_storeu_pd(out+q*pitch,f[q]-omega*(f[q]-eq[q]));
  return true;
}

}  // namespace lbm_simd
#endif
