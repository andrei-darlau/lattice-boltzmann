#pragma once

#define CUDA_FORCEINLINE_FUNCTION __host__ __device__ __forceinline__

namespace lbm_cuda {

template<bool Relax>
CUDA_FORCEINLINE_FUNCTION void update_pair(double* f, double projection, double weight,
                                            double speed_term, double omega) {
  const double linear=3.0*projection;
  const double quadratic=4.5*projection*projection;
  const double plus=weight*(1.0+linear+quadratic-speed_term);
  const double minus=weight*(1.0-linear+quadratic-speed_term);
  if constexpr (Relax) {
    f[0]-=omega*(f[0]-plus);
    f[1]-=omega*(f[1]-minus);
  } else {
    f[0]=plus;
    f[1]=minus;
  }
}

// Spell out the nine opposite pairs so each worker can use fixed
// population offsets even when the build disables compiler optimization.
template<bool Relax>
CUDA_FORCEINLINE_FUNCTION void update_populations(double* f, double rho, double ux,
                                                   double uy, double uz, double omega=0.0) {
  const double speed_term=1.5*(ux*ux+uy*uy+uz*uz);
  const double axial=(1.0/18.0)*rho;
  const double diagonal=(1.0/36.0)*rho;
  const double rest=(1.0/3.0)*rho*(1.0-speed_term);
  if constexpr (Relax) f[0]-=omega*(f[0]-rest);
  else f[0]=rest;
  update_pair<Relax>(f+1,  ux,    axial,    speed_term,omega);
  update_pair<Relax>(f+3,  uy,    axial,    speed_term,omega);
  update_pair<Relax>(f+5,  uz,    axial,    speed_term,omega);
  update_pair<Relax>(f+7,  ux+uy, diagonal, speed_term,omega);
  update_pair<Relax>(f+9,  ux-uy, diagonal, speed_term,omega);
  update_pair<Relax>(f+11, ux+uz, diagonal, speed_term,omega);
  update_pair<Relax>(f+13, ux-uz, diagonal, speed_term,omega);
  update_pair<Relax>(f+15, uy+uz, diagonal, speed_term,omega);
  update_pair<Relax>(f+17, uy-uz, diagonal, speed_term,omega);
}

CUDA_FORCEINLINE_FUNCTION void equilibria(double* eq, double rho, double ux,
                                           double uy, double uz) {
  update_populations<false>(eq,rho,ux,uy,uz);
}

CUDA_FORCEINLINE_FUNCTION void bgk_relax(double* f, double rho, double ux,
                                          double uy, double uz, double omega) {
  update_populations<true>(f,rho,ux,uy,uz,omega);
}

}  // namespace lbm_cuda
