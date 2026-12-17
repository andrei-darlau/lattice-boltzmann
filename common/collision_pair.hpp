#pragma once
// Included after the solver's numerical primitives and relax_lane adapter.
// The two lanes own adjacent cells in the same direction plane. No read
// crosses the local owned range, including at a rank's upper ghost plane.
LBM_PAIR_INLINE void load_pair(const double* p, double& a, double& b) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 15u)==0) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    asm volatile("ld.global.v2.f64 {%0,%1}, [%2];"
                 : "=d"(a),"=d"(b) : "l"(p) : "memory");
    return;
#elif defined(__HIP_DEVICE_COMPILE__)
    const double2 v=*reinterpret_cast<const double2*>(p);
    a=v.x; b=v.y;
    return;
#endif
  }
  a=p[0]; b=p[1];
}

LBM_PAIR_INLINE void store_pair(double* p, double a, double b) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 15u)==0) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    asm volatile("st.global.v2.f64 [%0], {%1,%2};"
                 :: "l"(p),"d"(a),"d"(b) : "memory");
    return;
#elif defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<double2*>(p)=make_double2(a,b);
    return;
#endif
  }
  p[0]=a; p[1]=b;
}

LBM_PAIR_INLINE bool collide_pair(double* data, Index pitch, const std::uint8_t* mask,
                                 Index i, Index end, const Stencil& s,
                                 double tau, double cs, double omega) {
  const bool first=!mask[i], second=i+1<end && !mask[i+1];
  if (!first && !second) return true;
  double a[Q], b[Q];
  if (!first || !second) {
    const Index j=first ? i : i+1;
    #pragma unroll
    for (int q=0;q<Q;++q) a[q]=data[q*pitch+j];
    if (!relax_lane(a,s,tau,cs,omega)) return false;
    #pragma unroll
    for (int q=0;q<Q;++q) data[q*pitch+j]=a[q];
    return true;
  }
  #pragma unroll
  for (int q=0;q<Q;++q) load_pair(data+q*pitch+i,a[q],b[q]);
  if (!relax_lane(a,s,tau,cs,omega) || !relax_lane(b,s,tau,cs,omega)) return false;
  #pragma unroll
  for (int q=0;q<Q;++q) store_pair(data+q*pitch+i,a[q],b[q]);
  return true;
}
#undef LBM_PAIR_INLINE
