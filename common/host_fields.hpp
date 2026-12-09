#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define LBM_HOST_AVX 1
#endif

namespace lbm_host {

#ifdef LBM_HOST_AVX
__attribute__((target("avx"))) inline int radial_mask(int x, double xc, double dy, double radius) {
  const auto dx=_mm256_sub_pd(_mm256_setr_pd(x,x+1,x+2,x+3),_mm256_set1_pd(xc));
  const auto r2=_mm256_add_pd(_mm256_mul_pd(dx,dx),_mm256_set1_pd(dy*dy));
  return _mm256_movemask_pd(_mm256_cmp_pd(r2,_mm256_set1_pd(radius*radius),_CMP_LE_OQ));
}
#endif

template<class ExtraSolid>
int voxelize_row(std::uint8_t* row, int nx, double xc, double dy, double radius,
                 const ExtraSolid& extra_solid) {
  int x=0, count=0;
#ifdef LBM_HOST_AVX
  if (__builtin_cpu_supports("avx") && radius>0) {
    for (;x+4<=nx;x+=4) {
      const int inside=radial_mask(x,xc,dy,radius);
      row[x]=(inside&1) || extra_solid(x);
      row[x+1]=(inside&2) || extra_solid(x+1);
      row[x+2]=(inside&4) || extra_solid(x+2);
      row[x+3]=(inside&8) || extra_solid(x+3);
      count+=row[x]+row[x+1]+row[x+2]+row[x+3];
    }
  }
#endif
  for (;x<nx;++x) {
    const double dx=x-xc;
    row[x]=(radius>0 && dx*dx+dy*dy<=radius*radius) || extra_solid(x);
    count+=row[x];
  }
  return count;
}

// Use float arithmetic to match the Float32 VTI output of the scalar solver.
#ifdef LBM_HOST_AVX
__attribute__((target("avx"))) inline void speed_avx(
    const float* x, const float* y, const float* z, float* out, std::size_t n) {
  for (std::size_t i=0;i<n;i+=8) {
    const auto vx=_mm256_loadu_ps(x+i), vy=_mm256_loadu_ps(y+i), vz=_mm256_loadu_ps(z+i);
    const auto xy=_mm256_add_ps(_mm256_mul_ps(vx,vx),_mm256_mul_ps(vy,vy));
    _mm256_storeu_ps(out+i,_mm256_sqrt_ps(_mm256_add_ps(xy,_mm256_mul_ps(vz,vz))));
  }
}
#endif

inline void speed(const float* x, const float* y, const float* z, float* out, std::size_t n) {
  std::size_t i=0;
#ifdef LBM_HOST_AVX
  if (__builtin_cpu_supports("avx")) {
    i=n/8*8;
    speed_avx(x,y,z,out,i);
  }
#endif
  for (;i<n;++i) out[i]=std::sqrt(x[i]*x[i]+y[i]*y[i]+z[i]*z[i]);
}

// Bound the temporary storage, and write whole blocks without assuming host byte order.
template<bool Parallel=false>
void write_speed(std::ostream& out, const float* x, const float* y, const float* z, std::size_t n) {
  constexpr std::size_t block_size=8192, chunk_size=512;
  float values[block_size];
  char bytes[4*block_size];
  for (std::size_t i=0;i<n;i+=block_size) {
    const auto count=std::min(n-i,block_size);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(Parallel)
#endif
    for (std::ptrdiff_t offset=0;offset<static_cast<std::ptrdiff_t>(count);offset+=chunk_size) {
      const auto width=std::min(chunk_size,count-offset);
      speed(x+i+offset,y+i+offset,z+i+offset,values+offset,width);
      for (std::size_t j=offset;j<offset+width;++j) {
        std::uint32_t bits;
        static_assert(sizeof(bits)==sizeof(float));
        std::memcpy(&bits,values+j,sizeof(bits));
        bytes[4*j]=static_cast<char>(bits);
        bytes[4*j+1]=static_cast<char>(bits>>8);
        bytes[4*j+2]=static_cast<char>(bits>>16);
        bytes[4*j+3]=static_cast<char>(bits>>24);
      }
    }
    out.write(bytes,static_cast<std::streamsize>(4*count));
  }
}

}  // namespace lbm_host
