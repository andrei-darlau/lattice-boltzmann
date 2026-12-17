// Modified for the -SIMD variant of andrei-darlau/lattice-boltzmann.
// D3Q19 lattice Boltzmann, shared CPU solver (Kokkos Serial or OpenMP). Flow past a generic stationary ogive-nose / cylindrical /
// boattail body. All quantities are in non-dimensional lattice units.
//
// ALGORITHM (differs from the serial code in *scheduling*, not in the model)
//  * Fused stream-collide: each destination cell pulls its populations from
//    the upwind neighbours, applies bounce-back, then collides, and writes the
//    result once. The stored populations are therefore post-collision; density
//    and velocity (which BGK conserves) are identical to the serial code.
//  * Rolling plane sweep in z with *plane-wise storage*: the population array
//    is nz separate plane Views. New planes are produced into scratch planes
//    and installed by swapping View handles, so there is no write-back copy
//    and the memory footprint stays at one population array plus 4 planes.
//  * Inlet/outlet planes are rebuilt from the post-stream (pre-collision)
//    populations of planes 1 and nz-2, exactly as in the serial code, then
//    collided and installed.
//  * Memory traffic per step is about 3x lower than "collide sweep + stream
//    sweep + write-back sweep", which matters because LBM is bandwidth-bound
//    once more than a few threads are used.
//  * Streaming wraps X/Y neighbours with compare-and-adjust instead of integer
//    modulo (38 integer divisions per cell in the naive form).
//
// Kokkos dispatches host work and manages the plane storage. The AVX kernels
// process up to eight adjacent cells in direction-major order. Solid stencils and
// partial vectors use the scalar path.
//
//// PROFILING LAYOUT
//   stream_collide_plane -> stream_pull_cell / bounce_back_cell (+ force
//                           reduce), then compute_moments / smagorinsky_tau /
//                           lbm_kokkos::bgk_relax (collision)
//   stream_plane_pre, collide_from_pre, inlet_bc_collide, outlet_bc_collide
//                        -> the two boundary-adjacent planes (1 and nz-2)
//   initialize_plane, scan_plane_stats, gather_plane_fields,
//   compute_vorticity, write_vti
// Small leaf kernels are LBM_NOINLINE on host-only builds so perf/gprof show
// them as separate rows; define LBM_ALLOW_INLINE to get optimised timings.
// The run prints time-stepping wall time and MLUPS (million lattice-node
// updates per second) separately from diagnostics/output time.
//
// Run-time threads: --kokkos-num-threads=N (or OMP_NUM_THREADS). Kokkos
// consumes any --kokkos-* option before this program parses its own.

#include "../common/obj_geometry.hpp"
#include "../common/host_fields.hpp"
#include "../common/collision_bgk.hpp"

#include <optional>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && \
    !defined(KOKKOS_ENABLE_SYCL) && !defined(KOKKOS_ENABLE_OPENMPTARGET) && \
    !defined(KOKKOS_ENABLE_OPENACC)
#include "../common/collision_avx512.hpp"
#endif

#if !defined(LBM_ALLOW_INLINE) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) &&            \
    !defined(KOKKOS_ENABLE_SYCL) && !defined(KOKKOS_ENABLE_OPENMPTARGET)
#define LBM_NOINLINE __attribute__((noinline))
#else
#define LBM_NOINLINE
#endif

namespace lbm {

constexpr int Q = 19;
using Idx = std::int64_t;
#if defined(LBM_SERIAL_EXECUTION)
using ExecSpace = Kokkos::Serial;
#else
using ExecSpace = Kokkos::OpenMP;
#endif
using MemSpace = ExecSpace::memory_space;
using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<Idx>>;
#ifdef LBM_AVX_COLLISION
using PopView = Kokkos::View<double**, Kokkos::LayoutLeft, MemSpace>; // (cell, q)
const bool use_wide=__builtin_cpu_supports("avx512f");
const bool use_avx=__builtin_cpu_supports("avx");
#else
using PopView = Kokkos::View<double**, MemSpace>;      // (cell, q)
#endif
using MaskView = Kokkos::View<std::uint8_t*, MemSpace>; // 1 = solid
using FloatView = Kokkos::View<float*, MemSpace>;

struct Config {
  int nx = 288, ny = 288, nz = 672;
  int steps = 500, every = 250;
  int force_every = 10;
  int progress_every = 0;
  double u_in = 0.045;
  double reynolds = 35.0; // nominal Re using full maximum body diameter
  double smagorinsky = 0.0; // experimental eddy-viscosity option, off by default
  bool canopy = false;
  double canopy_gap = 4.0, canopy_radius = 1.6;
  std::string obj;
  std::string out = "output_3d";
  bool help = false;
};

void usage(const char* name) {
  std::cout << "Usage: " << name << " [--nx N] [--ny N] [--nz N]"
               " [--steps N] [--every N] [--u U] [--re RE]"
               " [--smagorinsky CS] [--canopy 0|1] [--canopy-gap G]"
               " [--canopy-radius R] [--force-every N] [--progress-every N] [--obj FILE] [--out DIRECTORY]"
               " [--kokkos-num-threads=N]\n"
               "Canopy defaults to 0; gap and radius are in body radii (defaults 4.0 and 1.6); "
               "force output defaults to every 10 steps.\n"
               "Kokkos D3Q19 LBM around a GENERIC ogive/cylinder/boattail solid, +Z flow.\n";
}

Config parse_args(int argc, char** argv) {
  Config c;
  for (int k=1; k<argc; ++k) {
    std::string a=argv[k];
    if (a=="--help" || a=="-h") { c.help=true; return c; }
    if (k+1==argc) throw std::invalid_argument("Missing argument after " + a);
    const std::string v=argv[++k];
    if (a=="--nx") c.nx=std::stoi(v);
    else if (a=="--ny") c.ny=std::stoi(v);
    else if (a=="--nz") c.nz=std::stoi(v);
    else if (a=="--steps") c.steps=std::stoi(v);
    else if (a=="--every") c.every=std::stoi(v);
    else if (a=="--force-every") c.force_every=std::stoi(v);
    else if (a=="--progress-every" || a=="--progress_every") c.progress_every=std::stoi(v);
    else if (a=="--canopy") {
      if (v!="0" && v!="1") throw std::invalid_argument("Require --canopy 0 or 1");
      c.canopy=(v=="1");
    }
    else if (a=="--canopy-gap") c.canopy_gap=std::stod(v);
    else if (a=="--canopy-radius") c.canopy_radius=std::stod(v);
    else if (a=="--u") c.u_in=std::stod(v);
    else if (a=="--re") c.reynolds=std::stod(v);
    else if (a=="--smagorinsky") c.smagorinsky=std::stod(v);
    else if (a=="--obj") {
      if (v.empty()) throw std::invalid_argument("OBJ path must not be empty");
      c.obj=v;
    }
    else if (a=="--out") c.out=v;
    else throw std::invalid_argument("Unknown option: " + a);
  }
  if (c.nx<28 || c.ny<28 || c.nz<64 || c.steps<1 || c.every<1)
    throw std::invalid_argument("Grid must be at least 28x28x64; steps/every >= 1");
  if (c.progress_every<0) throw std::invalid_argument("Require progress-every >= 0");
  if (c.force_every<1 || !std::isfinite(c.canopy_gap) || c.canopy_gap<0 ||
      !std::isfinite(c.canopy_radius) || c.canopy_radius<=0)
    throw std::invalid_argument("Require force-every >= 1, finite canopy-gap >= 0 and canopy-radius > 0");
  if (!(c.u_in>0 && c.u_in<0.12) || !(c.reynolds>0) ||
      !(c.smagorinsky>=0.0 && c.smagorinsky<=0.2))
    throw std::invalid_argument("Require 0<u<0.12, Re>0, 0<=Cs<=0.2");
  if (c.out.empty()) throw std::invalid_argument("Output directory must not be empty");
  if (!c.obj.empty() && c.canopy) throw std::invalid_argument("--obj cannot be combined with --canopy 1");
  return c;
}

// ---------------------------------------------------------------------------
// Reduction value types
// ---------------------------------------------------------------------------

// Momentum-exchange force on the solid. Summed with Kokkos::Sum.
struct Force3 {
  double x, y, z;
  KOKKOS_INLINE_FUNCTION Force3() : x(0), y(0), z(0) {}
  KOKKOS_INLINE_FUNCTION Force3& operator+=(const Force3& o) {
    x+=o.x; y+=o.y; z+=o.z; return *this;
  }
};

// Flow health statistics. operator+= is the *join* used by Kokkos::Sum, so it
// merges two partial results (min / max / count) rather than adding them.
struct Stats {
  double minrho, maxrho, maxu;
  int bad;  // cells with non-finite or non-positive density
  KOKKOS_INLINE_FUNCTION Stats() : minrho(1.0e300), maxrho(0), maxu(0), bad(0) {}
  KOKKOS_INLINE_FUNCTION Stats& operator+=(const Stats& o) {
    minrho = Kokkos::min(minrho, o.minrho);
    maxrho = Kokkos::max(maxrho, o.maxrho);
    maxu = Kokkos::max(maxu, o.maxu);
    bad += o.bad;
    return *this;
  }
};

}  // namespace lbm

namespace Kokkos {
template <> struct reduction_identity<lbm::Force3> {
  KOKKOS_FORCEINLINE_FUNCTION static lbm::Force3 sum() { return lbm::Force3(); }
};
template <> struct reduction_identity<lbm::Stats> {
  KOKKOS_FORCEINLINE_FUNCTION static lbm::Stats sum() { return lbm::Stats(); }
};
}  // namespace Kokkos

namespace lbm {

// ---------------------------------------------------------------------------
// Lattice constants and solver state (captured by value in kernels)
// ---------------------------------------------------------------------------

struct Lattice {
  int cx[Q], cy[Q], cz[Q], opp[Q];
};

Lattice make_lattice() {
  static constexpr int cx[Q] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
  static constexpr int cy[Q] = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
  static constexpr int cz[Q] = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
  static constexpr int opp[Q] = {0, 2,1, 4,3, 6,5, 8,7, 10,9, 12,11, 14,13, 16,15, 18,17};
  Lattice L{};
  for (int q=0;q<Q;++q) {
    L.cx[q]=cx[q]; L.cy[q]=cy[q]; L.cz[q]=cz[q]; L.opp[q]=opp[q];
  }
  return L;
}

struct Params {
  int nx, ny, nz;
  Idx plane;           // nx*ny
  double u_in, tau, smagorinsky;
};

struct State {
  Params p;
  Lattice L;
  MaskView blocked; // one byte per destination with any solid pull source
  MaskView solid;  // flat mask, index (z*ny + y)*nx + x
};

struct Macros { double rho, ux, uy, uz; };

using ForceView = Kokkos::View<Force3*, MemSpace>;

KOKKOS_INLINE_FUNCTION Idx cell_index(int x,int y,int z,int nx,int ny) {
  return (static_cast<Idx>(z)*ny + y)*nx + x;
}

// ---------------------------------------------------------------------------
// LBM device primitives
// ---------------------------------------------------------------------------

// Equilibrium distribution (second-order Maxwellian expansion).
KOKKOS_INLINE_FUNCTION void load_cell(const PopView& f, Idx i, double* fl) {
  for (int q=0;q<Q;++q) fl[q]=f(i,q);
}
KOKKOS_INLINE_FUNCTION void store_cell(const PopView& f, Idx i, const double* fl) {
  for (int q=0;q<Q;++q) f(i,q)=fl[q];
}

// Zeroth and first moments of the populations: density and velocity.
// (No exception here: bad density is detected on the host by scan_flow_stats.)
KOKKOS_FUNCTION LBM_NOINLINE Macros compute_moments(const Lattice&, const double* f) {
  const double rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                  +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  const double mx=f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14];
  const double my=f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18];
  const double mz=f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18];
  return {rho,mx/rho,my/rho,mz/rho};
}

// Smagorinsky LES closure: local relaxation time from the non-equilibrium
// momentum-flux norm. Experimental; not a verified turbulence model.
KOKKOS_FUNCTION LBM_NOINLINE double smagorinsky_tau(const Lattice& L, const double* fi,
                                                    const Macros& m, double tau0, double cs) {
  double eq[Q];
  lbm_kokkos::equilibria(eq,m.rho,m.ux,m.uy,m.uz);
  double pxx=0,pyy=0,pzz=0,pxy=0,pxz=0,pyz=0;
  for (int q=0;q<Q;++q) {
    const double neq=fi[q]-eq[q];
    pxx+=L.cx[q]*L.cx[q]*neq; pyy+=L.cy[q]*L.cy[q]*neq;
    pzz+=L.cz[q]*L.cz[q]*neq; pxy+=L.cx[q]*L.cy[q]*neq;
    pxz+=L.cx[q]*L.cz[q]*neq; pyz+=L.cy[q]*L.cz[q]*neq;
  }
  const double norm=Kokkos::sqrt(pxx*pxx+pyy*pyy+pzz*pzz+
                                 2*(pxy*pxy+pxz*pxz+pyz*pyz));
  const double cs2=cs*cs;
  return 0.5*(tau0+Kokkos::sqrt(tau0*tau0+36.0/Kokkos::sqrt(2.0)*cs2*norm/m.rho));
}

// Moments -> (optional LES tau) -> BGK relaxation for one cell.
KOKKOS_INLINE_FUNCTION void collide_cell(const Params& P, const Lattice& L, double* fl) {
  const Macros m=compute_moments(L,fl);
  double local_tau=P.tau;
  if (P.smagorinsky>0) local_tau=smagorinsky_tau(L,fl,m,P.tau,P.smagorinsky);
  lbm_kokkos::bgk_relax(fl,m.rho,m.ux,m.uy,m.uz,1.0/local_tau);
}

// Periodic wrap for a neighbour coordinate that is at most one cell outside
// [0,n). Replaces integer modulo, which costs tens of cycles per use.
KOKKOS_INLINE_FUNCTION int wrap_index(int v, int n) {
  return v<0 ? v+n : (v>=n ? v-n : v);
}

// Gather populations from upwind neighbours (periodic in X/Y). The source
// plane is fm (z-1), fc (z) or fp (z+1) depending on the direction's z
// component. Directions whose source cell is solid are skipped and returned
// as a bitmask for bounce-back.
KOKKOS_FUNCTION LBM_NOINLINE unsigned stream_pull_cell(const State& S,
                                                       const PopView& fm, const PopView& fc,
                                                       const PopView& fp,
                                                       int x,int y,int z,double* dst) {
  const int nx=S.p.nx, ny=S.p.ny;
  unsigned solid_hit=0;
  for (int q=0;q<Q;++q) {
    const int dz=S.L.cz[q];
    const int sx=wrap_index(x-S.L.cx[q],nx);
    const int sy=wrap_index(y-S.L.cy[q],ny);
    const Idx sp=static_cast<Idx>(sy)*nx+sx;  // in-plane index of the source
    if (S.solid(static_cast<Idx>(z-dz)*S.p.plane+sp)) solid_hit|=(1u<<q);
    else {
      const PopView& src = dz>0 ? fm : (dz<0 ? fp : fc);
      dst[q]=src(sp,q);
    }
  }
  return solid_hit;
}

// Half-way bounce-back for directions that came from solid, plus
// momentum-exchange force accumulation on the body. fc holds the (old,
// post-collision) populations of the destination plane.
KOKKOS_FUNCTION LBM_NOINLINE void bounce_back_cell(const State& S, const PopView& fc,
                                                   Idx p, unsigned solid_hit,
                                                   double* dst, Force3& acc) {
  for (int q=0;q<Q;++q) {
    if (!(solid_hit&(1u<<q))) continue;
    const int oq=S.L.opp[q];
    const double reflected=fc(p,oq);
    dst[q]=reflected;
    // The incident population travels toward the solid in direction oq.
    acc.x+=2*reflected*S.L.cx[oq];
    acc.y+=2*reflected*S.L.cy[oq];
    acc.z+=2*reflected*S.L.cz[oq];
  }
}

// Stream (pull + bounce-back) one fluid cell of plane z into dst[Q].
// Returns false for solid cells (dst untouched).
KOKKOS_INLINE_FUNCTION bool stream_cell(const State& S, const PopView& fm,
                                        const PopView& fc, const PopView& fp,
                                        Idx p, int z, double* dst, Force3& acc) {
  if (S.solid(static_cast<Idx>(z)*S.p.plane+p)) return false;
  const int pi=static_cast<int>(p);   // planes are far below 2^31 cells
  const int x=pi%S.p.nx, y=pi/S.p.nx;
  const unsigned hit=stream_pull_cell(S,fm,fc,fp,x,y,z,dst);
  if (hit) bounce_back_cell(S,fc,p,hit,dst,acc);
  return true;
}

// ---------------------------------------------------------------------------
// Geometry (device-callable)
// ---------------------------------------------------------------------------

// The ogive profile is defined in lattice units, not physical dimensions.
// s = distance from the front tip; 0 <= s <= nose_length.
// The formula gives R(0)=0 and R(L)=radius, with zero slope at R(L).
KOKKOS_INLINE_FUNCTION double tangent_ogive(double s, double nose_length, double radius) {
  if (s <= 0.0) return 0.0;
  if (s >= nose_length) return radius;
  const double rho = (nose_length*nose_length + radius*radius)/(2.0*radius);
  return Kokkos::sqrt(Kokkos::max(0.0, rho*rho - (nose_length-s)*(nose_length-s)))
         + radius - rho;
}

// Generic surface of revolution used directly by the LBM solid-mask builder
struct RevolvedProfile {
  double tip, nose_end, barrel_end, tail_end, max_radius, end_radius;

  KOKKOS_INLINE_FUNCTION double radius_at(double z) const {
    if (z < tip || z > tail_end) return 0.0;
    if (z < nose_end) return tangent_ogive(z-tip, nose_end-tip, max_radius);
    if (z < barrel_end) return max_radius;
    const double t=(z-barrel_end)/(tail_end-barrel_end);
    return max_radius + t*(end_radius-max_radius);
  }
};

// Four identical rectangular plates. Folding the cross-section into one
// quadrant makes the pairs along X and Y exact quarter-turn copies.
struct RearPlates {
  double root_r, root_z, span, half_width, half_thickness;
  double axial, radial;  // components of the unit vector along the span

  KOKKOS_INLINE_FUNCTION bool within_span(double distance, double dz) const {
    const double dr=distance-root_r;
    const double along=dr*radial+dz*axial;
    const double normal=dz*radial-dr*axial;
    return along>=0 && along<=span && Kokkos::abs(normal)<=half_thickness;
  }
  KOKKOS_INLINE_FUNCTION bool inside(double dx, double dy, double z) const {
    const double x=Kokkos::abs(dx), y=Kokkos::abs(dy);
    const double dz=z-root_z;
    return (y<=half_width && within_span(x,dz)) || (x<=half_width && within_span(y,dz));
  }
};

struct Canopy {
  double xc, yc, zc, R, thick;
  KOKKOS_INLINE_FUNCTION bool inside(double x,double y,double z) const {
    const double dx=x-xc, dy=y-yc, dz=z-zc;
    const double dist=Kokkos::sqrt(dx*dx+dy*dy+dz*dz);
    return dz>=0 && dist>=R-thick && dist<=R;
  }
};

// ---------------------------------------------------------------------------
// Kernels (each is one labelled parallel region)
// ---------------------------------------------------------------------------

// Rasterise body + plates + optional canopy into the solid mask.
// Returns the number of solid cells.
Idx voxelize_geometry(const State& s, const RevolvedProfile& profile,
                      const RearPlates& plates, const Canopy& canopy,
                      bool use_canopy, double xc, double yc) {
  const State S=s;
  const RevolvedProfile prof=profile;
  const RearPlates pl=plates;
  const Canopy can=canopy;
  Idx count=0;
  Kokkos::parallel_reduce("voxelize_geometry", Policy(0,static_cast<Idx>(S.p.ny)*S.p.nz),
    [=](Idx i, Idx& acc) {
      const int y=static_cast<int>(i%S.p.ny);
      const int z=static_cast<int>(i/S.p.ny);
      const double r=prof.radius_at(static_cast<double>(z)), dy=y-yc;
      auto* row=S.solid.data()+i*S.p.nx;
      acc+=lbm_host::voxelize_row(row,S.p.nx,xc,dy,r,[&](int x) {
        return pl.inside(x-xc,dy,z) || (use_canopy && can.inside(x,y,z));
      });
    }, count);
  return count;
}

#ifdef LBM_AVX_COLLISION
__attribute__((target("avx")))
void initialize_row_avx(const PopView& plane, Idx row, int nx, const double* initial) {
  LBM_UNROLL_STENCIL
  for (int q=0;q<Q;++q) {
    auto* out=plane.data()+q*plane.stride(1)+row;
    const auto value=_mm256_set1_pd(initial[q]);
    int x=0;
    for (;x+4<=nx;x+=4) _mm256_storeu_pd(out+x,value);
    for (;x<nx;++x) out[x]=initial[q];
  }
}
#endif

// Uniform-flow equilibrium initial condition for one plane. Called once per
// plane so each plane is first-touched by the threads that later process it.
void initialize_plane(const State& s, const PopView& plane) {
  double initial[Q];
  lbm_kokkos::equilibria(initial,1.0,0.0,0.0,s.p.u_in);
#ifdef LBM_AVX_COLLISION
  if (use_avx) {
    Kokkos::parallel_for("initialize_plane_avx", Policy(0,s.p.ny),
      [=](Idx y) { initialize_row_avx(plane,y*s.p.nx,s.p.nx,initial); });
    return;
  }
#endif
  const PopView PL=plane;
  Kokkos::parallel_for("initialize_plane", Policy(0,s.p.plane),
    KOKKOS_LAMBDA(const Idx p) {
      for (int q=0;q<Q;++q) PL(p,q)=initial[q];
    });
}

#ifdef LBM_AVX_COLLISION
// Only interior, fluid-only runs enter the wide kernel. The four-wide
// path still handles periodic wraps, short runs and older CPUs.
template<bool Collide>
__attribute__((target("avx512f")))
bool stream_eight(const State& s, const double* const* src,
                  double* dest,
                  std::size_t pitch, int x, double omega) {
  __m512d f[Q];
  LBM_UNROLL_STENCIL
  for (int q=0;q<Q;++q) {
    const int sx=x-s.L.cx[q];
    f[q]=_mm512_loadu_pd(src[q]+sx);
  }
  if constexpr (Collide)
    return lbm_simd::relax_eight(f,dest+x,pitch,omega,s.p.tau,s.p.smagorinsky,
                                 s.L.cx,s.L.cy,s.L.cz);
  LBM_UNROLL_STENCIL
  for (int q=0;q<Q;++q) _mm512_storeu_pd(dest+x+q*pitch,f[q]);
  return true;
}

// Stream four adjacent cells directly into SIMD registers on fluid-only
// stencils. Gather the lanes individually for directions crossing the X
// boundary. Stencils touching solids use the scalar bounce-back path.
template<bool Collide>
__attribute__((target("avx")))
void stream_row_avx(const State& s, const PopView& fm, const PopView& fc,
                            const PopView& fp, const PopView& out, int z, int y,
                            Force3& acc) {
  const int nx=s.p.nx;
  const Idx row=static_cast<Idx>(y)*nx;
  const auto* solid=s.solid.data();
  const double* populations[Q];
  const std::uint8_t* masks[Q];
  const auto pitch=fc.stride(1);
  LBM_UNROLL_STENCIL
  for (int q=0;q<Q;++q) {
    const int dz=s.L.cz[q];
    const Idx source_row=static_cast<Idx>(wrap_index(y-s.L.cy[q],s.p.ny))*nx;
    const auto& src=dz>0 ? fm : (dz<0 ? fp : fc);
    populations[q]=src.data()+q*pitch+source_row;
    masks[q]=solid+static_cast<Idx>(z-dz)*s.p.plane+source_row;
  }
  double* dest=out.data()+row;
  const double omega=1.0/s.p.tau;
  for (int x=0;x<nx;) {
    if (x>0 && nx-x>=5) {
      const auto* flags=s.blocked.data()+static_cast<Idx>(z)*s.p.plane+row+x;
      if (use_wide && nx-x>=9) {
        std::uint64_t hits;
        std::memcpy(&hits,flags,sizeof(hits));
        if (!hits && stream_eight<Collide>(s,populations,dest,pitch,x,omega)) {
          x+=8;
          continue;
        }
      }
      std::uint32_t hits;
      std::memcpy(&hits,flags,sizeof(hits));
      if (!hits) {
        __m256d f[Q];
        LBM_UNROLL_STENCIL
        for (int q=0;q<Q;++q) f[q]=_mm256_loadu_pd(populations[q]+x-s.L.cx[q]);
        if constexpr (!Collide) {
          lbm_simd::store_four(dest+x,pitch,f);
          x+=4;
          continue;
        } else if (lbm_simd::relax_four(f,dest+x,pitch,omega,s.p.tau,s.p.smagorinsky,
                                        s.L.cx,s.L.cy,s.L.cz)) {
          x+=4;
          continue;
        }
      }
    }
    if (nx-x>=4) {
      __m256d f[Q];
      int q=0;
      for (;q<Q;++q) {
        const int sx=x-s.L.cx[q];
        if (sx>=0 && nx-sx>=4) {
          std::uint32_t blocked;
          std::memcpy(&blocked,masks[q]+sx,sizeof(blocked));
          if (blocked) break;
          f[q]=_mm256_loadu_pd(populations[q]+sx);
        } else {
          const int a=wrap_index(sx,nx), b=wrap_index(sx+1,nx);
          const int c=wrap_index(sx+2,nx), d=wrap_index(sx+3,nx);
          const auto* mask=masks[q];
          if (mask[a] || mask[b] || mask[c] || mask[d]) break;
          const auto* values=populations[q];
          f[q]=_mm256_setr_pd(values[a],values[b],values[c],values[d]);
        }
      }
      if (q==Q) {
        if constexpr (!Collide) {
          lbm_simd::store_four(dest+x,pitch,f);
          x+=4;
          continue;
        } else if (lbm_simd::relax_four(f,dest+x,pitch,omega,s.p.tau,s.p.smagorinsky,
                                      s.L.cx,s.L.cy,s.L.cz)) {
          x+=4;
          continue;
        }
      }
    }
    const Idx p=row+x;
    double fl[Q];
    if (stream_cell(s,fm,fc,fp,p,z,fl,acc)) {
      if constexpr (Collide) collide_cell(s.p,s.L,fl);
      store_cell(out,p,fl);
    }
    ++x;
  }
}
#endif

// Fused stream + collide for every fluid cell of plane z. Reads the old
// planes fm (z-1), fc (z), fp (z+1); writes the new plane z to `out`; reduces
// the momentum-exchange force into plane_forces(z).
void stream_collide_plane(const State& s, const PopView& fm, const PopView& fc,
                          const PopView& fp, const PopView& out, int z,
                          const ForceView& plane_forces) {
  const State S=s;
  const PopView FM=fm, FC=fc, FP=fp, OUT=out;
#ifdef LBM_AVX_COLLISION
  if (use_avx) {
    Kokkos::parallel_reduce("stream_collide_plane_avx", Policy(0,S.p.ny),
      [=](const Idx y, Force3& acc) {
        stream_row_avx<true>(S,FM,FC,FP,OUT,z,static_cast<int>(y),acc);
      }, Kokkos::Sum<Force3,MemSpace>(Kokkos::subview(plane_forces,z)));
    return;
  }
#endif
  Kokkos::parallel_reduce("stream_collide_plane", Policy(0,S.p.plane),
    KOKKOS_LAMBDA(const Idx p, Force3& acc) {
      double fl[Q];
      if (!stream_cell(S,FM,FC,FP,p,z,fl,acc)) return;
      collide_cell(S.p,S.L,fl);
      store_cell(OUT,p,fl);
    }, Kokkos::Sum<Force3,MemSpace>(Kokkos::subview(plane_forces,z)));
}

// Streaming only (no collision) for plane z into `pre`. Used for planes 1 and
// nz-2, whose post-stream populations the inlet/outlet need before collision.
void stream_plane_pre(const State& s, const PopView& fm, const PopView& fc,
                      const PopView& fp, const PopView& pre, int z,
                      const ForceView& plane_forces) {
  const State S=s;
  const PopView FM=fm, FC=fc, FP=fp, PRE=pre;
#ifdef LBM_AVX_COLLISION
  if (use_avx) {
    Kokkos::parallel_reduce("stream_plane_pre_avx", Policy(0,S.p.ny),
      [=](Idx y, Force3& acc) {
        stream_row_avx<false>(S,FM,FC,FP,PRE,z,static_cast<int>(y),acc);
      }, Kokkos::Sum<Force3,MemSpace>(Kokkos::subview(plane_forces,z)));
    return;
  }
#endif
  Kokkos::parallel_reduce("stream_plane_pre", Policy(0,S.p.plane),
    KOKKOS_LAMBDA(const Idx p, Force3& acc) {
      double fl[Q];
      if (!stream_cell(S,FM,FC,FP,p,z,fl,acc)) return;
      store_cell(PRE,p,fl);
    }, Kokkos::Sum<Force3,MemSpace>(Kokkos::subview(plane_forces,z)));
}

enum class PlaneUpdate { collision, inlet, outlet };

template<PlaneUpdate Update>
void update_cell(const State& s, const PopView& pre, const PopView& out, Idx p, Idx base) {
  const bool solid=s.solid(base+p);
  if (Update==PlaneUpdate::collision && solid) return;
  double f[Q];
  load_cell(pre,p,f);
  if constexpr (Update!=PlaneUpdate::collision) {
    const auto a=compute_moments(s.L,f);
    double imposed[Q], adjacent[Q];
    if constexpr (Update==PlaneUpdate::inlet) lbm_kokkos::equilibria(imposed,a.rho,0,0,s.p.u_in);
    else lbm_kokkos::equilibria(imposed,1,a.ux,a.uy,a.uz);
    lbm_kokkos::equilibria(adjacent,a.rho,a.ux,a.uy,a.uz);
    for (int q=0;q<Q;++q) f[q]=imposed[q]+f[q]-adjacent[q];
  }
  if (!solid) collide_cell(s.p,s.L,f);
  store_cell(out,p,f);
}

#ifdef LBM_AVX_COLLISION
inline bool all_fluid(const std::uint8_t* masks) {
  std::uint32_t blocked;
  std::memcpy(&blocked,masks,sizeof(blocked));
  return blocked==0;
}

template<PlaneUpdate Update>
__attribute__((target("avx")))
void update_four(const State& s, const PopView& pre, const PopView& out, Idx p, Idx base) {
  if (all_fluid(s.solid.data()+base+p)) {
    __m256d f[Q];
    lbm_simd::load_four(pre.data()+p,pre.stride(1),f);
    if constexpr (Update!=PlaneUpdate::collision) {
      const auto a=lbm_simd::moments_four(f);
      __m256d imposed[Q], adjacent[Q];
      if constexpr (Update==PlaneUpdate::inlet)
        lbm_simd::equilibria_four({a.rho,_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_set1_pd(s.p.u_in)},imposed);
      else lbm_simd::equilibria_four({_mm256_set1_pd(1),a.ux,a.uy,a.uz},imposed);
      lbm_simd::equilibria_four(a,adjacent);
      LBM_UNROLL_STENCIL
      for (int q=0;q<Q;++q) f[q]=imposed[q]+f[q]-adjacent[q];
    }
    if (lbm_simd::relax_four(f,out.data()+p,out.stride(1),1.0/s.p.tau,s.p.tau,
                             s.p.smagorinsky,s.L.cx,s.L.cy,s.L.cz)) return;
  }
  update_cell<Update>(s,pre,out,p,base);
  update_cell<Update>(s,pre,out,p+1,base);
  update_cell<Update>(s,pre,out,p+2,base);
  update_cell<Update>(s,pre,out,p+3,base);
}
#endif

// Open faces use the streamed, pre-collision populations of the adjacent plane.
template<PlaneUpdate Update>
void update_plane(const State& s, const PopView& pre, const PopView& out, int z) {
  const Idx base=static_cast<Idx>(z)*s.p.plane;
#ifdef LBM_AVX_COLLISION
  if (use_avx) {
    Kokkos::parallel_for("update_plane_avx", Policy(0,(s.p.plane+3)/4),
      [=](Idx group) {
        const Idx p=4*group;
        if (p+4<=s.p.plane) update_four<Update>(s,pre,out,p,base);
        else for (Idx i=p;i<s.p.plane;++i) update_cell<Update>(s,pre,out,i,base);
      });
    return;
  }
#endif
  Kokkos::parallel_for("update_plane", Policy(0,s.p.plane),
    [=](Idx p) { update_cell<Update>(s,pre,out,p,base); });
}

// Accumulate diagnostics from the same moments used for VTI output.
void update_stats(Stats& acc, double rho, double speed) {
  if (!std::isfinite(rho) || !(rho>0.0)) { ++acc.bad; return; }
  acc.minrho=std::min(acc.minrho,rho);
  acc.maxrho=std::max(acc.maxrho,rho);
  acc.maxu=std::max(acc.maxu,speed);
}

struct Fields { FloatView ux, uy, uz, rho, wmag; };

#ifdef LBM_AVX_COLLISION
__attribute__((target("avx")))
void stats_four(const PopView& plane, Idx p, Stats& acc) {
  __m256d f[Q];
  lbm_simd::load_four(plane.data()+p,plane.stride(1),f);
  const auto [rho,ux,uy,uz]=lbm_simd::moments_four(f);
  double density[4], speed[4];
  _mm256_storeu_pd(density,rho);
  _mm256_storeu_pd(speed,_mm256_sqrt_pd(ux*ux+uy*uy+uz*uz));
  for (int lane=0;lane<4;++lane) update_stats(acc,density[lane],speed[lane]);
}

__attribute__((target("avx")))
void gather_four(const PopView& plane, Idx p, Idx i, const Fields& fields) {
  __m256d f[Q];
  lbm_simd::load_four(plane.data()+p,plane.stride(1),f);
  const auto [rho,ux,uy,uz]=lbm_simd::moments_four(f);
  _mm_storeu_ps(fields.ux.data()+i,_mm256_cvtpd_ps(ux));
  _mm_storeu_ps(fields.uy.data()+i,_mm256_cvtpd_ps(uy));
  _mm_storeu_ps(fields.uz.data()+i,_mm256_cvtpd_ps(uz));
  _mm_storeu_ps(fields.rho.data()+i,_mm256_cvtpd_ps(rho));
  _mm_storeu_ps(fields.wmag.data()+i,_mm_setzero_ps());
}
#endif

Stats scan_plane_stats(const State& s, const PopView& plane, int z) {
  const Idx base=static_cast<Idx>(z)*s.p.plane;
  Stats result;
  Kokkos::parallel_reduce("scan_plane_stats", Policy(0,(s.p.plane+3)/4),
    [=](Idx group, Stats& acc) {
      const Idx p=4*group;
#ifdef LBM_AVX_COLLISION
      if (use_avx && p+4<=s.p.plane && all_fluid(s.solid.data()+base+p)) {
        stats_four(plane,p,acc);
        return;
      }
#endif
      for (Idx j=p;j<std::min(p+4,s.p.plane);++j) {
        if (s.solid(base+j)) continue;
        double fl[Q];
        load_cell(plane,j,fl);
        const auto m=compute_moments(s.L,fl);
        update_stats(acc,m.rho,std::sqrt(m.ux*m.ux+m.uy*m.uy+m.uz*m.uz));
      }
    }, Kokkos::Sum<Stats>(result));
  return result;
}

void gather_plane_fields(const State& s, const PopView& plane, int z, const Fields& fields) {
  const Idx base=static_cast<Idx>(z)*s.p.plane;
  Kokkos::parallel_for("gather_plane_fields", Policy(0,(s.p.plane+3)/4),
    [=](Idx group) {
      const Idx p=4*group;
#ifdef LBM_AVX_COLLISION
      if (use_avx && p+4<=s.p.plane && all_fluid(s.solid.data()+base+p)) {
        gather_four(plane,p,base+p,fields);
        return;
      }
#endif
      for (Idx j=p;j<std::min(p+4,s.p.plane);++j) {
        const Idx i=base+j;
        Macros m{1,0,0,0};
        if (!s.solid(i)) {
          double fl[Q];
          load_cell(plane,j,fl);
          m=compute_moments(s.L,fl);
        }
        fields.ux(i)=static_cast<float>(m.ux);
        fields.uy(i)=static_cast<float>(m.uy);
        fields.uz(i)=static_cast<float>(m.uz);
        fields.rho(i)=static_cast<float>(m.rho);
        fields.wmag(i)=0;
      }
    });
}

// Three-dimensional curl: periodic X/Y, one-sided Z at inlet/outlet.
void curl_cell(const Fields& f, Idx i, Idx xm, Idx xp, Idx ym, Idx yp, Idx zm, Idx zp, double dz) {
  const double wx=(f.uz(yp)-f.uz(ym))/2.0-(f.uy(zp)-f.uy(zm))/dz;
  const double wy=(f.ux(zp)-f.ux(zm))/dz-(f.uz(xp)-f.uz(xm))/2.0;
  const double wz=(f.uy(xp)-f.uy(xm))/2.0-(f.ux(yp)-f.ux(ym))/2.0;
  f.wmag(i)=static_cast<float>(std::sqrt(wx*wx+wy*wy+wz*wz));
}

#ifdef LBM_AVX_COLLISION
__attribute__((target("avx")))
__m256d difference_four(const FloatView& f, Idx a, Idx b) {
  return _mm256_cvtps_pd(_mm_sub_ps(_mm_loadu_ps(f.data()+a),_mm_loadu_ps(f.data()+b)));
}

__attribute__((target("avx")))
void curl_four(const Fields& f, Idx i, Idx ym, Idx yp, Idx zm, Idx zp, double dz) {
  const auto wx=0.5*difference_four(f.uz,yp,ym)-difference_four(f.uy,zp,zm)/dz;
  const auto wy=difference_four(f.ux,zp,zm)/dz-0.5*difference_four(f.uz,i+1,i-1);
  const auto wz=0.5*(difference_four(f.uy,i+1,i-1)-difference_four(f.ux,yp,ym));
  _mm_storeu_ps(f.wmag.data()+i,_mm256_cvtpd_ps(_mm256_sqrt_pd(wx*wx+wy*wy+wz*wz)));
}
#endif

void compute_vorticity(const State& s, const Fields& fields) {
  const int nx=s.p.nx, ny=s.p.ny, nz=s.p.nz;
  Kokkos::parallel_for("compute_vorticity", Policy(0,static_cast<Idx>(ny)*nz),
    [=](Idx group) {
      const int y=static_cast<int>(group%ny), z=static_cast<int>(group/ny);
      const Idx row=group*nx;
      const Idx ym=cell_index(0,wrap_index(y-1,ny),z,nx,ny);
      const Idx yp=cell_index(0,wrap_index(y+1,ny),z,nx,ny);
      const Idx zm=cell_index(0,y,std::max(z-1,0),nx,ny);
      const Idx zp=cell_index(0,y,std::min(z+1,nz-1),nx,ny);
      const double dz=(z==0 || z==nz-1)?1.0:2.0;
      for (int x=0;x<nx;) {
        const Idx i=row+x;
#ifdef LBM_AVX_COLLISION
        if (use_avx && x>0 && x+4<nx && all_fluid(s.solid.data()+i)) {
          curl_four(fields,i,ym+x,yp+x,zm+x,zp+x,dz);
          x+=4;
          continue;
        }
#endif
        if (!s.solid(i))
          curl_cell(fields,i,row+wrap_index(x-1,nx),row+wrap_index(x+1,nx),
                    ym+x,yp+x,zm+x,zp+x,dz);
        ++x;
      }
    });
}

// ---------------------------------------------------------------------------
// Host-side driver
// ---------------------------------------------------------------------------

class Solver {
 public:
  explicit Solver(Config c) : cfg_(std::move(c)),
      n_(static_cast<std::size_t>(cfg_.nx)*cfg_.ny*cfg_.nz),
      plane_forces_("plane_forces", static_cast<std::size_t>(cfg_.nz)) {
    const auto mesh=cfg_.obj.empty() ? std::optional<lbm_host::ObjGeometry>{}
        : lbm_host::ObjGeometry::load(cfg_.obj,cfg_.nx,cfg_.ny,cfg_.nz);
    configure_physics(mesh ? mesh->radius() : std::min(cfg_.nx,cfg_.ny)/8.5);
    print_banner();
    allocate_state();
    if (mesh) {
      const auto count=mesh->voxelize(s_.solid.data(),cfg_.nx,cfg_.ny,cfg_.nz);
      if (!count) throw std::runtime_error("No solid cells in OBJ geometry");
    } else {
      configure_body_profile();
      configure_canopy();
      configure_rear_plates();
      voxelize();
    }
#ifdef LBM_AVX_COLLISION
    // Static geometry. Mark each fluid destination reached by a solid
    // source, including the rest direction. Only interior X runs use this
    // cache. The existing wrapped edge path checks the original masks.
    if (use_avx) {
      s_.blocked=MaskView("blocked",n_);
      const State state=s_;
      Kokkos::parallel_for("cache_solid_neighbors", Policy(1,cfg_.nz-1), [=](Idx z) {
        const int nx=state.p.nx, ny=state.p.ny;
        for (int y=0;y<ny;++y) {
          const Idx dst=(z*ny+y)*nx;
          for (int q=0;q<Q;++q) {
            const int sy=wrap_index(y-state.L.cy[q],ny);
            const Idx src=(z-state.L.cz[q])*state.p.plane+static_cast<Idx>(sy)*nx;
            const auto* in=state.solid.data()+src;
            auto* out=state.blocked.data()+dst;
            for (int x=1;x<nx-1;++x) out[x]|=in[x-state.L.cx[q]];
          }
        }
      });
    }
#endif
    for (int z=0;z<cfg_.nz;++z) initialize_plane(s_,planes_[z]);
  }

  void run() {
    std::filesystem::create_directories(cfg_.out);
    const auto force_path=std::filesystem::path(cfg_.out)/"forces.csv";
    std::ofstream forces(force_path);
    if (!forces) throw std::runtime_error("Cannot write " + force_path.string());
    forces << "step,Fx,Fy,Fz,Cd\n" << std::setprecision(17);
    std::cout << "Writing initial snapshot" << std::endl;
    Kokkos::Timer timer;
    double other_seconds=0;
    step_seconds_=0;
    write_vtk(0);
    other_seconds+=timer.seconds();
    for (int completed=0; completed<cfg_.steps; ++completed) {
      const int t=completed+1;
      timer.reset();
      time_step();   // ends with a host-side copy, which fences
      step_seconds_+=timer.seconds();
      timer.reset();
      accumulate_mean_cd(t);
      if (t%cfg_.force_every==0 || t==cfg_.steps) write_force_row(forces,t);
      if (cfg_.progress_every>0 && t%cfg_.progress_every==0)
        std::cout << "Done " << t << " steps" << std::endl;
      if (t%cfg_.every==0 || t==cfg_.steps) {
        report(t);
        write_vtk(t);
      }
      other_seconds+=timer.seconds();
    }
    if (!forces) throw std::runtime_error("Error writing " + force_path.string());
    std::cout << "Mean Cd over last 25% of steps: " << std::setprecision(10)
              << cd_sum_/cd_count_ << '\n';
    std::cout << std::fixed << std::setprecision(6)
              << "Time stepping: " << step_seconds_ << " s ("
              << static_cast<double>(n_)*cfg_.steps/step_seconds_/1.0e6
              << " MLUPS) | diagnostics + output: " << other_seconds << " s\n";
  }

 private:
  Config cfg_;
  std::size_t n_;
  State s_{};
  // Population storage: one View per z-plane, so planes can be installed by
  // swapping handles instead of copying. pre_/fresh_/pend_/bc_ are scratch.
  std::vector<PopView> planes_;
  PopView pre_, fresh_, pend_, bc_;
  ForceView plane_forces_;
  double radius_=0, viscosity_=0, tau_=0, xc_=0, yc_=0;
  RevolvedProfile profile_{};
  Canopy canopy_{};
  RearPlates plates_{};
  double fx_=0, fy_=0, fz_=0, cd_sum_=0;
  double step_seconds_=0;  // wall time spent inside time_step() so far
  int cd_count_=0;

  // ======================= SETUP =========================================

  // Body radius, viscosity and relaxation time from Re and inlet speed.
  void configure_physics(double radius) {
    radius_=radius;
    const double diameter=2.0*radius_;
    viscosity_=cfg_.u_in*diameter/cfg_.reynolds;
    tau_=0.5+3.0*viscosity_;
    if (tau_<0.515)
      throw std::invalid_argument("tau too near 0.5 for this educational BGK solver; lower Re");
    xc_=(cfg_.nx-1.0)/2.0;
    yc_=(cfg_.ny-1.0)/2.0;
    s_.p={cfg_.nx,cfg_.ny,cfg_.nz,
          static_cast<Idx>(cfg_.nx)*cfg_.ny,
          cfg_.u_in,tau_,cfg_.smagorinsky};
    s_.L=make_lattice();
  }

  void allocate_state() {
    const std::size_t plane=static_cast<std::size_t>(s_.p.plane);
    // Plane storage is fully overwritten by initialize_plane (no zero-fill).
    planes_.resize(static_cast<std::size_t>(cfg_.nz));
    for (auto& pl : planes_)
      pl=PopView(Kokkos::view_alloc(Kokkos::WithoutInitializing,"f_plane"),plane,Q);
    pre_=PopView("pre",plane,Q);
    fresh_=PopView("fresh",plane,Q);
    pend_=PopView("pend",plane,Q);
    bc_=PopView("bc",plane,Q);
    s_.solid=MaskView("solid",n_);
  }

  // The central body is a continuous radial profile around the Z axis.
  // Arbitrary dimensionless ratios describe a generic test body.
  void configure_body_profile() {
    const double start=0.16*cfg_.nz;
    const double nose_length=2.8*radius_;
    const double mid_length=2.0*radius_;
    const double tail_length=2.7*radius_;
    profile_={start,
              start+nose_length,
              start+nose_length+mid_length,
              start+nose_length+mid_length+tail_length,
              radius_, 0.60*radius_};
    if (profile_.tail_end>0.77*cfg_.nz)
      throw std::invalid_argument("Shape too long for streamwise grid; increase --nz");
  }

  void configure_canopy() {
    canopy_={xc_,yc_,profile_.tail_end+cfg_.canopy_gap*radius_,
             cfg_.canopy_radius*radius_,2.0};
    if (cfg_.canopy && canopy_.zc+canopy_.R>0.85*cfg_.nz)
      throw std::invalid_argument("Canopy too long for streamwise grid; increase --nz");
  }

  void configure_rear_plates() {
    // Pivot about the original span centerline's exit from the rear taper.
    const double root_z=profile_.tail_end-0.5*radius_;
    const double overlap=0.25*radius_;
    const double degrees=std::acos(-1.0)/180.0;
    const double taper_slope=(profile_.end_radius-radius_)/(profile_.tail_end-profile_.barrel_end);
    const double previous_slope=std::tan(10.0*degrees);
    const double mount_z=root_z+overlap*previous_slope/(1.0-taper_slope*previous_slope);
    const double tilt=-30.0*degrees;  // toward the nose from the radial direction
    const double axial=std::sin(tilt), radial=std::cos(tilt);
    plates_=RearPlates{profile_.radius_at(mount_z)-overlap*radial,
                       mount_z-overlap*axial, 1.875*radius_+overlap,
                       radius_, std::max(0.75,0.10*radius_), axial, radial};
  }

  void voxelize() {
    const Idx count=voxelize_geometry(s_,profile_,plates_,canopy_,cfg_.canopy,xc_,yc_);
    if (!count) throw std::runtime_error("No solid cells in geometry");
  }

  // ======================= TIME STEP =====================================

  // One full LBM step as a rolling sweep over z-planes 1..nz-2.
  //
  // Invariant: while plane z is processed, planes_[z-1], planes_[z] and
  // planes_[z+1] still hold the OLD (post-collision) populations. The new
  // plane z goes to `fresh_`; the new plane z-1 waits in `pend_` until plane z
  // has finished reading the old z-1, and is then installed by swapping handles
  // (the old buffer becomes the next scratch plane).
  //
  // Planes 1 and nz-2 take a two-kernel path (stream, then collide) because the
  // inlet/outlet need their post-stream, pre-collision populations: from those
  // the boundary planes 0 and nz-1 are rebuilt (and collided) into `bc_`.
  void time_step() {
    const int nz=cfg_.nz;
    for (int z=1;z<nz-1;++z) {
      const PopView& fm=planes_[z-1];
      const PopView& fc=planes_[z];
      const PopView& fp=planes_[z+1];
      if (z==1) {
        stream_plane_pre(s_,fm,fc,fp,pre_,z,plane_forces_);
        update_plane<PlaneUpdate::collision>(s_,pre_,fresh_,z);
        update_plane<PlaneUpdate::inlet>(s_,pre_,bc_,0);
        std::swap(planes_[0],bc_);          // new inlet plane in; old buffer is scratch
      } else if (z==nz-2) {
        stream_plane_pre(s_,fm,fc,fp,pre_,z,plane_forces_);
        update_plane<PlaneUpdate::collision>(s_,pre_,fresh_,z);
        update_plane<PlaneUpdate::outlet>(s_,pre_,bc_,cfg_.nz-1);     // installed after the loop
      } else {
        stream_collide_plane(s_,fm,fc,fp,fresh_,z,plane_forces_);
      }
      if (z>=2) std::swap(planes_[z-1],pend_);  // install new z-1, recycle old buffer
      std::swap(pend_,fresh_);                  // new z waits in pend_
    }
    std::swap(planes_[nz-2],pend_);
    std::swap(planes_[nz-1],bc_);
    sum_plane_forces();
  }

  // Per-plane forces stay on the execution space during the sweep; sum them
  // on the host in plane order (deterministic across planes).
  void sum_plane_forces() {
    auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),plane_forces_);
    Force3 total;
    for (std::size_t z=0;z<h.extent(0);++z) total+=h(z);
    fx_=total.x; fy_=total.y; fz_=total.z;
  }

  // ======================= DIAGNOSTICS ===================================

  double cd() const {
    const double pi=std::acos(-1.0);
    return fz_/(0.5*cfg_.u_in*cfg_.u_in*pi*radius_*radius_);
  }

  void accumulate_mean_cd(int t) {
    if (t>cfg_.steps*3LL/4) { cd_sum_+=cd(); ++cd_count_; }
  }

  void write_force_row(std::ostream& forces,int t) const {
    forces << t << ',' << fx_ << ',' << fy_ << ',' << fz_ << ',' << cd() << '\n';
  }

  void print_banner() const {
    std::cout << "Kokkos D3Q19 BGK (" << ExecSpace::name() << ", "
              << ExecSpace().concurrency() << " threads), grid "
              << cfg_.nx << 'x' << cfg_.ny << 'x' << cfg_.nz
              << ", generic ogive body radius=" << radius_
              << ", U=" << cfg_.u_in << ", Re=" << cfg_.reynolds
              << ", nu=" << viscosity_ << ", tau=" << tau_
              << ", Cs=" << cfg_.smagorinsky << std::endl;
#ifdef LBM_AVX_COLLISION
    std::cout << "Interior collision kernel: " << (use_wide ? "AVX-512 (8 doubles)" : use_avx ? "AVX (4 doubles)" : "scalar")
              << std::endl;
#endif
  }

  void report(int t) const {
    Stats st;
    for (int z=0;z<cfg_.nz;++z) st+=scan_plane_stats(s_,planes_[z],z);
    if (st.bad>0)
      throw std::runtime_error("Nonpositive/nonfinite density: run is unstable");
    if (st.minrho<0.3 || st.maxrho>2.0 || st.maxu>0.35)
      throw std::runtime_error("Flow became unstable; reduce U/Re or refine grid");
    std::cout << "step " << std::setw(6) << t << " | rho ["
              << std::fixed << std::setprecision(5)
              << st.minrho << ", " << st.maxrho << "] | max |u|=" << st.maxu
              << " | Fx=" << fx_ << " Fy=" << fy_ << " Fz=" << fz_
              << " Cd=" << cd()
              << std::setprecision(1) << " | " << static_cast<double>(n_)*t/step_seconds_/1.0e6
              << " MLUPS\n";
  }

  // ======================= OUTPUT ========================================

  // VTK XML appended data uses explicitly little-endian byte counts and values.
  static void little_endian(std::ostream& out, std::uint64_t value, int bytes) {
    for (int i=0; i<bytes; ++i)
      out.put(static_cast<char>((value >> (8*i)) & 0xff));
  }
  static void write_float(std::ostream& out, float value) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,
                  "VTK Float32 requires IEEE 754 float");
    std::uint32_t bits;
    std::memcpy(&bits,&value,sizeof(bits));
    little_endian(out,bits,4);
  }

  // Serialise host copies of the fields as a binary .vti ImageData file.
  void write_vti(int t,
                 const Kokkos::View<float*,Kokkos::HostSpace>& ux, const Kokkos::View<float*,Kokkos::HostSpace>& uy,
                 const Kokkos::View<float*,Kokkos::HostSpace>& uz, const Kokkos::View<float*,Kokkos::HostSpace>& rho,
                 const Kokkos::View<float*,Kokkos::HostSpace>& wmag,
                 const Kokkos::View<std::uint8_t*,Kokkos::HostSpace>& solid) const {
    const int nx=cfg_.nx,ny=cfg_.ny,nz=cfg_.nz;
    std::ostringstream name;
    name << "flow_" << std::setw(6) << std::setfill('0') << t << ".vti";
    const auto filename=(std::filesystem::path(cfg_.out)/name.str());
    std::ofstream out(filename, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write " + filename.string());

    // Offsets count bytes from the first byte after the appended-data underscore.
    // Each raw block starts with a UInt64 byte count, followed by its payload.
    const std::uint64_t count=static_cast<std::uint64_t>(n_);
    const std::uint64_t vector_bytes=count*3*4, scalar_bytes=count*4;
    const std::uint64_t speed_offset=8+vector_bytes;
    const std::uint64_t density_offset=speed_offset+8+scalar_bytes;
    const std::uint64_t curl_offset=density_offset+8+scalar_bytes;
    const std::uint64_t solid_offset=curl_offset+8+scalar_bytes;
    out << "<?xml version=\"1.0\"?>\n"
           "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
           "  <ImageData WholeExtent=\"0 " << nx-1 << " 0 " << ny-1 << " 0 " << nz-1
        << "\" Origin=\"0 0 0\" Spacing=\"1 1 1\">\n"
           "    <Piece Extent=\"0 " << nx-1 << " 0 " << ny-1 << " 0 " << nz-1 << "\">\n"
           "      <PointData Scalars=\"speed\" Vectors=\"velocity\">\n"
           "        <DataArray type=\"Float32\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"appended\" offset=\"0\"/>\n"
           "        <DataArray type=\"Float32\" Name=\"speed\" format=\"appended\" offset=\"" << speed_offset << "\"/>\n"
           "        <DataArray type=\"Float32\" Name=\"density\" format=\"appended\" offset=\"" << density_offset << "\"/>\n"
           "        <DataArray type=\"Float32\" Name=\"vorticity_magnitude\" format=\"appended\" offset=\"" << curl_offset << "\"/>\n"
           "        <DataArray type=\"UInt8\" Name=\"solid\" format=\"appended\" offset=\"" << solid_offset << "\"/>\n"
           "      </PointData>\n      <CellData/>\n    </Piece>\n  </ImageData>\n"
           "  <AppendedData encoding=\"raw\">_";
    little_endian(out,vector_bytes,8);
    for(std::size_t i=0;i<n_;++i) {
      write_float(out,ux(i)); write_float(out,uy(i)); write_float(out,uz(i));
    }
    little_endian(out,scalar_bytes,8);
    lbm_host::write_speed(out,ux.data(),uy.data(),uz.data(),n_);
    little_endian(out,scalar_bytes,8);
    for(std::size_t i=0;i<n_;++i) write_float(out,rho(i));
    little_endian(out,scalar_bytes,8);
    for(std::size_t i=0;i<n_;++i) write_float(out,wmag(i));
    little_endian(out,count,8);
    out.write(reinterpret_cast<const char*>(solid.data()),
              static_cast<std::streamsize>(n_));
    out << "</AppendedData>\n</VTKFile>\n";
    if(!out) throw std::runtime_error("Error writing " + filename.string());
    std::cout << "wrote " << filename.string() << std::endl;
  }

  void write_vtk(int t) const {
    Fields F{FloatView("ux",n_),FloatView("uy",n_),FloatView("uz",n_),
             FloatView("rho",n_),FloatView("wmag",n_)};
    for (int z=0;z<cfg_.nz;++z) gather_plane_fields(s_,planes_[z],z,F);
    compute_vorticity(s_,F);
    // On host-only backends these mirrors alias the device Views (no copy).
    const auto hux=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),F.ux);
    const auto huy=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),F.uy);
    const auto huz=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),F.uz);
    const auto hrho=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),F.rho);
    const auto hw=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),F.wmag);
    const auto hsolid=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),s_.solid);
    write_vti(t,hux,huy,huz,hrho,hw,hsolid);
  }
};

}  // namespace lbm

int main(int argc,char** argv) {
  // Kokkos must start first: it consumes --kokkos-* options from argv.
  // The guard outlives the Solver, so all Views are freed before finalize.
  Kokkos::ScopeGuard guard(argc,argv);
  try {
    const lbm::Config cfg=lbm::parse_args(argc,argv);
    if (cfg.help) { lbm::usage(argv[0]); return EXIT_SUCCESS; }
    lbm::Solver(cfg).run();
  } catch(const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n'; return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
