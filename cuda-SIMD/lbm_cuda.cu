// Modified for the -SIMD variant of andrei-darlau/lattice-boltzmann.
// Native CUDA D3Q19 LBM: paired collision, one cell per streaming work item.
// Collision in place, pull streaming into a second local buffer,
// then non-equilibrium extrapolation at the open boundaries.
// Geometry setup and VTK/CSV serialization remain host-side.
// Population storage is direction-major (LayoutLeft, cell index contiguous).

#include "../common/obj_geometry.hpp"
#include "../common/host_fields.hpp"
#include "../common/gpu_domain.hpp"
#include <optional>
#include <cuda_runtime.h>
#include "collision.cuh"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(LBM_ALLOW_INLINE)
#define LBM_HOT
#elif defined(__GNUC__) || defined(__clang__)
#define LBM_HOT __attribute__((noinline))
#elif defined(_MSC_VER)
#define LBM_HOT __declspec(noinline)
#else
#define LBM_HOT
#endif

namespace {
constexpr int Q = 19;
// Trivially copyable stencil: captured by value in device lambdas.
struct Stencil {
  int cx[Q], cy[Q], cz[Q], opposite[Q];
};
constexpr Stencil lattice = {
    {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0},
    {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1},
    {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1},
    {0, 2,1, 4,3, 6,5, 8,7, 10,9, 12,11, 14,13, 16,15, 18,17}
};
using Index = std::int64_t;
struct Populations {
  double* ptr;
  Index n;
#ifdef LBM_CUDA_3D
  __host__ __device__ __forceinline__ double& operator()(Index i,int q) const { return ptr[q*n+i]; }
#else
  __host__ __device__ double& operator()(Index i,int q) const { return ptr[q*n+i]; }
#endif
};
static void check(cudaError_t status) {
  if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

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
};
struct Macros { double rho, ux, uy, uz; };

void usage(const char* name) {
  std::cout << "Usage: " << name << " [--nx N] [--ny N] [--nz N]"
               " [--steps N] [--every N (0 disables snapshots)] [--u U] [--re RE]"
               " [--smagorinsky CS] [--canopy 0|1] [--canopy-gap G]"
               " [--canopy-radius R] [--force-every N] [--progress-every N] [--obj FILE] [--out DIRECTORY]\n"
               "Canopy defaults to 0; gap and radius are in body radii (defaults 4.0 and 1.6); "
               "force output defaults to every 10 steps.\n"
               "Native CUDA D3Q19 LBM around a GENERIC ogive/cylinder/boattail solid, +Z flow.\n";
}
Config parse_args(int argc, char** argv) {
  Config c;
  for (int k=1; k<argc; ++k) {
    std::string a=argv[k];
    if (a=="--help" || a=="-h") { throw std::invalid_argument("Use --help by itself"); }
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
  if (c.nx<28 || c.ny<28 || c.nz<64 || c.steps<1 || c.every<0)
    throw std::invalid_argument("Grid must be at least 28x28x64; steps >= 1 and every >= 0");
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
__host__ __device__ inline std::size_t idx(int x,int y,int z,int nx,int ny) {
  return (static_cast<std::size_t>(z)*ny + y)*nx + x;
}

// ---------------------------------------------------------------------------
// LBM primitives
// ---------------------------------------------------------------------------

// Device-callable numerical primitives; the per-cell formulas are unchanged.
__host__ __device__ inline bool compute_moments(const Stencil&, const double* f,
                                          Macros& m) {
  const double rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                  +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  const double mx=f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14];
  const double my=f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18];
  const double mz=f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18];
  if (!isfinite(rho) || !(rho>0.0)) return false;
  m={rho,mx/rho,my/rho,mz/rho};
  return isfinite(m.ux) && isfinite(m.uy) && isfinite(m.uz);
}

__host__ __device__ inline bool read_moments(const Stencil& s, const Populations& f,
                                       Index i, Macros& m) {
  double local[Q];
  for(int q=0;q<Q;++q) local[q]=f(i,q);
  return compute_moments(s,local,m);
}

__host__ __device__ inline double smagorinsky_tau(const Stencil& s, const double* fi,
                                             const Macros& m,double tau0,double cs) {
  double eq[Q];
  lbm_cuda::equilibria(eq,m.rho,m.ux,m.uy,m.uz);
  double pxx=0,pyy=0,pzz=0,pxy=0,pxz=0,pyz=0;
  for(int q=0;q<Q;++q) {
    const double neq=fi[q]-eq[q];
    pxx+=s.cx[q]*s.cx[q]*neq; pyy+=s.cy[q]*s.cy[q]*neq;
    pzz+=s.cz[q]*s.cz[q]*neq; pxy+=s.cx[q]*s.cy[q]*neq;
    pxz+=s.cx[q]*s.cz[q]*neq; pyz+=s.cy[q]*s.cz[q]*neq;
  }
  const double norm=sqrt(pxx*pxx+pyy*pyy+pzz*pzz+
                                2*(pxy*pxy+pxz*pxz+pyz*pyz));
  const double cs2=cs*cs;
  return 0.5*(tau0+sqrt(tau0*tau0+36.0/sqrt(2.0)*cs2*norm/m.rho));
}

// Translate a flattened index into Cartesian coordinates.
__host__ __device__ inline void coordinates(Index i,int nx,int ny,int& x,int& y,int& z) {
  x=static_cast<int>(i%nx);
  const Index yz=i/nx;
  y=static_cast<int>(yz%ny);
  z=static_cast<int>(yz/ny);
}

// ---------------------------------------------------------------------------
// Geometry primitives
// ---------------------------------------------------------------------------

// The ogive profile is defined in lattice units, not physical dimensions.
// s = distance from the front tip; 0 <= s <= nose_length.
// The formula gives R(0)=0 and R(L)=radius, with zero slope at R(L).
inline double tangent_ogive(double s, double nose_length, double radius) {
  if (s <= 0.0) return 0.0;
  if (s >= nose_length) return radius;
  const double rho = (nose_length*nose_length + radius*radius)/(2.0*radius);
  return std::sqrt(std::max(0.0, rho*rho - (nose_length-s)*(nose_length-s)))
         + radius - rho;
}

// Generic surface of revolution used directly by the LBM solid-mask builder
struct RevolvedProfile {
  double tip, nose_end, barrel_end, tail_end, max_radius, end_radius;

  double radius_at(double z) const {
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

  bool inside(double dx, double dy, double z) const {
    const double x=std::abs(dx), y=std::abs(dy);
    const double dz=z-root_z;
    auto within_span = [&](double distance) {
      const double dr=distance-root_r;
      const double along=dr*radial+dz*axial;
      const double normal=dz*radial-dr*axial;
      return along>=0 && along<=span && std::abs(normal)<=half_thickness;
    };
    return (y<=half_width && within_span(x)) || (x<=half_width && within_span(y));
  }
};

struct Canopy {
  double xc, yc, zc, R, thick;
  bool inside(double x,double y,double z) const {
    const double dx=x-xc, dy=y-yc, dz=z-zc;
    const double dist=std::sqrt(dx*dx+dy*dy+dz*dz);
    return dz>=0 && dist>=R-thick && dist<=R;
  }
};

// Output fields gathered for VTK / diagnostics
struct Fields {
  std::vector<float> ux, uy, uz, rho, wmag;
};
struct FlowStats { double minrho, maxrho, maxu; };

// Device kernels keep populations direction-major for coalesced loads.
__global__ void initialize_kernel(Populations f, Populations next, Index n, double u) {
  Index i=static_cast<Index>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n) return;
  double eq[Q]; lbm_cuda::equilibria(eq,1.0,0.0,0.0,u);
  for(int q=0;q<Q;++q) f(i,q)=next(i,q)=eq[q];
}
#define LBM_PAIR_INLINE __device__ __forceinline__
LBM_PAIR_INLINE bool relax_lane(double* f, const Stencil& s, double tau, double cs, double omega) {
  Macros m;
  if (!compute_moments(s,f,m)) return false;
  const double local=cs>0 ? smagorinsky_tau(s,f,m,tau,cs) : tau;
  if (!isfinite(local) || local<=0) return false;
  lbm_cuda::bgk_relax(f,m.rho,m.ux,m.uy,m.uz,cs>0 ? 1.0/local : omega);
  return true;
}
#include "../common/collision_pair.hpp"

__global__ void collision_kernel(Populations f,const std::uint8_t* mask,Index begin,Index end,Stencil s,
                                 double tau,double cs,int* invalid
#ifdef LBM_CUDA_3D
                                 ,double omega
#endif
                                 ) {
  const Index i=begin+2*(static_cast<Index>(blockIdx.x)*blockDim.x+threadIdx.x);
#ifndef LBM_CUDA_3D
  const double omega=1.0/tau;
#endif
  if (i<end && !collide_pair(f.ptr,f.n,mask,i,end,s,tau,cs,omega))
    atomicExch(invalid,1);
}
#ifdef LBM_CUDA_3D
struct NeighborOffsets {
  Index values[Q];
};

__global__ void stream_3d(Populations f, Populations next, const std::uint8_t* mask,
                          int nx, int ny, int nz, Stencil s, NeighborOffsets offsets,
                          double* force) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  const int y=blockIdx.y*blockDim.y+threadIdx.y;
  const int z=1+blockIdx.z*blockDim.z+threadIdx.z;
  if (x>=nx || y>=ny || z>=nz-1) return;
  const Index i=idx(x,y,z,nx,ny);
  if (mask[i]) return;
  const Index plane=static_cast<Index>(nx)*ny;
  const bool at_periodic_edge=x==0 || x==nx-1 || y==0 || y==ny-1;
#else
__global__ void stream_kernel(Populations f,Populations next,const std::uint8_t* mask,
                              int nx,int ny,int nz,Stencil s,double* force) {
  Index plane=static_cast<Index>(nx)*ny;
  Index i=plane+static_cast<Index>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=plane*(nz-1) || mask[i]) return;
  int x,y,z; coordinates(i,nx,ny,x,y,z);
#endif
  double fx=0,fy=0,fz=0;
  for(int q=0;q<Q;++q) {
#ifdef LBM_CUDA_3D
    Index source=i+offsets.values[q];
    if (at_periodic_edge) {
      const int sx=x-s.cx[q], sy=y-s.cy[q];
      if (sx<0) source+=nx; else if (sx>=nx) source-=nx;
      if (sy<0) source+=plane; else if (sy>=ny) source-=plane;
    }
#else
    int sx=x-s.cx[q],sy=y-s.cy[q];
    if(sx<0) sx+=nx; else if(sx>=nx) sx-=nx;
    if(sy<0) sy+=ny; else if(sy>=ny) sy-=ny;
    Index source=idx(sx,sy,z-s.cz[q],nx,ny);
#endif
    if(mask[source]) {
      int oq=s.opposite[q]; double reflected=f(i,oq); next(i,q)=reflected;
      fx+=2*reflected*s.cx[oq]; fy+=2*reflected*s.cy[oq]; fz+=2*reflected*s.cz[oq];
    } else next(i,q)=f(source,q);
  }
  if(fx!=0) atomicAdd(force,fx);
  if(fy!=0) atomicAdd(force+1,fy);
  if(fz!=0) atomicAdd(force+2,fz);
}
__global__ void boundary_kernel(Populations next,Index plane,int nz,double u,Stencil s,int* invalid,bool lower,bool upper) {
  Index j=static_cast<Index>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(j>=2*plane || (j<plane ? !lower : !upper)) return;
  bool inlet=j<plane; Index xy=inlet?j:j-plane;
  Index dest=inlet?xy:xy+(nz-1)*plane, adj=inlet?xy+plane:xy+(nz-2)*plane;
  Macros a;
  if(!read_moments(s,next,adj,a)) { atomicExch(invalid,1); return; }
  double imposed[Q], adjacent[Q];
  if(inlet) lbm_cuda::equilibria(imposed,a.rho,0,0,u);
  else lbm_cuda::equilibria(imposed,1,a.ux,a.uy,a.uz);
  lbm_cuda::equilibria(adjacent,a.rho,a.ux,a.uy,a.uz);
  for(int q=0;q<Q;++q) next(dest,q)=imposed[q]+next(adj,q)-adjacent[q];
}
__global__ void fields_kernel(Populations f,const std::uint8_t* mask,Index n,
                              Stencil s,float* fields,int* invalid) {
  Index i=static_cast<Index>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n) return;
  if(mask[i]) { fields[i]=fields[n+i]=fields[2*n+i]=fields[4*n+i]=0; fields[3*n+i]=1; return; }
  Macros m;
  if(!read_moments(s,f,i,m)) { atomicExch(invalid,1); return; }
  fields[i]=m.ux; fields[n+i]=m.uy; fields[2*n+i]=m.uz; fields[3*n+i]=m.rho; fields[4*n+i]=0;
}
__global__ void curl_kernel(float* fields,const std::uint8_t* mask,Index n,int nx,int ny,int nz) {
  Index i=static_cast<Index>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n || mask[i]) return;
  int x,y,z; coordinates(i,nx,ny,x,y,z);
  auto xm=idx(x==0?nx-1:x-1,y,z,nx,ny), xp=idx(x==nx-1?0:x+1,y,z,nx,ny);
  auto ym=idx(x,y==0?ny-1:y-1,z,nx,ny), yp=idx(x,y==ny-1?0:y+1,z,nx,ny);
  auto zm=idx(x,y,z==0?0:z-1,nx,ny), zp=idx(x,y,z==nz-1?nz-1:z+1,nx,ny);
  double dz=(z==0 || z==nz-1)?1.0:2.0;
  double wx=(fields[2*n+yp]-fields[2*n+ym])/2-(fields[n+zp]-fields[n+zm])/dz;
  double wy=(fields[zp]-fields[zm])/dz-(fields[2*n+xp]-fields[2*n+xm])/2;
  double wz=(fields[n+xp]-fields[n+xm])/2-(fields[yp]-fields[ym])/2;
  fields[4*n+i]=sqrt(wx*wx+wy*wy+wz*wz);
}
static unsigned blocks(Index n) { return static_cast<unsigned>((n+255)/256); }

class Solver {
 public:
  explicit Solver(Config c) : cfg_(std::move(c)),
      domain_(cfg_.nx,cfg_.ny,cfg_.nz),
      n_(static_cast<std::size_t>(cfg_.nx)*cfg_.ny*domain_.depth()),
      solid_(n_,0) {
    const auto mesh=cfg_.obj.empty() ? std::optional<lbm_host::ObjGeometry>{}
        : lbm_host::ObjGeometry::load(cfg_.obj,cfg_.nx,cfg_.ny,cfg_.nz);
    configure_physics(mesh ? mesh->radius() : std::min(cfg_.nx,cfg_.ny)/8.5);
    if (mesh) {
      const auto count=mesh->voxelize(solid_.data(),cfg_.nx,cfg_.ny,domain_.depth(),domain_.origin());
      if (!domain_.any_solid(count>0)) throw std::runtime_error("No solid cells in OBJ geometry");
    } else {
      configure_body_profile();
      configure_canopy();
      configure_rear_plates();
      voxelize_geometry();
    }
    solid_device_=thrust::device_vector<std::uint8_t>(solid_.begin(),solid_.end());
    f_storage_.resize(n_*Q); next_storage_.resize(n_*Q);
    f_={thrust::raw_pointer_cast(f_storage_.data()),static_cast<Index>(n_)};
    next_={thrust::raw_pointer_cast(next_storage_.data()),static_cast<Index>(n_)};
    invalid_.resize(1); force_.resize(3);
    initialize_populations();
  }

  void run() {
    std::ofstream forces;
    if (domain_.root()) {
      std::filesystem::create_directories(cfg_.out);
      const auto force_path=std::filesystem::path(cfg_.out)/"forces.csv";
      forces.open(force_path);
      if (!forces) throw std::runtime_error("Cannot write " + force_path.string());
      forces << "step,Fx,Fy,Fz,Cd\n" << std::setprecision(17);
      print_banner();
    }
    if (cfg_.every>0) write_vtk(0);
    using Clock=std::chrono::steady_clock;
    Clock::duration solver_time{};
    for (int completed=0;completed<cfg_.steps;++completed) {
      const int t=completed+1;
      const auto start=Clock::now();
      time_step();
      solver_time+=Clock::now()-start;
      accumulate_mean_cd(t);
      if (domain_.root() && (t%cfg_.force_every==0 || t==cfg_.steps)) write_force_row(forces,t);
      if (domain_.root() && cfg_.progress_every>0 && t%cfg_.progress_every==0)
        std::cout << "Done " << t << " steps" << std::endl;
      if (cfg_.every>0 && (t%cfg_.every==0 || t==cfg_.steps)) {
#ifndef LBM_MPI
        report(t);
#endif
        write_vtk(t);
      }
    }
    const double seconds=domain_.max_time(std::chrono::duration<double>(solver_time).count());
    if (!domain_.root()) return;
    if (!forces) throw std::runtime_error("Error writing forces.csv");
    std::cout << "Mean Cd over last 25% of steps: " << std::setprecision(10)
              << cd_sum_/cd_count_ << '\n';
    std::cout << "Time stepping: " << std::setprecision(9)
              << seconds << " s\n";
  }

 private:
  Config cfg_;
  lbm_gpu::Domain domain_;
  std::size_t n_;
  std::vector<std::uint8_t> solid_;
  thrust::device_vector<std::uint8_t> solid_device_;
  thrust::device_vector<double> f_storage_,next_storage_,force_;
  thrust::device_vector<int> invalid_;
  Populations f_, next_;
  double radius_=0, viscosity_=0, tau_=0;
  double xc_=0, yc_=0;
  RevolvedProfile profile_{};
  Canopy canopy_{};
  RearPlates plates_{};
  double fx_=0, fy_=0, fz_=0, cd_sum_=0;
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
  }

  // The central body is a continuous radial profile around the Z axis:
  //   x = cx + R(z)*cos(phi), y = cy + R(z)*sin(phi).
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

  // Rasterise body + plates + optional canopy into the Cartesian solid mask.
  void voxelize_geometry() {
    std::size_t solid_count=0;
    for(int z=0;z<domain_.depth();++z) {
      const int global_z=z+domain_.origin();
      const double r=profile_.radius_at(static_cast<double>(global_z));
      for(int y=0;y<cfg_.ny;++y) {
        auto* row=solid_.data()+idx(0,y,z,cfg_.nx,cfg_.ny);
        const double dy=y-yc_;
        solid_count+=lbm_host::voxelize_row(row,cfg_.nx,xc_,dy,r,[&](int x) {
          return plates_.inside(x-xc_,dy,global_z) || (cfg_.canopy && canopy_.inside(x,y,global_z));
        });
      }
    }
    if (!domain_.any_solid(solid_count>0)) throw std::runtime_error("No solid cells in geometry");
  }

 public:
  // Initial values for all cells in both buffers, including solid cells.
  void initialize_populations() {
    initialize_kernel<<<blocks(n_),256>>>(f_,next_,n_,cfg_.u_in);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
  }

  void time_step() {
    auto mask=thrust::raw_pointer_cast(solid_device_.data());
    auto invalid=thrust::raw_pointer_cast(invalid_.data());
    auto force=thrust::raw_pointer_cast(force_.data());
    check(cudaMemset(invalid,0,sizeof(int)));
    check(cudaMemset(force,0,3*sizeof(double)));
    const Index begin=domain_.owned_begin(), end=domain_.owned_end();
#ifdef LBM_CUDA_3D
    collision_kernel<<<blocks((end-begin+1)/2),256>>>(f_,mask,begin,end,lattice,tau_,cfg_.smagorinsky,invalid,1.0/tau_);
#else
    collision_kernel<<<blocks((end-begin+1)/2),256>>>(f_,mask,begin,end,lattice,tau_,cfg_.smagorinsky,invalid);
#endif
    check(cudaGetLastError());
    domain_.exchange(f_.ptr,f_.n);
    const Index plane=static_cast<Index>(cfg_.nx)*cfg_.ny;
    const int nz=domain_.depth();
#ifdef LBM_CUDA_3D
    NeighborOffsets offsets{};
    for (int q=0;q<Q;++q)
      offsets.values[q]=-lattice.cx[q]-static_cast<Index>(cfg_.nx)*lattice.cy[q]-plane*lattice.cz[q];
    // Map each warp to adjacent X cells in the direction-major allocation.
    const dim3 block(32,4,2);
    const dim3 grid(1+(cfg_.nx-1)/block.x,1+(cfg_.ny-1)/block.y,1+(nz-3)/block.z);
    stream_3d<<<grid,block>>>(f_,next_,mask,cfg_.nx,cfg_.ny,nz,lattice,offsets,force);
#else
    stream_kernel<<<blocks(plane*(nz-2)),256>>>(f_,next_,mask,cfg_.nx,cfg_.ny,nz,lattice,force);
#endif
    if (domain_.inlet() || domain_.outlet())
      boundary_kernel<<<blocks(2*plane),256>>>(next_,plane,nz,cfg_.u_in,lattice,invalid,domain_.inlet(),domain_.outlet());
    check(cudaGetLastError());
    int bad=0; double totals[3];
    check(cudaMemcpy(&bad,invalid,sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(totals,force,sizeof(totals),cudaMemcpyDeviceToHost));
    domain_.sum_step(totals[0],totals[1],totals[2],bad);
    if(bad) throw std::runtime_error("Invalid flow state during time step");
    fx_=totals[0]; fy_=totals[1]; fz_=totals[2];
    std::swap(f_,next_);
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
    std::cout << "Native CUDA D3Q19 BGK, grid " << cfg_.nx << 'x' << cfg_.ny << 'x' << cfg_.nz
              << ", generic ogive body radius=" << radius_
              << ", U=" << cfg_.u_in << ", Re=" << cfg_.reynolds
              << ", nu=" << viscosity_ << ", tau=" << tau_
              << ", Cs=" << cfg_.smagorinsky << "\n";
  }

  // Reduce min/max density, maximum speed and invalid count in one pass.
  FlowStats scan_flow_stats() const {
    Fields fields; gather_fields(fields);
    FlowStats result{std::numeric_limits<double>::max(),0,0};
    for(std::size_t i=0;i<n_;++i) {
      if(solid_[i]) continue;
      result.minrho=std::min(result.minrho,static_cast<double>(fields.rho[i]));
      result.maxrho=std::max(result.maxrho,static_cast<double>(fields.rho[i]));
      double speed=std::sqrt(double(fields.ux[i])*fields.ux[i]+double(fields.uy[i])*fields.uy[i]+double(fields.uz[i])*fields.uz[i]);
      result.maxu=std::max(result.maxu,speed);
    }
    return result;
  }

  void report(int t) const {
    const FlowStats s=scan_flow_stats();
    report_stats(t,s);
  }

  void report_stats(int t, const FlowStats& s) const {
    if (s.minrho<0.3 || s.maxrho>2.0 || s.maxu>0.35)
      throw std::runtime_error("Flow became unstable; reduce U/Re or refine grid");
    std::cout << "step " << std::setw(6) << t << " | rho ["
              << std::fixed << std::setprecision(5)
              << s.minrho << ", " << s.maxrho << "] | max |u|=" << s.maxu
              << " | Fx=" << fx_ << " Fy=" << fy_ << " Fz=" << fz_
              << " Cd=" << cd() << '\n';
  }

  // ======================= OUTPUT ========================================

  // GPU diagnostics: columns 0..4 are ux, uy, uz, rho, vorticity magnitude.
  // Transfer only these float output fields to the CPU, not 19 populations.
  void gather_fields(Fields& F) const {
    thrust::device_vector<float> device(n_*5);
    thrust::device_vector<int> invalid(1,0);
    float* fields=thrust::raw_pointer_cast(device.data());
    int* bad=thrust::raw_pointer_cast(invalid.data());
    const auto* mask=thrust::raw_pointer_cast(solid_device_.data());
    fields_kernel<<<blocks(n_),256>>>(f_,mask,n_,lattice,fields,bad);
    curl_kernel<<<blocks(n_),256>>>(fields,mask,n_,cfg_.nx,cfg_.ny,domain_.depth());
    check(cudaGetLastError());
    int failed=0; check(cudaMemcpy(&failed,bad,sizeof(int),cudaMemcpyDeviceToHost));
    if(failed) throw std::runtime_error("Invalid flow state during field gathering");
    thrust::host_vector<float> host=device;
    F.ux.assign(host.begin(),host.begin()+n_);
    F.uy.assign(host.begin()+n_,host.begin()+2*n_);
    F.uz.assign(host.begin()+2*n_,host.begin()+3*n_);
    F.rho.assign(host.begin()+3*n_,host.begin()+4*n_);
    F.wmag.assign(host.begin()+4*n_,host.end());
  }

 private:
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

  // Serialise the gathered fields as a binary .vti ImageData file.
  LBM_HOT void write_vti(int t,const Fields& F,const std::vector<std::uint8_t>& mask) const {
    const int nx=cfg_.nx,ny=cfg_.ny,nz=cfg_.nz;
    std::ostringstream name;
    name << "flow_" << std::setw(6) << std::setfill('0') << t << ".vti";
    const auto filename=(std::filesystem::path(cfg_.out)/name.str());
    std::ofstream out(filename, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write " + filename.string());

    // Offsets count bytes from the first byte after the appended-data underscore.
    // Each raw block starts with a UInt64 byte count, followed by its payload.
    const std::uint64_t count=static_cast<std::uint64_t>(mask.size());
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
    for(std::size_t i=0;i<mask.size();++i) {
      write_float(out,F.ux[i]); write_float(out,F.uy[i]); write_float(out,F.uz[i]);
    }
    little_endian(out,scalar_bytes,8);
    lbm_host::write_speed(out,F.ux.data(),F.uy.data(),F.uz.data(),mask.size());
    little_endian(out,scalar_bytes,8);
    for (float v:F.rho) write_float(out,v);
    little_endian(out,scalar_bytes,8);
    for (float v:F.wmag) write_float(out,v);
    little_endian(out,count,8);
    out.write(reinterpret_cast<const char*>(mask.data()),
              static_cast<std::streamsize>(mask.size()));
    out << "</AppendedData>\n</VTKFile>\n";
    if(!out) throw std::runtime_error("Error writing " + filename.string());
    std::cout << "wrote " << filename.string() << '\n';
  }

  void write_vtk(int t) const {
#ifdef LBM_MPI
    domain_.exchange(f_.ptr,f_.n);
#endif
    Fields F;
    gather_fields(F);
    domain_.gather(F.ux);
    domain_.gather(F.uy);
    domain_.gather(F.uz);
    domain_.gather(F.rho);
    domain_.gather(F.wmag);
    auto mask=solid_;
    domain_.gather(mask);
    if (!domain_.root()) return;
#ifdef LBM_MPI
    if (t>0) {
      FlowStats stats{std::numeric_limits<double>::max(),0,0};
      for (std::size_t i=0;i<mask.size();++i) {
        if (mask[i]) continue;
        const double x=F.ux[i], y=F.uy[i], z=F.uz[i];
        stats.minrho=std::min(stats.minrho,static_cast<double>(F.rho[i]));
        stats.maxrho=std::max(stats.maxrho,static_cast<double>(F.rho[i]));
        stats.maxu=std::max(stats.maxu,std::sqrt(x*x+y*y+z*z));
      }
      report_stats(t,stats);
    }
#endif
    write_vti(t,F,mask);
  }
};
} // namespace

int main(int argc,char** argv) {
#ifdef LBM_MPI
  lbm_mpi::Session mpi(argc,argv);
#endif
  try {
#ifdef LBM_MPI
    lbm_mpi::select_device();
#endif
    for(int k=1;k<argc;++k) {
      const std::string arg=argv[k];
      if(arg=="--help" || arg=="-h") { usage(argv[0]); return EXIT_SUCCESS; }
    }
    Solver(parse_args(argc,argv)).run();
  }
  catch(const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
#ifdef LBM_MPI
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
