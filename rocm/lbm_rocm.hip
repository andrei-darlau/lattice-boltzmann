// Native ROCm D3Q19 LBM: one work item per lattice cell.
// A fused collision/push-streaming kernel writes the next lattice directly,
// followed by non-equilibrium reconstruction at the open boundaries.
// Geometry setup and VTK/CSV serialization remain host-side.
// Population storage is direction-major (LayoutLeft, cell index contiguous).

#include "../common/obj_geometry.hpp"
#include "../common/host_fields.hpp"
#include <optional>
#include <hip/hip_runtime.h>

#include <algorithm>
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
// The stencil is small enough to pass by value to the kernels.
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
  __device__ __forceinline__ double& operator()(Index i, int q) const { return ptr[q*n+i]; }
};
void check_hip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

template<class T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) {
    check_hip(hipMalloc(&data_, count * sizeof(T)), "hipMalloc");
  }

  ~DeviceBuffer() {
    if (data_) (void)hipFree(data_);
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
};

template<class T>
class PinnedHostBuffer {
 public:
  explicit PinnedHostBuffer(std::size_t count) {
    check_hip(hipHostMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
              "hipHostMalloc");
  }

  ~PinnedHostBuffer() {
    if (data_) (void)hipHostFree(data_);
  }

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  T* data() const { return data_; }
  T& operator[](std::size_t index) const { return data_[index]; }

 private:
  T* data_ = nullptr;
};

constexpr unsigned threads_per_block = 256;

std::size_t cell_count(int nx, int ny, int nz) {
  constexpr std::size_t max_cells =
      std::numeric_limits<std::uint32_t>::max() / threads_per_block * threads_per_block;
  const std::size_t x = nx, y = ny, z = nz;
  if (x > max_cells / y || x * y > max_cells / z)
    throw std::invalid_argument("Grid exceeds the HIP launch limit");
  return x * y * z;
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
               " [--steps N] [--every N] [--u U] [--re RE]"
               " [--smagorinsky CS] [--canopy 0|1] [--canopy-gap G]"
               " [--canopy-radius R] [--force-every N] [--progress-every N] [--obj FILE] [--out DIRECTORY]\n"
               "Canopy defaults to 0; gap and radius are in body radii (defaults 4.0 and 1.6); "
               "force output defaults to every 10 steps.\n"
               "Native ROCm D3Q19 LBM around a GENERIC ogive/cylinder/boattail solid, +Z flow.\n";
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
__host__ __device__ inline std::size_t idx(int x,int y,int z,int nx,int ny) {
  return (static_cast<std::size_t>(z)*ny + y)*nx + x;
}

// ---------------------------------------------------------------------------
// LBM primitives
// ---------------------------------------------------------------------------

// Explicit opposite pairs keep the stencil offsets fixed at -O0.
template<bool Relax>
__device__ __forceinline__ void update_pair(double* f, double projection, double weight,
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
__device__ __forceinline__ void update_populations(double* f, double rho, double ux,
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

__device__ __forceinline__ void equilibria(double* eq, double rho, double ux,
                                           double uy, double uz) {
  update_populations<false>(eq,rho,ux,uy,uz);
}

__device__ __forceinline__ void bgk_relax(double* f, double rho, double ux,
                                          double uy, double uz, double omega) {
  update_populations<true>(f,rho,ux,uy,uz,omega);
}

// Device-callable numerical primitives; the per-cell formulas are unchanged.
__device__ __forceinline__ bool compute_moments(const double* f, Macros& m) {
  const double rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                  +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  const double mx=f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14];
  const double my=f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18];
  const double mz=f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18];
  if (!isfinite(rho) || !(rho>0.0)) return false;
  m={rho,mx/rho,my/rho,mz/rho};
  return isfinite(m.ux) && isfinite(m.uy) && isfinite(m.uz);
}

__device__ __forceinline__ bool read_moments(const Populations& f, Index i, Macros& m) {
  double local[Q];
  #pragma unroll
  for(int q=0;q<Q;++q) local[q]=f(i,q);
  return compute_moments(local,m);
}

__device__ __forceinline__ double smagorinsky_tau(const Stencil& s, const double* fi,
                                             const Macros& m,double tau0,double cs) {
  double eq[Q];
  equilibria(eq,m.rho,m.ux,m.uy,m.uz);
  double pxx=0,pyy=0,pzz=0,pxy=0,pxz=0,pyz=0;
  #pragma unroll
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
__device__ __forceinline__ void coordinates(Index i,int nx,int ny,int& x,int& y,int& z) {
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

enum Field { Ux, Uy, Uz, Density, Vorticity, FieldCount };

struct StepResult {
  double fx, fy, fz;
  int invalid;
};

struct FlowStats { double minrho, maxrho, maxu; };

__device__ __forceinline__ Index cell_thread() {
  return static_cast<Index>(hipBlockIdx_x) * hipBlockDim_x + hipThreadIdx_x;
}

// Each work item owns one cell. Adjacent work items access the same direction.
__global__ void initialize(Populations current, Populations next, double inlet_speed) {
  const Index i = cell_thread();
  if (i >= current.n) return;

  double equilibrium[Q];
  equilibria(equilibrium, 1.0, 0.0, 0.0, inlet_speed);
  #pragma unroll
  for (int q = 0; q < Q; ++q)
    current(i,q) = next(i,q) = equilibrium[q];
}

__device__ __forceinline__ int wrap_one(int value, int extent) {
  if (value < 0) return value + extent;
  if (value >= extent) return value - extent;
  return value;
}

// Fuse local BGK collision with push streaming. Each fluid source cell computes
// its post-collision populations once, then writes each population to its unique
// destination. If that destination is solid, the population is reflected into
// the opposite direction at the source cell (halfway bounce-back).
//
// Compared with a separate collide + pull-stream pair, this avoids writing the
// post-collision lattice to global memory and reading it back in a second pass.
// Boundary planes are reconstructed by the following kernel, so fluid writes
// whose destination is on z=0 or z=nz-1 are intentionally omitted.
__global__ void collide_stream_push(Populations current, Populations next,
                                    const std::uint8_t* solid,
                                    int nx, int ny, int nz, Stencil stencil,
                                    double tau, double cs, StepResult* result) {
  const Index i = cell_thread();
  if (i >= current.n || solid[i]) return;

  double populations[Q];
  #pragma unroll
  for (int q = 0; q < Q; ++q) populations[q] = current(i,q);

  Macros state;
  if (!compute_moments(populations, state)) {
    atomicExch(&result->invalid, 1);
    return;
  }
  const double local_tau = cs > 0
      ? smagorinsky_tau(stencil, populations, state, tau, cs)
      : tau;
  if (!isfinite(local_tau) || local_tau <= 0) {
    atomicExch(&result->invalid, 1);
    return;
  }
  bgk_relax(populations, state.rho, state.ux, state.uy, state.uz,
            1.0 / local_tau);

  int x, y, z;
  coordinates(i, nx, ny, x, y, z);

  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int dx = wrap_one(x + stencil.cx[q], nx);
    const int dy = wrap_one(y + stencil.cy[q], ny);
    const int dz = z + stencil.cz[q];
    if (dz < 0 || dz >= nz) continue;

    const Index destination = idx(dx, dy, dz, nx, ny);
    if (solid[destination]) {
      // The old pull-stream path only updates interior target cells.
      if (z > 0 && z < nz - 1) {
        const int reflected = stencil.opposite[q];
        next(i, reflected) = populations[q];
        if (stencil.cx[q] != 0)
          atomicAdd(&result->fx, 2.0 * populations[q] * stencil.cx[q]);
        if (stencil.cy[q] != 0)
          atomicAdd(&result->fy, 2.0 * populations[q] * stencil.cy[q]);
        if (stencil.cz[q] != 0)
          atomicAdd(&result->fz, 2.0 * populations[q] * stencil.cz[q]);
      }
    } else if (dz > 0 && dz < nz - 1) {
      // Each (destination cell, direction) pair has exactly one source writer.
      next(destination, q) = populations[q];
    }
  }
}

__global__ void reconstruct_boundaries(Populations next, Index plane, int nz, double inlet_speed,
                                        StepResult* result) {
  const Index j = cell_thread();
  if (j >= 2 * plane) return;

  const bool inlet = j < plane;
  const Index xy = inlet ? j : j - plane;
  const Index dest = inlet ? xy : xy + (nz - 1) * plane;
  const Index adjacent = inlet ? xy + plane : xy + (nz - 2) * plane;
  Macros state;
  if (!read_moments(next, adjacent, state)) {
    atomicExch(&result->invalid, 1);
    return;
  }

  double imposed_eq[Q], adjacent_eq[Q];
  if (inlet) equilibria(imposed_eq, state.rho, 0.0, 0.0, inlet_speed);
  else equilibria(imposed_eq, 1.0, state.ux, state.uy, state.uz);
  equilibria(adjacent_eq, state.rho, state.ux, state.uy, state.uz);
  #pragma unroll
  for (int q = 0; q < Q; ++q)
    next(dest,q) = imposed_eq[q] + next(adjacent,q) - adjacent_eq[q];
}

__global__ void extract_fields(Populations current, const std::uint8_t* solid,
                                float* fields, StepResult* result) {
  const Index i = cell_thread();
  const Index n = current.n;
  if (i >= n) return;

  Macros state{1.0, 0.0, 0.0, 0.0};
  if (!solid[i] && !read_moments(current, i, state))
    atomicExch(&result->invalid, 1);
  fields[Ux * n + i] = state.ux;
  fields[Uy * n + i] = state.uy;
  fields[Uz * n + i] = state.uz;
  fields[Density * n + i] = state.rho;
  fields[Vorticity * n + i] = 0;
}

__global__ void compute_vorticity(float* fields, const std::uint8_t* solid, Index n,
                                   int nx, int ny, int nz) {
  const Index i = cell_thread();
  if (i >= n || solid[i]) return;

  int x, y, z;
  coordinates(i, nx, ny, x, y, z);
  const auto xm = idx(wrap_one(x - 1, nx), y, z, nx, ny);
  const auto xp = idx(wrap_one(x + 1, nx), y, z, nx, ny);
  const auto ym = idx(x, wrap_one(y - 1, ny), z, nx, ny);
  const auto yp = idx(x, wrap_one(y + 1, ny), z, nx, ny);
  const auto zm = idx(x, y, z == 0 ? z : z - 1, nx, ny);
  const auto zp = idx(x, y, z == nz - 1 ? z : z + 1, nx, ny);
  const double dz = (z == 0 || z == nz - 1) ? 1.0 : 2.0;
  const float* ux = fields + Ux * n;
  const float* uy = fields + Uy * n;
  const float* uz = fields + Uz * n;
  const double wx = (uz[yp] - uz[ym]) / 2 - (uy[zp] - uy[zm]) / dz;
  const double wy = (ux[zp] - ux[zm]) / dz - (uz[xp] - uz[xm]) / 2;
  const double wz = (uy[xp] - uy[xm]) / 2 - (ux[yp] - ux[ym]) / 2;
  fields[Vorticity * n + i] = sqrt(wx * wx + wy * wy + wz * wz);
}

dim3 grid_for(Index cells) {
  return dim3(static_cast<unsigned>((cells + threads_per_block - 1) / threads_per_block));
}

class Solver {
 public:
  explicit Solver(Config c) : cfg_(std::move(c)),
      n_(cell_count(cfg_.nx, cfg_.ny, cfg_.nz)),
      solid_(n_, 0), solid_device_(n_), current_storage_(n_ * Q), next_storage_(n_ * Q),
      result_(1), host_step_results_(static_cast<std::size_t>(cfg_.steps)),
      current_{current_storage_.data(), static_cast<Index>(n_)},
      next_{next_storage_.data(), static_cast<Index>(n_)} {
    const auto mesh=cfg_.obj.empty() ? std::optional<lbm_host::ObjGeometry>{}
        : lbm_host::ObjGeometry::load(cfg_.obj,cfg_.nx,cfg_.ny,cfg_.nz);
    configure_physics(mesh ? mesh->radius() : std::min(cfg_.nx,cfg_.ny)/8.5);
    if (mesh) {
      const auto count=mesh->voxelize(solid_.data(),cfg_.nx,cfg_.ny,cfg_.nz);
      if (!count) throw std::runtime_error("No solid cells in OBJ geometry");
    } else {
      configure_body_profile();
      configure_canopy();
      configure_rear_plates();
      voxelize_geometry();
    }
    check_hip(hipMemcpy(solid_device_.data(), solid_.data(), n_, hipMemcpyHostToDevice),
              "upload solid mask");
    initialize_populations();
  }

  void run() {
    std::filesystem::create_directories(cfg_.out);
    const auto force_path=std::filesystem::path(cfg_.out)/"forces.csv";
    std::ofstream forces(force_path);
    if (!forces) throw std::runtime_error("Cannot write " + force_path.string());
    forces << "step,Fx,Fy,Fz,Cd\n" << std::setprecision(17);
    print_banner();
    write_vtk(0);
    using Clock=std::chrono::steady_clock;
    Clock::duration solver_time{};
    int completed_in_batch = 0;
    auto batch_start = Clock::now();
    for (int completed=0;completed<cfg_.steps;++completed) {
      const int t=completed+1;
      time_step(completed);

      // Force/status data is copied asynchronously into pinned host memory.
      // Synchronize at the force-output cadence (or before a snapshot), rather
      // than blocking the GPU after every single time step.
      const bool flush_batch = (t % cfg_.force_every == 0) ||
                               (t % cfg_.every == 0) ||
                               (t == cfg_.steps);
      if (flush_batch) {
        check_hip(hipStreamSynchronize(nullptr), "complete time-step batch");
        solver_time += Clock::now() - batch_start;

        for (int step=completed_in_batch+1; step<=t; ++step) {
          const StepResult& totals = host_step_results_[static_cast<std::size_t>(step-1)];
          if (totals.invalid)
            throw std::runtime_error("Invalid flow state during time step " +
                                     std::to_string(step));
          fx_ = totals.fx;
          fy_ = totals.fy;
          fz_ = totals.fz;
          accumulate_mean_cd(step);
          if (step % cfg_.force_every == 0 || step == cfg_.steps)
            write_force_row(forces, step);
          if (cfg_.progress_every > 0 && step % cfg_.progress_every == 0)
            std::cout << "Done " << step << " steps" << std::endl;
        }
        completed_in_batch = t;
        batch_start = Clock::now();
      }

      if (t%cfg_.every==0 || t==cfg_.steps) {
        write_vtk(t);
      }
    }
    if (!forces) throw std::runtime_error("Error writing " + force_path.string());
    std::cout << "Mean Cd over last 25% of steps: " << std::setprecision(10)
              << cd_sum_/cd_count_ << '\n';
    std::cout << "Time stepping: " << std::setprecision(9)
              << std::chrono::duration<double>(solver_time).count() << " s\n";
  }

 private:
  Config cfg_;
  std::size_t n_;
  std::vector<std::uint8_t> solid_;
  DeviceBuffer<std::uint8_t> solid_device_;
  DeviceBuffer<double> current_storage_, next_storage_;
  DeviceBuffer<StepResult> result_;
  PinnedHostBuffer<StepResult> host_step_results_;
  Populations current_, next_;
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
    for(int z=0;z<cfg_.nz;++z) {
      const double r=profile_.radius_at(static_cast<double>(z));
      for(int y=0;y<cfg_.ny;++y) {
        auto* row=solid_.data()+idx(0,y,z,cfg_.nx,cfg_.ny);
        const double dy=y-yc_;
        solid_count+=lbm_host::voxelize_row(row,cfg_.nx,xc_,dy,r,[&](int x) {
          return plates_.inside(x-xc_,dy,z) || (cfg_.canopy && canopy_.inside(x,y,z));
        });
      }
    }
    if (!solid_count) throw std::runtime_error("No solid cells in geometry");
  }

  void initialize_populations() {
    hipLaunchKernelGGL(initialize, grid_for(n_), dim3(threads_per_block), 0, nullptr,
                       current_, next_, cfg_.u_in);
    check_hip(hipGetLastError(), "launch initialization");
    check_hip(hipDeviceSynchronize(), "initialize populations");
  }

  void time_step(int result_index) {
    auto* result = result_.data();
    const auto* solid = solid_device_.data();
    const Index plane = static_cast<Index>(cfg_.nx) * cfg_.ny;
    const dim3 block(threads_per_block);
    check_hip(hipMemsetAsync(result, 0, sizeof(StepResult), nullptr), "reset step result");

    hipLaunchKernelGGL(collide_stream_push, grid_for(n_), block, 0, nullptr,
                       current_, next_, solid, cfg_.nx, cfg_.ny, cfg_.nz,
                       lattice, tau_, cfg_.smagorinsky, result);
    check_hip(hipGetLastError(), "launch fused collision/streaming");
    hipLaunchKernelGGL(reconstruct_boundaries, grid_for(2 * plane), block, 0, nullptr,
                       next_, plane, cfg_.nz, cfg_.u_in, result);
    check_hip(hipGetLastError(), "launch open boundary reconstruction");

    check_hip(hipMemcpyAsync(host_step_results_.data() + result_index, result,
                             sizeof(StepResult), hipMemcpyDeviceToHost, nullptr),
              "queue step-result download");
    std::swap(current_, next_);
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
    std::cout << "Native ROCm D3Q19 BGK, grid " << cfg_.nx << 'x' << cfg_.ny << 'x' << cfg_.nz
              << ", generic ogive body radius=" << radius_
              << ", U=" << cfg_.u_in << ", Re=" << cfg_.reynolds
              << ", nu=" << viscosity_ << ", tau=" << tau_
              << ", Cs=" << cfg_.smagorinsky << "\n";
  }

  void report(int t, const float* ux, const float* uy, const float* uz, const float* rho) const {
    FlowStats s{std::numeric_limits<double>::max(), 0, 0};
    for (std::size_t i = 0; i < n_; ++i) {
      if (solid_[i]) continue;
      const double x = ux[i], y = uy[i], z = uz[i];
      s.minrho = std::min(s.minrho, static_cast<double>(rho[i]));
      s.maxrho = std::max(s.maxrho, static_cast<double>(rho[i]));
      s.maxu = std::max(s.maxu, std::sqrt(x*x + y*y + z*z));
    }
    if (s.minrho<0.3 || s.maxrho>2.0 || s.maxu>0.35)
      throw std::runtime_error("Flow became unstable; reduce U/Re or refine grid");
    std::cout << "step " << std::setw(6) << t << " | rho ["
              << std::fixed << std::setprecision(5)
              << s.minrho << ", " << s.maxrho << "] | max |u|=" << s.maxu
              << " | Fx=" << fx_ << " Fy=" << fy_ << " Fz=" << fz_
              << " Cd=" << cd() << '\n';
  }

  // ======================= OUTPUT ========================================

  std::vector<float> gather_fields() const {
    DeviceBuffer<float> device_fields(n_ * FieldCount);
    auto* result = result_.data();
    const dim3 grid = grid_for(n_), block(threads_per_block);
    check_hip(hipMemsetAsync(result, 0, sizeof(StepResult), nullptr), "reset field status");
    hipLaunchKernelGGL(extract_fields, grid, block, 0, nullptr,
                       current_, solid_device_.data(), device_fields.data(), result);
    check_hip(hipGetLastError(), "launch field extraction");
    hipLaunchKernelGGL(compute_vorticity, grid, block, 0, nullptr,
                       device_fields.data(), solid_device_.data(), n_, cfg_.nx, cfg_.ny, cfg_.nz);
    check_hip(hipGetLastError(), "launch vorticity");

    StepResult status;
    check_hip(hipMemcpy(&status, result, sizeof(status), hipMemcpyDeviceToHost), "read field status");
    if (status.invalid) throw std::runtime_error("Invalid flow state during field gathering");

    std::vector<float> host_fields(n_ * FieldCount);
    check_hip(hipMemcpy(host_fields.data(), device_fields.data(),
                       host_fields.size() * sizeof(float), hipMemcpyDeviceToHost), "download fields");
    return host_fields;
  }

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
  LBM_HOT void write_vti(int t, const float* ux, const float* uy, const float* uz,
                         const float* rho, const float* vorticity) const {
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
      write_float(out,ux[i]); write_float(out,uy[i]); write_float(out,uz[i]);
    }
    little_endian(out,scalar_bytes,8);
    lbm_host::write_speed(out,ux,uy,uz,n_);
    little_endian(out,scalar_bytes,8);
    for (std::size_t i = 0; i < n_; ++i) write_float(out, rho[i]);
    little_endian(out,scalar_bytes,8);
    for (std::size_t i = 0; i < n_; ++i) write_float(out, vorticity[i]);
    little_endian(out,count,8);
    out.write(reinterpret_cast<const char*>(solid_.data()),
              static_cast<std::streamsize>(solid_.size()));
    out << "</AppendedData>\n</VTKFile>\n";
    if(!out) throw std::runtime_error("Error writing " + filename.string());
    std::cout << "wrote " << filename.string() << '\n';
  }

  void write_vtk(int t) const {
    const auto fields = gather_fields();
    const auto* ux = fields.data() + Ux * n_;
    const auto* uy = fields.data() + Uy * n_;
    const auto* uz = fields.data() + Uz * n_;
    const auto* rho = fields.data() + Density * n_;
    if (t != 0) report(t, ux, uy, uz, rho);
    write_vti(t, ux, uy, uz, rho, fields.data() + Vorticity * n_);
  }
};
} // namespace

int main(int argc,char** argv) {
  try {
    for(int k=1;k<argc;++k) {
      const std::string arg=argv[k];
      if(arg=="--help" || arg=="-h") { usage(argv[0]); return EXIT_SUCCESS; }
    }
    Solver(parse_args(argc,argv)).run();
  }
  catch(const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n'; return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
