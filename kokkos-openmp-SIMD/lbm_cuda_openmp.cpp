// Modified for the -SIMD variant of andrei-darlau/lattice-boltzmann.
// Kokkos D3Q19 LBM: paired collision, one cell per streaming work item.
// Collision in place, pull streaming into a second full-domain View,
// then non-equilibrium extrapolation at the open boundaries.
// CUDA or HIP executes the Kokkos numerical kernels; OpenMP handles host-side
// geometry setup, host copies, and VTK byte-buffer preparation.
// File writes remain ordered and single-threaded.
// Population storage is direction-major (LayoutLeft, cell index contiguous).
// Build with Kokkos 4.x or newer, with CUDA or HIP and OpenMP enabled.

#include "../common/obj_geometry.hpp"
#include "../common/host_fields.hpp"
#include "../common/collision_bgk.hpp"
#include <optional>
#include <Kokkos_MathematicalFunctions.hpp>
#include <omp.h>

#if (!defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)) || !defined(KOKKOS_ENABLE_OPENMP)
#error "Build Kokkos with CUDA or HIP and OpenMP enabled."
#endif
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
// Explicit GPU selection prevents accidental CPU execution of the solver.
#if defined(KOKKOS_ENABLE_HIP)
using Exec = Kokkos::HIP;
#else
using Exec = Kokkos::Cuda;
#endif
using Memory = Exec::memory_space;
using Index = std::int64_t;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<Index>>;
using Populations = Kokkos::View<double**, Kokkos::LayoutLeft, Memory>;
using Mask = Kokkos::View<std::uint8_t*, Memory>;
using DeviceFields = Kokkos::View<float**, Kokkos::LayoutLeft, Memory>;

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
               "Kokkos D3Q19 LBM around a GENERIC ogive/cylinder/boattail solid, +Z flow.\n";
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
KOKKOS_INLINE_FUNCTION std::size_t idx(int x,int y,int z,int nx,int ny) {
  return (static_cast<std::size_t>(z)*ny + y)*nx + x;
}

// ---------------------------------------------------------------------------
// LBM primitives
// ---------------------------------------------------------------------------

// Device-callable numerical primitives; the per-cell formulas are unchanged.
KOKKOS_INLINE_FUNCTION bool compute_moments(const Stencil&, const double* f,
                                          Macros& m) {
  const double rho=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8]+f[9]
                  +f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
  const double mx=f[1]-f[2]+f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14];
  const double my=f[3]-f[4]+f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18];
  const double mz=f[5]-f[6]+f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18];
  if (!Kokkos::isfinite(rho) || !(rho>0.0)) return false;
  m={rho,mx/rho,my/rho,mz/rho};
  return Kokkos::isfinite(m.ux) && Kokkos::isfinite(m.uy) && Kokkos::isfinite(m.uz);
}

KOKKOS_INLINE_FUNCTION bool read_moments(const Stencil& s, const Populations& f,
                                       Index i, Macros& m) {
  double local[Q];
  for(int q=0;q<Q;++q) local[q]=f(i,q);
  return compute_moments(s,local,m);
}

KOKKOS_INLINE_FUNCTION double smagorinsky_tau(const Stencil& s, const double* fi,
                                             const Macros& m,double tau0,double cs) {
  double eq[Q];
  lbm_kokkos::equilibria(eq,m.rho,m.ux,m.uy,m.uz);
  double pxx=0,pyy=0,pzz=0,pxy=0,pxz=0,pyz=0;
  for(int q=0;q<Q;++q) {
    const double neq=fi[q]-eq[q];
    pxx+=s.cx[q]*s.cx[q]*neq; pyy+=s.cy[q]*s.cy[q]*neq;
    pzz+=s.cz[q]*s.cz[q]*neq; pxy+=s.cx[q]*s.cy[q]*neq;
    pxz+=s.cx[q]*s.cz[q]*neq; pyz+=s.cy[q]*s.cz[q]*neq;
  }
  const double norm=Kokkos::sqrt(pxx*pxx+pyy*pyy+pzz*pzz+
                                2*(pxy*pxy+pxz*pxz+pyz*pyz));
  const double cs2=cs*cs;
  return 0.5*(tau0+Kokkos::sqrt(tau0*tau0+36.0/Kokkos::sqrt(2.0)*cs2*norm/m.rho));
}

// Translate a flattened index into Cartesian coordinates.
KOKKOS_INLINE_FUNCTION void coordinates(Index i,int nx,int ny,int& x,int& y,int& z) {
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

#define LBM_PAIR_INLINE KOKKOS_FORCEINLINE_FUNCTION
LBM_PAIR_INLINE bool relax_lane(double* f, const Stencil& s, double tau, double cs, double omega) {
  Macros m;
  if (!compute_moments(s,f,m)) return false;
  const double local=cs>0 ? smagorinsky_tau(s,f,m,tau,cs) : tau;
  if (!Kokkos::isfinite(local) || local<=0) return false;
  lbm_kokkos::bgk_relax(f,m.rho,m.ux,m.uy,m.uz,cs>0 ? 1.0/local : omega);
  return true;
}
#include "../common/collision_pair.hpp"

class Solver {
 public:
  explicit Solver(Config c) : cfg_(std::move(c)),
      n_(static_cast<std::size_t>(cfg_.nx)*cfg_.ny*cfg_.nz),
      solid_(n_,0) {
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
    solid_device_=Mask(Kokkos::view_alloc(Kokkos::WithoutInitializing,"solid"),n_);
    auto mask_host=Kokkos::create_mirror_view(solid_device_);
    // OpenMP: copy independent bytes to host staging memory.
    auto* mask_data=mask_host.data();
    #pragma omp parallel for schedule(static)
    for (Index i=0; i<static_cast<Index>(n_); ++i)
      mask_data[i]=solid_[i];
    Kokkos::deep_copy(solid_device_,mask_host);
    f_=Populations(Kokkos::view_alloc(Kokkos::WithoutInitializing,"populations_a"),n_,Q);
    next_=Populations(Kokkos::view_alloc(Kokkos::WithoutInitializing,"populations_b"),n_,Q);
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
    for (int completed=0;completed<cfg_.steps;++completed) {
      const int t=completed+1;
      const auto start=Clock::now();
      time_step();
      solver_time+=Clock::now()-start;
      accumulate_mean_cd(t);
      if (t%cfg_.force_every==0 || t==cfg_.steps) write_force_row(forces,t);
      if (cfg_.progress_every>0 && t%cfg_.progress_every==0)
        std::cout << "Done " << t << " steps" << std::endl;
      if (t%cfg_.every==0 || t==cfg_.steps) {
        report(t);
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
  Mask solid_device_;
  Populations f_, next_;
  Kokkos::View<int,Memory> invalid_{"invalid"};
  Kokkos::View<double[3],Memory> force_{"force"};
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
    // OpenMP: each thread owns disjoint Z planes; reduction avoids a race.
    #pragma omp parallel for schedule(static) reduction(+:solid_count)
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

 public:
  // NVCC requires the enclosing methods of extended device lambdas to be public.
  // Initial values for all cells in both buffers, including solid cells.
  void initialize_populations() {
    const auto f=f_, next=next_;
    double initial[Q];
    lbm_kokkos::equilibria(initial,1.0,0.0,0.0,cfg_.u_in);
    Kokkos::parallel_for("LBM::initialize",Policy(0,n_),KOKKOS_LAMBDA(Index i) {
      for(int q=0;q<Q;++q) {
        f(i,q)=initial[q]; next(i,q)=initial[q];
      }
    });
    Exec().fence("LBM initialization complete");
  }

  // ======================= TIME STEP =====================================
  // Each scalar reduction completes before returning its host result.
  // Thus collision completes before streaming, and streaming before BCs.
  void time_step() {
    Kokkos::deep_copy(invalid_,0);
    Kokkos::deep_copy(force_,0.0);
    collide();
    stream();
    set_open_boundaries();
    const auto host_invalid=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),invalid_);
    const auto host_force=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),force_);
    if(host_invalid()) throw std::runtime_error("Invalid flow state during collision or open boundaries");
    fx_=host_force(0); fy_=host_force(1); fz_=host_force(2);
    std::swap(f_,next_); // O(1): swap View handles, not population data
  }

  void collide() {
    const Index begin=0, end=n_;
    const Index pitch=f_.stride(1);
    auto* data=f_.data();
    const auto* mask=solid_device_.data();
    auto* flag=invalid_.data();
    const auto s=lattice;
    const double tau=tau_, cs=cfg_.smagorinsky, omega=1.0/tau_;
    Kokkos::parallel_for("LBM::collision_pair",Policy(0,(end-begin+1)/2),
      KOKKOS_LAMBDA(Index pair) {
        if (!collide_pair(data,pitch,mask,begin+2*pair,end,s,tau,cs,omega))
          Kokkos::atomic_store(flag,1);
      });
  }

  // Pull from the read-only post-collision buffer. All work items write
  // distinct destinations in next_. Only cells with momentum exchange update the force.
  void stream() {
    const int nx=cfg_.nx,ny=cfg_.ny,nz=cfg_.nz;
    const Index plane=static_cast<Index>(nx)*ny;
    const auto f=f_, next=next_; const auto mask=solid_device_; const auto s=lattice;
    const auto force=force_;
    Kokkos::parallel_for("LBM::stream_bounce_back",Policy(plane,plane*(nz-1)),
      KOKKOS_LAMBDA(Index i) {
        if(mask(i)) return;
        int x,y,z; coordinates(i,nx,ny,x,y,z);
        double lx=0,ly=0,lz=0;
        for(int q=0;q<Q;++q) {
          int sx=x-s.cx[q],sy=y-s.cy[q];
          if(sx<0) sx+=nx; else if(sx>=nx) sx-=nx;
          if(sy<0) sy+=ny; else if(sy>=ny) sy-=ny;
          const auto source=idx(sx,sy,z-s.cz[q],nx,ny);
          if(mask(source)) {
            const int oq=s.opposite[q];
            const double reflected=f(i,oq);
            next(i,q)=reflected;
            lx+=2*reflected*s.cx[oq];
            ly+=2*reflected*s.cy[oq];
            lz+=2*reflected*s.cz[oq];
          } else {
            next(i,q)=f(source,q);
          }
        }
        if(lx!=0) Kokkos::atomic_add(&force(0),lx);
        if(ly!=0) Kokkos::atomic_add(&force(1),ly);
        if(lz!=0) Kokkos::atomic_add(&force(2),lz);
      });
  }

  // Both independent open faces are updated from already-streamed interior
  // values. Each work item handles one boundary cell; no cross-thread writes.
  void set_open_boundaries() {
    const Index plane=static_cast<Index>(cfg_.nx)*cfg_.ny;
    const int nz=cfg_.nz; const double u=cfg_.u_in;
    const auto next=next_; const auto s=lattice;
    const auto invalid=invalid_;
    Kokkos::parallel_for("LBM::open_boundaries",Policy(0,2*plane),
      KOKKOS_LAMBDA(Index j) {
        const bool inlet=j<plane;
        const Index xy=inlet?j:j-plane;
        const Index dest=inlet?xy:xy+(nz-1)*plane;
        const Index adj=inlet?xy+plane:xy+(nz-2)*plane;
        Macros a;
        if(!read_moments(s,next,adj,a)) { Kokkos::atomic_store(&invalid(),1); return; }
        double imposed[Q], adjacent[Q];
        if (inlet) lbm_kokkos::equilibria(imposed,a.rho,0.0,0.0,u);
        else lbm_kokkos::equilibria(imposed,1.0,a.ux,a.uy,a.uz);
        lbm_kokkos::equilibria(adjacent,a.rho,a.ux,a.uy,a.uz);
        for(int q=0;q<Q;++q) next(dest,q)=imposed[q]+next(adj,q)-adjacent[q];
      });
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
    std::cout << "Kokkos D3Q19 BGK (" << Exec::name() << "+OpenMP), grid " << cfg_.nx << 'x' << cfg_.ny << 'x' << cfg_.nz
              << ", generic ogive body radius=" << radius_
              << ", U=" << cfg_.u_in << ", Re=" << cfg_.reynolds
              << ", nu=" << viscosity_ << ", tau=" << tau_
              << ", Cs=" << cfg_.smagorinsky << "\n";
    int host_threads=1;
    #pragma omp parallel
    {
      #pragma omp single
      host_threads=omp_get_num_threads();
    }
    std::cout << "OpenMP host threads: " << host_threads << '\n';
  }

  // Reduce min/max density, maximum speed and invalid count in one pass.
  FlowStats scan_flow_stats() const {
    const auto f=f_; const auto mask=solid_device_; const auto s=lattice;
    double lo=0,hi=0,maxu=0; Index invalid=0;
    Kokkos::parallel_reduce("LBM::flow_stats",Policy(0,n_),
      KOKKOS_LAMBDA(Index i,double& l,double& h,double& v,Index& bad) {
        if(mask(i)) return;
        Macros m;
        if(!read_moments(s,f,i,m)) { ++bad; return; }
        const double speed=Kokkos::sqrt(m.ux*m.ux+m.uy*m.uy+m.uz*m.uz);
        if(m.rho<l) l=m.rho;
        if(m.rho>h) h=m.rho;
        if(speed>v) v=speed;
      },Kokkos::Min<double>(lo),Kokkos::Max<double>(hi),Kokkos::Max<double>(maxu),
        Kokkos::Sum<Index>(invalid));
    if(invalid) throw std::runtime_error("Invalid flow state during diagnostics");
    return {lo,hi,maxu};
  }

  void report(int t) const {
    const FlowStats s=scan_flow_stats();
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
    const auto f=f_; const auto mask=solid_device_; const auto s=lattice;
    DeviceFields fields(Kokkos::view_alloc(Kokkos::WithoutInitializing,"vtk_fields"),n_,5);
    Index invalid=0;
    Kokkos::parallel_reduce("LBM::gather_fields",Policy(0,n_),
      KOKKOS_LAMBDA(Index i,Index& bad) {
        if(mask(i)) {
          fields(i,0)=fields(i,1)=fields(i,2)=fields(i,4)=0.0f;
          fields(i,3)=1.0f;
          return;
        }
        Macros m;
        if(!read_moments(s,f,i,m)) { ++bad; return; }
        fields(i,0)=static_cast<float>(m.ux);
        fields(i,1)=static_cast<float>(m.uy);
        fields(i,2)=static_cast<float>(m.uz);
        fields(i,3)=static_cast<float>(m.rho);
        fields(i,4)=0.0f;
      },Kokkos::Sum<Index>(invalid));
    if(invalid) throw std::runtime_error("Invalid flow state during field gathering");
    compute_vorticity(fields);
    Exec().fence("LBM fields ready for host output");
    const auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),fields);
    F.ux.resize(n_); F.uy.resize(n_); F.uz.resize(n_); F.rho.resize(n_); F.wmag.resize(n_);
    // OpenMP: the mirror copy is complete; each worker writes its own indices.
    #pragma omp parallel for schedule(static)
    for(Index i=0;i<static_cast<Index>(n_);++i) {
      F.ux[i]=host(i,0); F.uy[i]=host(i,1); F.uz[i]=host(i,2);
      F.rho[i]=host(i,3); F.wmag[i]=host(i,4);
    }
  }

  // Curl from the already-gathered float velocity field, as in the serial code.
  void compute_vorticity(DeviceFields fields) const {
    const int nx=cfg_.nx,ny=cfg_.ny,nz=cfg_.nz;
    const auto mask=solid_device_;
    Kokkos::parallel_for("LBM::vorticity",Policy(0,n_),KOKKOS_LAMBDA(Index i) {
      if(mask(i)) return;
      int x,y,z; coordinates(i,nx,ny,x,y,z);
      const auto xm=idx(x==0?nx-1:x-1,y,z,nx,ny);
      const auto xp=idx(x==nx-1?0:x+1,y,z,nx,ny);
      const auto ym=idx(x,y==0?ny-1:y-1,z,nx,ny);
      const auto yp=idx(x,y==ny-1?0:y+1,z,nx,ny);
      const auto zm=idx(x,y,z==0?0:z-1,nx,ny);
      const auto zp=idx(x,y,z==nz-1?nz-1:z+1,nx,ny);
      const double dz=(z==0 || z==nz-1)?1.0:2.0;
      const double wx=(fields(yp,2)-fields(ym,2))/2-(fields(zp,1)-fields(zm,1))/dz;
      const double wy=(fields(zp,0)-fields(zm,0))/dz-(fields(xp,2)-fields(xm,2))/2;
      const double wz=(fields(xp,1)-fields(xm,1))/2-(fields(yp,0)-fields(ym,0))/2;
      fields(i,4)=static_cast<float>(Kokkos::sqrt(wx*wx+wy*wy+wz*wz));
    });
  }

 private:
  // VTK XML appended data uses explicitly little-endian byte counts and values.
  static void little_endian(std::ostream& out, std::uint64_t value, int bytes) {
    for (int i=0; i<bytes; ++i)
      out.put(static_cast<char>((value >> (8*i)) & 0xff));
  }
  // Encode float payloads in bounded host chunks. Threads write disjoint
  // 4-byte slots; only the calling thread writes to the stream, in order.
  template<class ValueAt>
  static void write_float_block(std::ostream& out, std::size_t count,
                                const ValueAt& value_at) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,
                  "VTK Float32 requires IEEE 754 float");
    constexpr std::size_t chunk_values=1u<<20;
    std::vector<unsigned char> bytes(4*std::min(count,chunk_values));
    for (std::size_t base=0; base<count;) {
      const std::size_t length=std::min(chunk_values,count-base);
      #pragma omp parallel for schedule(static)
      for (Index j=0; j<static_cast<Index>(length); ++j) {
        const float value=value_at(base+static_cast<std::size_t>(j));
        std::uint32_t bits;
        std::memcpy(&bits,&value,sizeof(bits));
        for (int b=0;b<4;++b)
          bytes[4*static_cast<std::size_t>(j)+b]=
              static_cast<unsigned char>((bits>>(8*b))&0xffu);
      }
      // Implicit OpenMP barrier completes encoding before this serial write.
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(4*length));
      if(!out) throw std::runtime_error("Error writing VTK float block");
      base+=length;
    }
  }

  // Serialise the gathered fields as a binary .vti ImageData file.
  LBM_HOT void write_vti(int t,const Fields& F) const {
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
    write_float_block(out,3*n_,[&F](std::size_t j) -> float {
      const std::size_t i=j/3;
      switch(j%3) {
        case 0: return F.ux[i];
        case 1: return F.uy[i];
        default: return F.uz[i];
      }
    });
    little_endian(out,scalar_bytes,8);
    lbm_host::write_speed<true>(out,F.ux.data(),F.uy.data(),F.uz.data(),n_);
    little_endian(out,scalar_bytes,8);
    write_float_block(out,n_,[&F](std::size_t i) -> float { return F.rho[i]; });
    little_endian(out,scalar_bytes,8);
    write_float_block(out,n_,[&F](std::size_t i) -> float { return F.wmag[i]; });
    little_endian(out,count,8);
    out.write(reinterpret_cast<const char*>(solid_.data()),
              static_cast<std::streamsize>(solid_.size()));
    out << "</AppendedData>\n</VTKFile>\n";
    if(!out) throw std::runtime_error("Error writing " + filename.string());
    std::cout << "wrote " << filename.string() << '\n';
  }

  void write_vtk(int t) const {
    Fields F;
    gather_fields(F);
    write_vti(t,F);
  }
};
} // namespace

int main(int argc,char** argv) {
  try {
    Kokkos::ScopeGuard guard(argc,argv);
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
