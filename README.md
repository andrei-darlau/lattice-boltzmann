# D3Q19 Lattice Boltzmann Method

A C++17 educational 3D computational fluid dynamics (CFD) solver with serial,
OpenMP, native CUDA and ROCm, and Kokkos GPU implementations. The
simulation uses a Cartesian D3Q19 lattice and a voxelized solid boundary.
Scalar and SIMD variants are provided for the CPU and supported GPU backends.
A standalone Kokkos Hello World example is also included.

## Repository structure

| Directory | Description | Executable |
|---|---|---|
| `serial/` | Scalar single-threaded baseline | `lbm_3d` |
| `serial-SIMD/` | Single-threaded CPU solver with four-cell AVX kernels | `lbm_3d` |
| `openmp/` | Kokkos OpenMP CPU solver with four-cell AVX kernels | `lbm_3d_openmp` |
| `openmp-SIMD/` | OpenMP CPU solver with AVX-512 eight-cell kernels and AVX/scalar fallbacks | `lbm_3d_openmp` |
| `cuda/` | Native CUDA GPU implementation | `lbm_cuda` |
| `cuda-SIMD/` | Native CUDA with paired-cell collision and vector memory transfers | `lbm_cuda` |
| `mpi-cuda/` | Native CUDA distributed with MPI | `lbm_mpi_cuda` |
| `mpi-cuda-SIMD/` | MPI CUDA solver using the paired-cell CUDA kernels | `lbm_mpi_cuda` |
| `mpi-cuda-3d/` | Native CUDA with MPI and tiled 3D streaming | `lbm_mpi_cuda_3d` |
| `mpi-cuda-3d-SIMD/` | MPI CUDA 3D solver using the paired-cell CUDA kernels | `lbm_mpi_cuda_3d` |
| `kokkos/` | Kokkos CUDA or HIP GPU implementation | `lbm_kokkos` |
| `kokkos-SIMD/` | Kokkos GPU implementation with paired-cell collision | `lbm_kokkos` |
| `kokkos-openmp/` | Kokkos CUDA or HIP with OpenMP host work | `lbm_cuda_openmp` |
| `kokkos-openmp-SIMD/` | Kokkos GPU/OpenMP implementation with paired-cell collision | `lbm_cuda_openmp` |
| `mpi-kokkos/` | Kokkos CUDA distributed with MPI | `lbm_mpi_kokkos` |
| `mpi-kokkos-SIMD/` | MPI Kokkos solver using the paired-cell Kokkos kernels | `lbm_mpi_kokkos` |
| `mpi-kokkos-3d/` | Kokkos CUDA with MPI and tiled 3D streaming | `lbm_mpi_kokkos_3d` |
| `mpi-kokkos-3d-SIMD/` | MPI Kokkos 3D solver using the paired-cell Kokkos kernels | `lbm_mpi_kokkos_3d` |
| `rocm/` | Native HIP/ROCm GPU implementation | `lbm_rocm` |
| `rocm-SIMD/` | HIP/ROCm with paired-cell collision and vector memory transfers | `lbm_rocm` |
| `hello_world/` | Minimal Kokkos example | `HelloKokkos` |

### SIMD variants

The CPU variants use explicit vector kernels. `serial-SIMD/` and the existing
`openmp/` solver use four-wide AVX kernels. `openmp-SIMD/` selects an AVX-512F
path for eight adjacent FP64 cells when supported by the CPU; it falls back to
four-wide AVX or scalar handling when AVX-512 is unavailable or a stencil
crosses a boundary, contains solids, or has an incomplete vector. The selected
CPU path is reported when the solver starts. `openmp-SIMD/` also builds a
solid-neighbor mask during setup for its vector path; that setup cost is
included in end-to-end wall time.

The GPU `-SIMD` variants use paired-cell collision work and vector memory
transfers for aligned adjacent fluid cells. CUDA uses 128-bit PTX loads/stores
and HIP uses `double2` accesses where alignment permits. Unaligned cells,
mixed solid masks and tails use a single-cell path. GPU arithmetic remains
FP64 SIMT; the compiler determines the final machine instructions. The MPI
SIMD directories reuse the corresponding CUDA or Kokkos SIMD source while
retaining their existing halo exchange and streaming variants.
Implementation details and paired baseline/SIMD comparison instructions are
in [the SIMD guide](docs/SIMD.md).

## Build

Requirements: CMake 3.22 or newer, a C++17 compiler and Git. The OpenMP and
CUDA + OpenMP builds require compiler support for OpenMP. The CUDA and
CUDA + OpenMP builds require CUDA Toolkit (`nvcc` on `PATH`) and a compatible
host compiler. A compatible NVIDIA GPU is required to run the CUDA
executables, but not to compile them.

CMake fetches Kokkos automatically when required, except for the Kokkos CUDA +
OpenMP build, which requires an existing Kokkos installation with both enabled.
An Internet connection is needed for the initial download. Run the following
commands from the repository root. Each directory is an independent CMake
project.

### Serial

```sh
cmake -S serial -B build-serial -DCMAKE_BUILD_TYPE=Release &&
cmake --build build-serial --parallel
```

### Serial SIMD

```sh
cmake -S serial-SIMD -B build-serial-SIMD -DCMAKE_BUILD_TYPE=Release &&
cmake --build build-serial-SIMD --parallel
```

The SIMD build uses the Kokkos Serial execution space. It uses direction-major
population planes and four-cell AVX kernels, with scalar handling for tails
and mixed solid stencils.

### OpenMP and OpenMP SIMD

```sh
cmake -S openmp -B build-openmp -DCMAKE_BUILD_TYPE=Release &&
cmake --build build-openmp --parallel

cmake -S openmp-SIMD -B build-openmp-SIMD -DCMAKE_BUILD_TYPE=Release &&
cmake --build build-openmp-SIMD --parallel
```

Run either executable with `--kokkos-num-threads=N` to set the CPU thread
count. The `openmp/` solver uses four-wide AVX kernels. On x86 GCC/Clang,
`openmp-SIMD/` runtime-selects AVX-512F for eight FP64 lanes when available,
with AVX and scalar fallbacks. For reproducible CPU comparisons, build both
variants with the same compiler and flags.

### Native CUDA (H100)

```sh
cmake -S cuda -B build-cuda-native -DCMAKE_CUDA_ARCHITECTURES=90 &&
cmake --build build-cuda-native --parallel

cmake -S cuda-SIMD -B build-cuda-native-SIMD -DCMAKE_CUDA_ARCHITECTURES=90 &&
cmake --build build-cuda-native-SIMD --parallel
```

The SIMD directory keeps the same executable and runtime interface; it changes
the collision kernel to process adjacent cells together and uses vector memory
transfers when alignment permits.

### Kokkos CUDA

```sh
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake -S kokkos -B build-cuda \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
    -DKokkos_ARCH_AMPERE86=ON &&
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake --build build-cuda --parallel

env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake -S kokkos-SIMD -B build-cuda-SIMD \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
    -DKokkos_ARCH_AMPERE86=ON &&
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake --build build-cuda-SIMD --parallel
```

These examples target compute capability 8.6 (e.g. NVIDIA RTX 30 series) and
use GCC 15 as the CUDA host compiler. Adjust the architecture and compiler
paths for the target GPU and installed toolkit. Use a fresh build directory
when changing compilers. Kokkos 4.7.03 is fetched with CUDA enabled. The SIMD
variant uses paired-cell collision and vector memory operations on eligible
adjacent cells.

### Kokkos CUDA + OpenMP

```sh
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake -S kokkos-openmp -B build-cuda-openmp \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/path/to/kokkos/bin/nvcc_wrapper \
    -DCMAKE_PREFIX_PATH=/path/to/kokkos/install &&
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake --build build-cuda-openmp --parallel

env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake -S kokkos-openmp-SIMD -B build-cuda-openmp-SIMD \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/path/to/kokkos/bin/nvcc_wrapper \
    -DCMAKE_PREFIX_PATH=/path/to/kokkos/install &&
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake --build build-cuda-openmp-SIMD --parallel
```

Replace the Kokkos paths with those of an existing installation compiled
with both CUDA and OpenMP enabled for the target GPU. CUDA performs the
numerical computations, while OpenMP parallelizes host-side geometry
initialization, field copying and VTK buffer preparation. The SIMD directory
uses the paired-cell GPU collision kernel.

### ROCm

The standalone ROCm solver uses HIP kernels and the HIP runtime. Its time-step
kernel fuses BGK collision with push streaming: each fluid-cell work item computes
its post-collision populations once and writes them directly to their destination,
including halfway bounce-back for solid neighbors. This removes the intermediate
full-domain post-collision write/read pass used by the earlier separate collision
and pull-stream kernels. Per-step force/status results are copied asynchronously
to pinned host memory and consumed in batches at the force-output cadence, avoiding
a host/device synchronization after every step. Install the ROCm HIP toolchain and
replace `/opt/rocm` with its installation prefix if needed. The Kokkos HIP builds
also require the rocThrust development package.

```sh
cmake -S rocm -B build-rocm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100 &&
cmake --build build-rocm --parallel

cmake -S rocm-SIMD -B build-rocm-SIMD -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100 &&
cmake --build build-rocm-SIMD --parallel

cmake -S kokkos -B build-kokkos-hip -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc -DLBM_USE_HIP=ON -DKokkos_ARCH_AMD_GFX1100=ON &&
cmake --build build-kokkos-hip --parallel

cmake -S kokkos-SIMD -B build-kokkos-hip-SIMD -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc -DLBM_USE_HIP=ON -DKokkos_ARCH_AMD_GFX1100=ON &&
cmake --build build-kokkos-hip-SIMD --parallel

cmake -S kokkos-openmp -B build-kokkos-openmp-hip -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc -DLBM_USE_HIP=ON -DKokkos_ARCH_AMD_GFX1100=ON &&
cmake --build build-kokkos-openmp-hip --parallel

cmake -S kokkos-openmp-SIMD -B build-kokkos-openmp-hip-SIMD -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc -DLBM_USE_HIP=ON -DKokkos_ARCH_AMD_GFX1100=ON &&
cmake --build build-kokkos-openmp-hip-SIMD --parallel
```

The Radeon 780M identifies as gfx1103. For that GPU, the benchmark sets
`HSA_OVERRIDE_GFX_VERSION=11.0.0` to try the gfx1100 binaries. On physical gfx1100
hardware, pass `--native-gfx1100` to run with the actual device identifier.

### Multi-GPU MPI

The MPI solvers assign one Z slab to each GPU, exchange halo planes every
step, and write the global output from rank zero. Each MPI backend has matching
`-SIMD` directories; for example, use `mpi-cuda-SIMD/` or `mpi-kokkos-SIMD/`
for the paired-cell collision implementation, and the corresponding `-3d-SIMD`
directory for tiled 3D streaming. See the
[short H100 cluster instructions](benchmarks/mpi-cluster.md).

### Zen 4 benchmark

```sh
python3 benchmarks/benchmark_zen4.py
```

The script targets a Ryzen 7 7840HS (Zen 4) and Radeon 780M (gfx1103). It builds
and smoke-tests the CPU variants (`serial`, `serial-SIMD`, `openmp`,
`openmp-SIMD`), Kokkos HIP GPU variants and their SIMD counterparts, and the
optimized native ROCm baseline. `rocm-SIMD` is intentionally excluded from this
benchmark matrix; it remains available as a separate project and through
`benchmarks/compare_simd.py`. Native CUDA and MPI builds are not included in
this single-node AMD benchmark. The OpenMP and OpenMP-SIMD solvers are tested at
1–8 and 16 threads; Kokkos OpenMP host work uses eight threads by default.

Defaults are a 288×288×672 grid, 1,000 steps, snapshots every 500 steps,
progress every 200 steps, and three measured runs per configuration. Use
`--skip` to omit unavailable or unwanted builds; for example, add
`--skip kokkos,kokkos-SIMD,kokkos-openmp,kokkos-openmp-SIMD,rocm`
for a CPU-only run. The normal homework benchmark builds every selected
variant with `-O0` (including HIP device code) and reports the best end-to-end
wall time plus the solver time from that same run. After the O0 matrix finishes,
the script ranks successful configurations by solver time, keeps only the
fastest thread-count configuration for each distinct solver project, rebuilds
the projects needed by the three fastest distinct implementations with `-O3`,
smoke-tests those builds, and reruns the same three configurations (three
measured runs each). Thus, for example, `openmp-SIMD-8` and `openmp-SIMD-16`
remain separate entries in the O0 thread-scaling results, but only the faster
of them can occupy an O3 follow-up slot. The CSV
contains both O0 and O3 results, plus the O3 solver speedup and percentage change
against the corresponding O0 configuration. Thus the submitted/homework result
remains the required O0 run, while O3 is a separate optimization experiment.
The OpenMP thread sweep remains 1–8 and 16 threads. The GPU population buffers
alone require about 15.8 GiB at the default grid for each solver.

### Paired baseline/SIMD comparison

For correctness and performance comparisons of a backend and its SIMD
counterpart, use `benchmarks/compare_simd.py`. For example:

```sh
python3 benchmarks/compare_simd.py openmp --build --threads 8 --csv openmp-simd.csv
```

The script supports OpenMP, CUDA, ROCm, Kokkos and MPI backend pairs. It checks
force and drag-coefficient histories and, by default, final VTI fields. The
`serial`/`serial-SIMD` pair is included in the Zen 4 benchmark above. Note that
the updated native ROCm baseline uses fused collision/push streaming, while
`rocm-SIMD` retains the paired-cell collision path; their optional ROCm pair
comparison is therefore an end-to-end implementation comparison, not an
isolated SIMD-only experiment. See [the SIMD guide](docs/SIMD.md) for
backend-specific examples and comparison settings.

### Hello World

```sh
cmake -S hello_world -B build-hello-world -DCMAKE_BUILD_TYPE=Release &&
cmake --build build-hello-world --parallel
```

## Simulation

The solver uses D3Q19 BGK collision, pull streaming, halfway bounce-back at
solid boundaries, first-order non-equilibrium extrapolation at the inlet and
outlet, and periodic transverse boundaries. The flow direction is +Z.
All simulation quantities are expressed in lattice units.

### Parameters

| Argument | Default | Description |
|---|---:|---|
| `--nx` | 288 | Grid extent along X |
| `--ny` | 288 | Grid extent along Y |
| `--nz` | 672 | Grid extent along Z |
| `--steps` | 500 | Number of time steps |
| `--every` | 250 | Snapshot interval |
| `--u` | 0.045 | Inlet velocity |
| `--re` | 35 | Nominal Reynolds number |
| `--smagorinsky` | 0 | Experimental sub-grid coefficient |
| `--force-every` | 10 | Force output interval |
| `--progress-every` | 0 | Progress print interval in steps, 0 disables it |
| `--canopy` | 0 | Enable optional canopy geometry (0 or 1) |
| `--canopy-gap` | 4.0 | Canopy gap in body radii |
| `--canopy-radius` | 1.6 | Canopy radius in body radii |
| `--out` | `output_3d` | Output directory |
| `--kokkos-num-threads=N` | Runtime default | OpenMP thread count |

## Output

The simulation generates binary VTK XML ImageData (`.vti`) snapshots at
initialization, the requested output interval and the final step. Each file
contains the point-data arrays `velocity`, `speed`, `density`,
`vorticity_magnitude` and `solid`. The accompanying `forces.csv` records the
step, force components and drag coefficient.

The VTI snapshots can be opened as a time series in ParaView. Use a contour
of the `solid` array at 0.5 to display the voxelized surface and slices of the
fluid fields to inspect the simulation.

## Limitations

This is an educational low-Reynolds-number solver, not a validated tool for
physical drag prediction, turbulent airflow or flight performance. The solid
boundary is voxelized and the flow boundary conditions are approximate.
