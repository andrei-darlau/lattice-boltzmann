# D3Q19 Lattice Boltzmann Method

A C++17 educational 3D computational fluid dynamics (CFD) solver with serial,
OpenMP, native CUDA and ROCm, and Kokkos GPU implementations. The
simulation uses a Cartesian D3Q19 lattice and a voxelized solid boundary.
A standalone Kokkos Hello World example is also included.

## Repository structure

| Directory | Description | Executable |
|---|---|---|
| `serial/` | Scalar baseline, compiled without optimization | `lbm_3d` |
| `serial-SIMD/` | Single-threaded solver with four-cell AVX kernels | `lbm_3d` |
| `openmp/` | OpenMP CPU solver with the same AVX kernels | `lbm_3d_openmp` |
| `cuda/` | Native CUDA GPU implementation | `lbm_cuda` |
| `mpi-cuda/` | Native CUDA distributed with MPI | `lbm_mpi_cuda` |
| `mpi-cuda-3d/` | Native CUDA with MPI and tiled 3D streaming | `lbm_mpi_cuda_3d` |
| `mpi-kokkos/` | Kokkos CUDA distributed with MPI | `lbm_mpi_kokkos` |
| `mpi-kokkos-3d/` | Kokkos CUDA with MPI and tiled 3D streaming | `lbm_mpi_kokkos_3d` |
| `rocm/` | Native HIP/ROCm GPU implementation | `lbm_rocm` |
| `kokkos/` | Kokkos CUDA or HIP GPU implementation | `lbm_kokkos` |
| `kokkos-openmp/` | Kokkos CUDA or HIP with OpenMP host work | `lbm_cuda_openmp` |
| `hello_world/` | Minimal Kokkos example | `HelloKokkos` |

## Build

Requirements: CMake 3.22 or newer, a C++17 compiler and Git. The OpenMP and
CUDA + OpenMP builds require compiler support for OpenMP. The CUDA and
CUDA + OpenMP builds require CUDA Toolkit (`nvcc` on `PATH`) and a compatible
host compiler. A compatible NVIDIA GPU is required to run the CUDA
executables, but not to compile them.

CMake fetches Kokkos automatically when required, except for the Kokkos CUDA +
OpenMP build, which requires an existing Kokkos installation with both enabled. An Internet connection is needed for the initial download.
Run the following commands from the repository root. Each directory is an
independent CMake project.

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

The SIMD build uses the Kokkos Serial execution space. The same source builds
against Kokkos OpenMP below. Both use direction-major population planes,
four-cell AVX kernels, and scalar handling for tails and mixed solid stencils.

### OpenMP

```sh
cmake -S openmp -B build-openmp -DCMAKE_BUILD_TYPE=Release &&
cmake --build build-openmp --parallel
```

### Native CUDA (H100)

```sh
cmake -S cuda -B build-cuda-native -DCMAKE_CUDA_ARCHITECTURES=90 &&
cmake --build build-cuda-native --parallel
```

### Kokkos CUDA

```sh
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake -S kokkos -B build-cuda \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
    -DKokkos_ARCH_AMPERE86=ON &&
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake --build build-cuda --parallel
```

This example targets compute capability 8.6 (e.g. NVIDIA RTX 30 series) and
uses GCC 15 as the CUDA host compiler. Adjust the architecture and compiler
paths for the target GPU and installed toolkit. Use a fresh build directory
when changing compilers. Kokkos 4.7.03 is fetched with CUDA enabled.

### Kokkos CUDA + OpenMP

```sh
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake -S kokkos-openmp -B build-cuda-openmp \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/path/to/kokkos/bin/nvcc_wrapper \
    -DCMAKE_PREFIX_PATH=/path/to/kokkos/install &&
env NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++-15 \
  cmake --build build-cuda-openmp --parallel
```

Replace the Kokkos paths with those of an existing installation compiled
with both CUDA and OpenMP enabled for the target GPU. CUDA performs the
numerical computations, while OpenMP parallelizes host-side geometry
initialization, field copying and VTK buffer preparation.

### ROCm on gfx1100

The standalone ROCm solver uses HIP kernels and the HIP runtime. Install the
ROCm HIP toolchain and replace `/opt/rocm` with its installation prefix if needed.
The Kokkos HIP builds also require the rocThrust development package.

```sh
cmake -S rocm -B build-rocm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100 &&
cmake --build build-rocm --parallel

cmake -S kokkos -B build-kokkos-hip -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc -DLBM_USE_HIP=ON -DKokkos_ARCH_AMD_GFX1100=ON &&
cmake --build build-kokkos-hip --parallel

cmake -S kokkos-openmp -B build-kokkos-openmp-hip -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc -DLBM_USE_HIP=ON -DKokkos_ARCH_AMD_GFX1100=ON &&
cmake --build build-kokkos-openmp-hip --parallel
```

The Radeon 780M identifies as gfx1103. For that GPU, the benchmark sets
`HSA_OVERRIDE_GFX_VERSION=11.0.0` to try the gfx1100 binaries. On physical gfx1100
hardware, pass `--native-gfx1100` to run with the actual device identifier.

### Multi-GPU MPI

The MPI solvers assign one Z slab to each GPU, exchange halo planes every
step, and write the global output from rank zero. See the
[short H100 cluster instructions](benchmarks/mpi-cluster.md).

### Zen 4 benchmark

```sh
python3 benchmarks/benchmark_zen4.py
```

The script builds all selected variants, runs a one-step smoke test for each,
then measures three runs per configuration. Defaults are 288×288×672,
1,000 steps, snapshots every 500 steps, and progress every 200 steps. OpenMP runs
at 1–8 and 16 threads. Kokkos-OpenMP uses eight host threads by default. The
CSV reports best end-to-end wall time, time spent stepping the solver in that
run, and speedup relative to scalar serial. Every solver is built with `-O0`,
including HIP device code. The GPU population buffers alone require about
15.8 GiB at the default grid for each solver.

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
