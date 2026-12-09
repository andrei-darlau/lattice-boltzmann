# D3Q19 Lattice Boltzmann Method

A C++17 educational 3D computational fluid dynamics (CFD) solver with serial,
Kokkos/OpenMP, Kokkos/CUDA and hybrid CUDA + OpenMP implementations. The
simulation uses a Cartesian D3Q19 lattice and a voxelized solid boundary.
A standalone Kokkos Hello World example is also included.

## Repository structure

| Directory | Description | Executable |
|---|---|---|
| `serial/` | Scalar baseline, compiled without optimization | `lbm_3d` |
| `serial-SIMD/` | Optimized serial implementation with four-cell AVX collision | `lbm_3d` |
| `openmp/` | Kokkos/OpenMP CPU implementation | `lbm_3d_openmp` |
| `cuda/` | Native CUDA GPU implementation | `lbm_cuda` |
| `kokkos/` | Kokkos/CUDA GPU implementation | `lbm_kokkos` |
| `kokkos-openmp/` | Hybrid CUDA and OpenMP implementation | `lbm_cuda_openmp` |
| `hello_world/` | Minimal Kokkos example | `HelloKokkos` |

## Build

Requirements: CMake 3.22 or newer, a C++17 compiler and Git. The OpenMP and
CUDA + OpenMP builds require compiler support for OpenMP. The CUDA and
CUDA + OpenMP builds require CUDA Toolkit (`nvcc` on `PATH`) and a compatible
host compiler. A compatible NVIDIA GPU is required to run the CUDA
executables, but not to compile them.

CMake fetches Kokkos automatically when required, except for the CUDA + OpenMP
implementation, which requires an existing Kokkos installation with both CUDA
and OpenMP enabled. An Internet connection is needed for the initial download.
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
