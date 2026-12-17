# SIMD variants and comparisons

This repository keeps scalar and SIMD implementations side by side. The
SIMD variants are separate CMake projects so that the scalar and SIMD builds
can be configured independently with the same compiler and architecture
settings.

## Implementations

| Project | Implementation |
|---|---|
| `serial-SIMD/` | Kokkos Serial execution using the existing four-lane AVX kernels. Its CMake project reuses `openmp/lbm_3d_kokkos.cpp` with `LBM_SERIAL_EXECUTION`; the shared source is intentional. |
| `openmp-SIMD/` | OpenMP CPU solver. On supported x86 GCC/Clang builds it selects AVX-512F eight-lane kernels at runtime, with AVX and scalar fallbacks for unsupported CPUs, boundaries, solids and tails. |
| `cuda-SIMD/` | CUDA collision processes adjacent cells in pairs and uses 128-bit memory operations when alignment permits. |
| `rocm-SIMD/` | HIP collision processes adjacent cells in pairs and uses `double2` transfers when alignment permits. |
| `kokkos-SIMD/` | Kokkos CUDA or HIP paired-cell collision implementation. |
| `kokkos-openmp-SIMD/` | Kokkos GPU implementation with OpenMP host-side work and paired-cell collision. |
| `mpi-cuda-SIMD/`, `mpi-cuda-3d-SIMD/` | MPI wrappers around the CUDA SIMD source, preserving the corresponding MPI and tiled-streaming compile definitions. |
| `mpi-kokkos-SIMD/`, `mpi-kokkos-3d-SIMD/` | MPI wrappers around the Kokkos SIMD source, preserving the corresponding MPI and tiled-streaming compile definitions. |

The GPU variants still perform FP64 arithmetic using SIMT execution. The SIMD
changes group adjacent cells and use vector memory operations where alignment
and fluid-cell masks permit. Unaligned cells, mixed solid masks and tails use
the single-cell path. The compiler determines the final machine instructions;
paired-cell source code does not guarantee a particular GPU vector instruction
or a speedup. Increased register use can reduce occupancy, while odd pitches
or rank offsets can reduce vector-memory eligibility. Test both even and odd
grid sizes for performance and correctness.

## Paired baseline/SIMD comparison

`benchmarks/compare_simd.py` builds and compares a baseline project with its
`-SIMD` counterpart. It supports `openmp`, `cuda`, `rocm`, `kokkos`,
`kokkos-openmp`, `mpi-cuda`, `mpi-cuda-3d`, `mpi-kokkos` and `mpi-kokkos-3d`.
The `serial`/`serial-SIMD` pair is covered by `benchmarks/benchmark_zen4.py`.

For example, build and compare the OpenMP pair:

```sh
python3 benchmarks/compare_simd.py openmp --build --threads 8 --csv openmp-simd.csv
```

For a CUDA pair, pass the target architecture:

```sh
python3 benchmarks/compare_simd.py cuda --build \
  --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=90 --csv cuda-simd.csv
```

For ROCm, pass the HIP architecture:

```sh
python3 benchmarks/compare_simd.py rocm --build \
  --cmake-arg=-DCMAKE_HIP_ARCHITECTURES=gfx1100 --csv rocm-simd.csv
```

The default comparison uses a 64 × 64 × 160 grid, 100 time steps, one warmup
pair and seven measured pairs, alternating launch order. It compares force
and drag-coefficient values at every step. Unless `--forces-only` is selected,
it also checks the final VTI fields. The CSV records solver and wall times,
paired speedup, and maximum force/Cd error. Read `python3
benchmarks/compare_simd.py --help` for all options, including MPI launchers,
Kokkos compiler settings and custom build directories.

For the Ryzen 7 7840HS / Radeon 780M system, use the dedicated Zen 4 matrix:

```sh
python3 benchmarks/benchmark_zen4.py
```

That benchmark includes `serial`, `serial-SIMD`, `openmp`, `openmp-SIMD`,
Kokkos HIP, Kokkos HIP + OpenMP, and the native ROCm baseline. It deliberately
does not include `rocm-SIMD`. The optional `benchmarks/compare_simd.py rocm`
comparison still runs, but it compares two different end-to-end implementations:
the new fused collision/push-streaming ROCm baseline and the paired-cell
collision ROCm-SIMD variant. Treat its timing as an implementation comparison,
not an isolated SIMD speedup. The Zen 4 matrix runs first at the homework-required
`-O0`, then selects the fastest thread-count configuration from each distinct
solver project and rebuilds/reruns the three fastest distinct implementations
at `-O3`. All 1–8 and 16-thread OpenMP results remain in the O0 matrix, but two
thread counts of the same OpenMP implementation cannot take two O3 follow-up
slots. See the main README for its grid, compiler flags, thread sweep and output
details.

See the repository [`LICENSE`](../LICENSE) for licensing information.
