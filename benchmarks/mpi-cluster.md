Run on one H100 node with CUDA, MPICH and CUDA-enabled Kokkos available. Set
`KOKKOS_ROOT` to the Kokkos install and put `mpicxx` and `mpiexec` on PATH. Set `GPUS` to an allocation size your account allows.

```sh
ssh fep
GPUS=1
srun -p dgxh100 -N 1 -n 1 -c 10 --gres="gpu:$GPUS" --time=00:10:00 --pty bash
module load libraries/cuda-13.1
cd ~/lattice-boltzmann
cmake -S mpi-cuda -B build/mpi/cuda -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CUDA_FLAGS_RELEASE=-O0 -G -DNDEBUG'
cmake -S mpi-kokkos -B build/mpi/kokkos -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CXX_FLAGS_RELEASE=-O0 -G -DNDEBUG' \
  -DCMAKE_CXX_COMPILER="$KOKKOS_ROOT/bin/nvcc_wrapper" -DCMAKE_PREFIX_PATH="$KOKKOS_ROOT"
cmake --build build/mpi/cuda -j 4
cmake --build build/mpi/kokkos -j 4
GPU_COUNTS=1 benchmarks/benchmark_mpi.sh
```

The script uses one rank per GPU and prints the best of three runs at each
GPU count. For a four-GPU allocation, use `GPUS=4` and `GPU_COUNTS="1 2 4"`. Each run uses a
fixed grid and disables snapshots so the solver time includes MPI communication
and excludes VTI writes. Set `MPI_LAUNCHER` if using a launcher other than MPICH Hydra.

Build the tiled variants with the same benchmark flags.

```sh
cmake -S mpi-cuda-3d -B build/mpi/cuda-3d -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CUDA_FLAGS_RELEASE=-O0 -G -DNDEBUG'
cmake --build build/mpi/cuda-3d -j 4
cmake -S mpi-kokkos-3d -B build/mpi/kokkos-3d -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CXX_FLAGS_RELEASE=-O0 -G -DNDEBUG' \
  -DCMAKE_CXX_COMPILER="$KOKKOS_ROOT/bin/nvcc_wrapper" -DCMAKE_PREFIX_PATH="$KOKKOS_ROOT"
cmake --build build/mpi/kokkos-3d -j 4
SOLVERS="cuda cuda-3d kokkos kokkos-3d" GPU_COUNTS=1 benchmarks/benchmark_mpi.sh
```
