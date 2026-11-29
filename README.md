# D3Q19 LBM: 3D flow around a generic ogive body (serial and Kokkos/OpenMP)

This is a **working C++17 3D CFD simulator**, available as a single-threaded build and as a Kokkos/OpenMP build of the same algorithm. It is not a 3D mesh generator. The solid body is computed **inside the fluid solver** as a voxelized bounce-back obstacle. There is no STL input or external surface-meshing step.

The central body is a **generic streamlined axisymmetric test body** with tangent-ogive nose, cylindrical section, and linear boattail ending in a flat rear cap.

## Build

Two independent CMake projects build the same solver:

| Build | CMake project | Source | Executable |
|---|---|---|---|
| Serial | `CMakeLists.txt` (repository root) | `src/lbm_3d.cpp` | `lbm_3d` |
| Kokkos / OpenMP | `openmp/CMakeLists.txt` | `src/lbm_3d_kokkos.cpp` | `lbm_3d_openmp` |

### Serial

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
./build/lbm_3d --steps 500 --every 250 --out output_3d
```

Requires only a C++17 toolchain and CMake.

### Kokkos / OpenMP

```sh
cmake -S openmp -B build-openmp -DCMAKE_BUILD_TYPE=Release
cmake --build build-openmp
ctest --test-dir build-openmp --output-on-failure
OMP_PROC_BIND=spread OMP_PLACES=threads \
  ./build-openmp/lbm_3d_openmp --kokkos-num-threads=8 --steps 500 --every 250 --out output_3d
```

Requires Kokkos 4.0 or newer built with `-DKokkos_ENABLE_OPENMP=ON`. CMake finds an installed Kokkos with `find_package` (use `-DKokkos_ROOT=/path/to/install` to point at one). If none is found it downloads and builds Kokkos with OpenMP through `FetchContent`; pass `-DLBM_FETCH_KOKKOS=OFF` to turn that off, `-DLBM_KOKKOS_TAG=<tag>` to pick another release, or `-DFETCHCONTENT_SOURCE_DIR_KOKKOS=/path/to/kokkos` to use a local source tree. Only the OpenMP backend is targeted by this CMake file.

### Profiling options (both builds)

| CMake option | Effect |
|---|---|
| `-DLBM_PROFILE=ON` | Adds `-g -fno-omit-frame-pointer` so `perf`, `gprof` or VTune can attribute time to functions. |
| `-DLBM_ALLOW_INLINE=ON` | Lets the compiler inline the small per-cell kernels. By default they are `noinline` so each appears as its own row in a profile; enable this to measure optimised timings. |

The optional reader regression test requires Python 3 with the VTK Python modules and the `tests/test_vti.py` script. CMake enables it when both are present, using the interpreter it finds; set `-DPython3_EXECUTABLE=/path/to/python` when configuring to select one. CMake reports when the reader test is disabled. Run `ctest --test-dir build -R vti_reader --output-on-failure` to run it separately.

## Model and flow axes

The **longitudinal body axis is Z** and the inlet velocity points in **+Z**. `nx,ny` are the crossflow lattice extents, `nz` is streamwise. For the central body alone, at each lattice cell `(x,y,z)`:

```cpp
const double r = profile_.radius_at(double(z));
const double dx = x - (nx - 1.0)/2.0;
const double dy = y - (ny - 1.0)/2.0;
solid[cell] = (r > 0.0 && dx*dx + dy*dy <= r*r);
```

The continuous underlying surface is `x = xc + R(z)*cos(phi)`, `y = yc + R(z)*sin(phi)`. A D3Q19 Cartesian LBM simulation does not need triangles or sampling in `phi` to implement the solid boundary; it needs a fluid/solid mask. Each link meeting a solid voxel uses bounce-back to approximate a stationary no-slip boundary.

`radius_at()` uses a true tangent-ogive formula at the nose, a constant-radius middle, and a linearly narrowing rear section, and stops abruptly at the rear face to make a flat base. All dimensions are **generic lattice-unit proportions**, not measurements of a particular object:

- Maximum radius: `min(nx,ny)/8.5`
- Nose length: 2.8 radii
- Midsection length: 2.0 radii
- Taper length: 2.7 radii
- Rear radius: 0.60 of the maximum radius
- Front tip begins at 16% of the computational Z length

Four rectangular plates extend from the rear taper along the ±X and ±Y directions. Each span tilts 30° upstream from radial (60° to the nose direction, −Z), with the wide face exposed to the flow. Using the maximum body radius R, the nominal exposed length is 1.5 × 1.25R, the lateral width is 2.0R, and the thickness is 0.2R with a minimum of 1.5 lattice units for voxelization. The roots overlap the taper half a radius ahead of the rear face. The solver includes the plates in the same solid mask as the body.

For better boundary resolution, increase all three lattice extents while preserving the relevant ratios.

## Parameters

| Argument | Default | Description |
|---|---:|---|
| `--nx` | 288 | Lattice cells across X |
| `--ny` | 288 | Lattice cells across Y |
| `--nz` | 672 | Lattice cells along Z (flow direction) |
| `--steps` | 500 | Number of time steps |
| `--every` | 250 | Snapshot interval |
| `--u` | 0.045 | Uniform +Z inlet velocity in lattice units |
| `--re` | 35 | Nominal Reynolds number based on maximum diameter |
| `--smagorinsky` | 0 | Experimental, unvalidated sub-grid coefficient |
| `--force-every` | 10 | Interval (steps) between rows of `forces.csv` |
| `--canopy` | 0 | `1` adds a hemispherical shell behind the body |
| `--canopy-gap` | 4.0 | Body-to-canopy distance in body radii |
| `--canopy-radius` | 1.6 | Canopy radius in body radii |
| `--out` | output_3d | VTK volume output directory |
| `--kokkos-num-threads=N` | all cores | OpenMP build only: thread count (or set `OMP_NUM_THREADS`) |

The model uses D3Q19 BGK collision and pull streaming, no-slip halfway bounce-back at solid links, first-order non-equilibrium extrapolation for Z inlet/outlet, and periodic transverse X/Y boundaries. Viscosity in lattice units is `nu = U*D/Re` and `tau = 0.5+3*nu`.

## Kokkos / OpenMP version

`src/lbm_3d_kokkos.cpp` implements the same model as `src/lbm_3d.cpp` with the same command line and output files. It differs in how the work is scheduled, because a parallel LBM is limited by memory traffic long before it is limited by arithmetic.

- **Fused stream-collide.** Each cell pulls its populations, applies bounce-back, collides and writes the result once, instead of separate collide, stream and write-back sweeps over the whole population array. Stored populations are post-collision; density and velocity (conserved by BGK) are unchanged.
- **Plane-wise storage.** Populations are held as one `Kokkos::View` per z-plane. New planes are built in scratch planes and installed by swapping View handles, so there is no copy pass and the footprint is one population array plus four planes. Each plane is first-touched by a parallel kernel for sensible NUMA placement.
- **Boundaries.** The inlet and outlet planes are rebuilt from the post-stream populations of planes 1 and nz-2, as in the serial code, then collided.
- **Cheaper neighbour lookup.** X/Y wrap-around uses compare-and-adjust instead of integer modulo.
- **Labelled kernels.** Every parallel region is named (`stream_collide_plane`, `stream_plane_pre`, `collide_from_pre`, `inlet_bc_collide`, `outlet_bc_collide`, `initialize_plane`, `scan_plane_stats`, `gather_plane_fields`, `compute_vorticity`), so Kokkos Tools such as `kp_kernel_timer` list them by name. The small per-cell kernels (`compute_moments`, `smagorinsky_tau`, `bgk_relax`, `stream_pull_cell`, `bounce_back_cell`) remain separate functions for ordinary profilers.
- **Throughput output.** Progress lines show running MLUPS (million lattice-node updates per second) and the run ends with the time spent stepping versus diagnostics and output.

Differences from the serial build:

- **Instability is detected at snapshot time.** Device kernels cannot throw, so non-finite or non-positive density is caught by the diagnostic scan every `--every` steps, not on the step where it first appears.
- **Forces are not bitwise reproducible across thread counts.** Summation order changes, giving differences around 1e-12 relative. In small comparison runs (with and without Smagorinsky and canopy) the mean Cd matched the serial build to 10 digits, density and the solid mask were identical, and velocity and vorticity differed by float rounding (up to about 1e-9).
- **Launch count.** A step launches about one kernel per z-plane (plus a few for the two boundary-adjacent planes). This is negligible on OpenMP but is the quantity to revisit for accelerator backends.

The code follows Kokkos portability rules (data only in `Kokkos::View`, kernels capture a trivially copyable `State` and never `this`, no exceptions or `std::` containers in kernels, lattice constants carried in a struct, `plane(xy, q)` indexing so the default layout adapts per backend), so other execution spaces should not need changes to the kernels. Only OpenMP has been built and tested.

### Getting good thread scaling

`htop` showing 100% on every thread does **not** mean the threads are doing useful work: OpenMP threads spin while waiting at barriers, and a core stalled on memory also counts as busy. Use MLUPS instead.

```sh
scripts/thread_scaling.sh build-openmp/lbm_3d_openmp          # 1,2,4,... up to nproc threads
```

It prints MLUPS and speedup per thread count on a grid with the same plane size as the default run:

| Pattern | Meaning |
|---|---|
| MLUPS keeps rising with threads | compute-bound; scaling is healthy |
| MLUPS flattens after 2 to 4 threads | memory-bandwidth-bound; more threads cannot help much |
| MLUPS falls at high thread counts | oversubscription, SMT, container/VM CPU limits, or NUMA |

Settings that matter on real hardware:

- Set `OMP_PROC_BIND=spread OMP_PLACES=cores` (or `threads`) so threads are pinned. For a bandwidth-bound run on an SMT machine, try one thread per physical core.
- On multi-socket or many-NUMA-domain machines, check `numactl -H`; pinned threads plus the per-plane first-touch placement keep data local, and `numactl --interleave=all` is a fallback.
- Inside Docker or a VM, check the CPU quota: a limit below the thread count makes spinning threads throttle each other.

## Visualize the simulation in ParaView

The solver writes `flow_000000.vti` at initialization and subsequent numbered `.vti` snapshots at the requested interval and final step. Open the `.vti` file series in ParaView and click **Apply**; the animation controls select snapshots. The six-digit numbers are simulation step indices, not physical times. Use a fresh output directory for each run to avoid mixing old snapshots with new ones.

With 500 steps and an interval of 250, the three snapshots show initialization, step 250 and step 500. The solid geometry is fixed throughout. The terminal prints the instantaneous `Cd` at each snapshot interval and its mean over the last quarter of the run at completion. The accompanying `forces.csv` records step, force components and drag coefficient every `--force-every` steps and at the last step. Legacy `.vtk` snapshots in older output directories belong to earlier runs.

The default grid is 288 × 288 × 672. Each snapshot occupies about 1.3 GiB. The solver advances one Z plane at a time and keeps two extra planes for streaming, with about 9 GiB of array storage at snapshot time. At the same lattice inlet speed, doubling each grid dimension requires twice as many steps to cover the same distance in body lengths.

The XML ImageData volume has unit spacing and origin `(0,0,0)` in lattice units, with dimensions `nx × ny × nz`. All arrays are **point data**, sampled at integer lattice coordinates, with X varying fastest. `velocity` is a three-component vector; `speed`, `density`, `vorticity_magnitude`, and `solid` are scalars. `solid` is 1 inside the body and 0 in the fluid. Flow is in +Z, so the wake is downstream toward larger Z.

1. Select the volume, add **Contour**, choose the point array `solid`, and set the isovalue to `0.5`. Apply and show the resulting surface. It interpolates between lattice samples and approximates the voxelized boundary.
2. Select the original volume and add **Slice** through the center of the body, with a normal along X or Y. Color it by `speed`, `density`, or `vorticity_magnitude`; rescale the color range if necessary.
3. Select the original volume and add **Stream Tracer**. Choose `velocity` as the vectors and place a seed line or plane upstream of the nose, across X/Y at a small Z. Color the resulting lines by `speed`. Adjust the seed and integration settings to inspect the wake.
4. For a vortex view, color a slice by `vorticity_magnitude` or apply a contour to that array and choose an isovalue based on its displayed range. Use the animation controls to see how the wake evolves.

Solid points have zero velocity, speed, and vorticity, and density is set to 1 as a placeholder; they are not fluid measurements. The curl uses periodic X/Y differences and one-sided differences at the Z ends. Its finite differences use zero velocity at solid neighbors, so near-wall values reflect the voxelized boundary. Streamlines and contours near the surface are interpolated from these point samples.

## Verification

`ctest` runs a small solver smoke test (`lbm_3d_smoke` for the serial build, `lbm_3d_openmp_smoke` for the OpenMP build). When VTK Python modules and `tests/test_vti.py` are available it also runs `lbm_3d_vti_reader` (`lbm_3d_openmp_vti_reader` for the OpenMP build), which generates fresh initial and final snapshots and uses VTK's XML reader to check dimensions, coordinates, arrays, values, and a nonempty obstacle contour. The original legacy files were readable by VTK in the checked sample; no specific corruption was established. XML ImageData makes the array types, association, byte order, and binary block lengths explicit.

**Limitations:** This is an educational low-Reynolds-number solver. It is not validated for actual turbulent airflow, drag prediction, or flight performance. The voxelized surface has staircasing, the boundary conditions are approximate, and periodic crossflow boundaries may interact with the wake. The four rear plates are fixed throughout the simulation.
