#!/usr/bin/env python3
"""Build and benchmark the main-branch solvers on a Zen 4 / Radeon 780M host."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
THREADS = (*range(1, 9), 16, 32, 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--every', type=int, default=500)
    parser.add_argument('--grid', type=int, nargs=3, metavar=('NX', 'NY', 'NZ'),
                        default=(288, 288, 672))
    parser.add_argument('--hip-cxx', default='hipcc', help='ROCm HIP C++ compiler')
    parser.add_argument('--gpu-threads', type=int, default=8, help='host threads for HIP + OpenMP')
    parser.add_argument('--jobs', type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument('--kokkos-source', type=Path,
                        help='local Kokkos 4.5.01 source, to avoid fetching')
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build' / 'benchmark-zen4')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'build' / 'benchmark-zen4-results')
    args = parser.parse_args()
    if args.steps < 1 or args.every < 1 or args.jobs < 1 or args.gpu_threads < 1 or any(n < m for n, m in zip(args.grid, (28, 28, 64))):
        parser.error('steps, every and jobs must be positive; grid must be at least 28 28 64')
    args.build_dir = args.build_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error('output directory must be empty; choose a fresh --output-dir')

    builds = {}
    for name in ('serial', 'openmp', 'cuda', 'cuda-openmp'):
        build = args.build_dir / name
        configure = ['cmake', '-S', str(ROOT / name), '-B', str(build),
                     '-DCMAKE_BUILD_TYPE=Debug', '-DCMAKE_CXX_FLAGS=-march=znver4',
                     '-DCMAKE_CXX_FLAGS_DEBUG=-O0 -g']
        if name in ('cuda', 'cuda-openmp'):
            configure += ['-DLBM_USE_HIP=ON', '-DKokkos_ARCH_AMD_GFX1103=ON',
                          f'-DCMAKE_CXX_COMPILER={args.hip_cxx}']
        if name == 'openmp':
            configure += ['-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=ON']
        if name != 'serial' and args.kokkos_source:
            configure += [f'-DFETCHCONTENT_SOURCE_DIR_KOKKOS={args.kokkos_source.resolve()}']
        log_path = args.output_dir / f'build-{name}.log'
        with log_path.open('w') as log:
            try:
                subprocess.run(configure, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(['cmake', '--build', str(build), '--parallel', str(args.jobs)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                builds[name] = build / {'serial': 'lbm_3d', 'openmp': 'lbm_3d_openmp',
                                        'cuda': 'lbm_kokkos', 'cuda-openmp': 'lbm_cuda_openmp'}[name]
            except (subprocess.CalledProcessError, OSError) as exc:
                builds[name] = None
                print(f'{name} build failed: {exc}; see {log_path}', file=sys.stderr, flush=True)

    cases = [('serial', 'serial', None)] + [(f'openmp-{n}', 'openmp', n) for n in THREADS] + [
        ('hip', 'cuda', None), ('hip-openmp', 'cuda-openmp', args.gpu_threads)]
    results = []
    nx, ny, nz = args.grid
    print(f'Grid {nx}x{ny}x{nz} | steps {args.steps} | snapshot interval {args.every} | 3 runs | -O0')
    print('Wall time includes initialization and snapshots; lower is better.', flush=True)
    for label, name, threads in cases:
        executable = builds[name]
        if executable is None:
            results.append((label, 'BUILD FAILED', '', '', '', ''))
            print(f'{label:12} BUILD FAILED', flush=True)
            continue
        samples = []
        failure = ''
        for trial in range(1, 4):
            env = os.environ.copy()
            if threads is not None:
                env.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE')
            with tempfile.TemporaryDirectory(prefix=f'{label}-{trial}-', dir=args.output_dir) as output:
                command = [str(executable), '--nx', str(nx), '--ny', str(ny), '--nz', str(nz),
                           '--steps', str(args.steps), '--every', str(args.every), '--out', output]
                if name == 'openmp':
                    command.append(f'--kokkos-num-threads={threads}')
                log_path = args.output_dir / f'{label}-{trial}.log'
                start = time.perf_counter()
                with log_path.open('w') as log:
                    try:
                        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    except OSError as exc:
                        failure = str(exc)
                        break
                elapsed = time.perf_counter() - start
                if result.returncode:
                    failure = f'exit {result.returncode}, see {log_path.name}'
                    break
                samples.append(elapsed)
            print(f'{label:12} run {trial}: {elapsed:.3f} s', flush=True)
        if failure:
            results.append((label, 'FAILED: ' + failure, '', '', '', ''))
            print(f'{label:12} FAILED: {failure}', flush=True)
        else:
            results.append((label, 'OK', *(f'{x:.6f}' for x in samples), f'{min(samples):.6f}'))
            print(f'{label:12} best: {min(samples):.3f} s', flush=True)
    with (args.output_dir / 'results.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('version', 'status', 'run_1_seconds', 'run_2_seconds', 'run_3_seconds', 'best_seconds'))
        writer.writerows(results)
    print(f'Results and logs: {args.output_dir}')
    return 1 if any(row[1] != 'OK' for row in results) else 0


if __name__ == '__main__':
    sys.exit(main())
