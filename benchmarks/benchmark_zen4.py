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
    parser.add_argument('--progress-every', '--progress_every', type=int, default=100,
                        help='print progress every N steps, 0 disables progress')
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
    if args.progress_every < 0 or args.steps < 1 or args.every < 1 or args.jobs < 1 or args.gpu_threads < 1 or any(n < m for n, m in zip(args.grid, (28, 28, 64))):
        parser.error('steps, every and jobs must be positive; grid must be at least 28 28 64')
    args.build_dir = args.build_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error('output directory must be empty; choose a fresh --output-dir')

    builds = {}
    names = ('serial', 'openmp', 'kokkos', 'kokkos-openmp')
    print('Stage 1/3: build', flush=True)
    for index, name in enumerate(names, 1):
        build = args.build_dir / name
        configure = ['cmake', '-S', str(ROOT / name), '-B', str(build),
                     '-DCMAKE_BUILD_TYPE=Debug', '-DCMAKE_CXX_FLAGS=-march=znver4',
                     '-DCMAKE_CXX_FLAGS_DEBUG=-O0 -g']
        if name in ('kokkos', 'kokkos-openmp'):
            configure += ['-DLBM_USE_HIP=ON', '-DKokkos_ARCH_AMD_GFX1103=ON',
                          f'-DCMAKE_CXX_COMPILER={args.hip_cxx}']
        if name == 'openmp':
            configure += ['-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=ON']
        if name != 'serial' and args.kokkos_source:
            configure += [f'-DFETCHCONTENT_SOURCE_DIR_KOKKOS={args.kokkos_source.resolve()}']
        log_path = args.output_dir / f'build-{name}.log'
        with log_path.open('w') as log:
            try:
                print(f'  [{index}/4] {name}: configuring (log: {log_path})', flush=True)
                subprocess.run(configure, stdout=log, stderr=subprocess.STDOUT, check=True)
                print(f'  [{index}/4] {name}: compiling', flush=True)
                subprocess.run(['cmake', '--build', str(build), '--parallel', str(args.jobs)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                builds[name] = build / {'serial': 'lbm_3d', 'openmp': 'lbm_3d_openmp',
                                        'kokkos': 'lbm_kokkos', 'kokkos-openmp': 'lbm_cuda_openmp'}[name]
                print(f'  [{index}/4] {name}: built', flush=True)
            except (subprocess.CalledProcessError, OSError) as exc:
                builds[name] = None
                print(f'{name} build failed: {exc}; see {log_path}', file=sys.stderr, flush=True)

    print('Stage 2/3: one-step smoke runs', flush=True)
    smoke_failed = False
    for index, name in enumerate(names, 1):
        if builds[name] is None:
            print(f'  [{index}/4] {name}: skipped (build failed)', flush=True)
            smoke_failed = True
            continue
        print(f'  [{index}/4] {name}: running', flush=True)
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE')
        log_path = args.output_dir / f'smoke-{name}.log'
        with tempfile.TemporaryDirectory(prefix=f'smoke-{name}-', dir=args.output_dir) as output:
            command = [str(builds[name]), '--nx', '28', '--ny', '28', '--nz', '64',
                       '--steps', '1', '--every', '1', '--out', output]
            if name == 'openmp':
                command.append('--kokkos-num-threads=1')
            with log_path.open('w') as log:
                try:
                    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    failure = f'exit {result.returncode}' if result.returncode else ''
                except OSError as exc:
                    failure = str(exc)
        if failure:
            print(f'  [{index}/4] {name}: FAILED ({failure}, see {log_path})', flush=True)
            smoke_failed = True
        else:
            print(f'  [{index}/4] {name}: passed', flush=True)
    if smoke_failed:
        print('Build or smoke run failed; benchmark stopped.', file=sys.stderr, flush=True)
        return 1

    cases = [('serial', 'serial', None)] + [(f'openmp-{n}', 'openmp', n) for n in THREADS] + [
        ('hip', 'kokkos', None), ('hip-openmp', 'kokkos-openmp', args.gpu_threads)]
    results = []
    nx, ny, nz = args.grid
    print('Stage 3/3: benchmark', flush=True)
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
            print(f'{label:12} run {trial}/3: starting', flush=True)
            env = os.environ.copy()
            if threads is not None:
                env.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE')
            with tempfile.TemporaryDirectory(prefix=f'{label}-{trial}-', dir=args.output_dir) as output:
                command = [str(executable), '--nx', str(nx), '--ny', str(ny), '--nz', str(nz),
                           '--steps', str(args.steps), '--every', str(args.every),
                           '--progress-every', str(args.progress_every), '--out', output]
                if name == 'openmp':
                    command.append(f'--kokkos-num-threads={threads}')
                log_path = args.output_dir / f'{label}-{trial}.log'
                start = time.perf_counter()
                with log_path.open('w') as log:
                    try:
                        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                              stderr=subprocess.STDOUT, text=True) as process:
                            for line in process.stdout:
                                log.write(line)
                                log.flush()
                                print(line, end='', flush=True)
                            returncode = process.wait()
                    except OSError as exc:
                        failure = str(exc)
                        break
                elapsed = time.perf_counter() - start
                if returncode:
                    failure = f'exit {returncode}, see {log_path.name}'
                    break
                samples.append(elapsed)
            print(f'{label:12} run {trial}/3: {elapsed:.3f} s', flush=True)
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
