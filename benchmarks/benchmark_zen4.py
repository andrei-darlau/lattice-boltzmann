#!/usr/bin/env python3
"""Build and benchmark solvers on a Ryzen 7 7840HS / Radeon 780M."""

import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]

# Ryzen 7 7840HS
CPU_CORES = 8
CPU_THREADS = 16

# Radeon 780M. The real chip is gfx1103, but ROCm does not officially support
# it, so we run with HSA_OVERRIDE_GFX_VERSION=11.0.0 (device appears as
# gfx1100) and compile the device code for gfx1100 to match.
GPU_ARCH = 'AMD_GFX1100'
GPU_ARCH_LABEL = 'gfx1100 (via HSA_OVERRIDE_GFX_VERSION=11.0.0; real chip gfx1103)'
GPU_COMPUTE_UNITS = 12
GPU_STREAM_PROCESSORS = 768
HSA_OVERRIDE = '11.0.0'

# Test physical CPU cores and all logical threads.
THREADS = (*range(1, CPU_CORES + 1), CPU_THREADS)

# Project directory names. "cuda" uses HIP/ROCm.
SOLVERS = ('serial', 'openmp', 'cuda', 'cuda-openmp')
GPU_SOLVERS = ('cuda', 'cuda-openmp')

EXECUTABLES = {
    'serial': 'lbm_3d',
    'openmp': 'lbm_3d_openmp',
    'cuda': 'lbm_kokkos',
    'cuda-openmp': 'lbm_cuda_openmp',
}

SKIP_ALIASES = {
    'cuuda-openmp': 'cuda-openmp',
}

# Solver progress output looks like "Done 20 steps" (the trailing period is
# optional so both "Done 20 steps" and "Done 20 steps." match).
DONE_PATTERN = re.compile(
    r'^\s*Done\s+(\d+)\s+steps?\.?\s*$',
    re.IGNORECASE
)


def parse_skipped(values, parser):
    """Parse repeated --skip arguments and comma-separated solver names."""

    skipped = set()

    for value in values:
        for item in value.split(','):
            name = item.strip().lower()

            if not name:
                parser.error('--skip contains an empty solver name')

            name = SKIP_ALIASES.get(name, name)

            if name not in SOLVERS:
                parser.error(
                    f'unknown solver in --skip: {item!r}. '
                    f'Valid names: {", ".join(SOLVERS)}'
                )

            skipped.add(name)

    if skipped == set(SOLVERS):
        parser.error('cannot skip all solvers; at least one must remain')

    return skipped


def run_with_progress(command, env, log_path, label, args):
    """Run a solver, log all output, and relay its ``Done X steps`` lines."""

    start = time.perf_counter()
    returncode = None
    failure = ''

    try:
        with log_path.open('w') as log:
            with subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            ) as process:

                for line in process.stdout:
                    # Preserve complete solver output in the per-run log.
                    log.write(line)
                    log.flush()

                    # The executable itself controls the reporting interval
                    # through --progress-every. Python only relays this line.
                    match = DONE_PATTERN.match(line)
                    if match:
                        step = int(match.group(1))
                        if 0 < step <= args.steps:
                            print(
                                f'{label:12} {line.strip()}',
                                flush=True
                            )

                returncode = process.wait()

    except OSError as exc:
        failure = str(exc)

    elapsed = time.perf_counter() - start
    return returncode, elapsed, failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    # Simulation settings
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--every', type=int, default=500)

    parser.add_argument(
        '--grid',
        type=int,
        nargs=3,
        metavar=('NX', 'NY', 'NZ'),
        default=(288, 288, 672)
    )

    # Progress reporting
    parser.add_argument(
        '--progress-every',
        type=int,
        default=200,
        help='print progress every N simulation steps (default: 200)'
    )

    # Hardware / compiler settings
    parser.add_argument(
        '--hip-cxx',
        default='hipcc',
        help='ROCm HIP C++ compiler'
    )

    parser.add_argument(
        '--hip-host-threads',
        type=int,
        default=CPU_CORES,
        help='CPU host threads for HIP + OpenMP (default: 8)'
    )

    parser.add_argument(
        '--jobs',
        type=int,
        default=CPU_THREADS,
        help='parallel build jobs (default: 16)'
    )

    parser.add_argument(
        '--kokkos-source',
        type=Path,
        help='local Kokkos 4.5.01 source, to avoid fetching'
    )

    parser.add_argument(
        '--clean',
        action='store_true',
        help='delete the HIP build directories before configuring '
             '(needed after changing the GPU architecture)'
    )

    # Directories
    parser.add_argument(
        '--build-dir',
        type=Path,
        default=ROOT / 'build' / 'benchmark-zen4'
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'build' / 'benchmark-zen4-results'
    )

    # Solver skipping
    parser.add_argument(
        '--skip',
        action='append',
        default=[],
        metavar='SOLVER[,SOLVER...]',
        help=(
            'skip solvers in all stages: serial, openmp, '
            'cuda, cuda-openmp. Repeatable and comma-separated.'
        )
    )

    args = parser.parse_args()

    # The 780M (gfx1103) is not officially supported by ROCm; present it as
    # gfx1100. Set here so every child process (smoke tests and benchmarks)
    # inherits it. A value already exported in the shell takes precedence.
    os.environ.setdefault('HSA_OVERRIDE_GFX_VERSION', HSA_OVERRIDE)

    # ---------------------------------------------------------
    # Validate arguments
    # ---------------------------------------------------------

    if (
        args.steps < 1
        or args.every < 1
        or args.progress_every < 1
        or args.jobs < 1
        or args.hip_host_threads < 1
        or any(
            n < m
            for n, m in zip(args.grid, (28, 28, 64))
        )
    ):
        parser.error(
            'steps, every, progress-every, jobs and hip-host-threads '
            'must be positive; grid must be at least 28 28 64'
        )

    skipped = parse_skipped(args.skip, parser)

    args.build_dir = args.build_dir.resolve()
    args.output_dir = args.output_dir.resolve()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if any(args.output_dir.iterdir()):
        parser.error(
            'output directory must be empty; choose a fresh --output-dir'
        )

    active = [
        name for name in SOLVERS
        if name not in skipped
    ]

    # ---------------------------------------------------------
    # Configuration summary
    # ---------------------------------------------------------

    print('=' * 65)
    print('HARDWARE CONFIGURATION')
    print('=' * 65)

    print('CPU: Ryzen 7 7840HS')
    print(f'CPU physical cores: {CPU_CORES}')
    print(f'CPU logical threads: {CPU_THREADS}')

    print('GPU: Radeon 780M')
    print(f'GPU architecture: {GPU_ARCH_LABEL}')
    print(
        'HSA_OVERRIDE_GFX_VERSION: '
        f'{os.environ["HSA_OVERRIDE_GFX_VERSION"]}'
    )
    print(f'GPU Compute Units: {GPU_COMPUTE_UNITS}')
    print(f'GPU stream processors: {GPU_STREAM_PROCESSORS}')

    print(f'Build jobs: {args.jobs}')
    print(f'HIP host threads: {args.hip_host_threads}')
    print(f'OpenMP thread sweep: {THREADS}')

    print('=' * 65)

    print('\nSIMULATION CONFIGURATION')
    print(f'Grid: {args.grid[0]}x{args.grid[1]}x{args.grid[2]}')
    print(f'Steps: {args.steps}')
    print(f'Snapshot interval: {args.every}')
    print(f'Solver progress interval: {args.progress_every}')
    print(f'Runs per configuration: 3')

    print('\nSelected solvers:', ', '.join(active))

    if skipped:
        print('Skipped solvers:', ', '.join(sorted(skipped)))

    builds = {}

    # =========================================================
    # Stage 1: Build
    # =========================================================

    print('\n' + '=' * 65)
    print('STAGE 1/3: BUILD')
    print('=' * 65, flush=True)

    for index, name in enumerate(SOLVERS, 1):

        if name in skipped:
            builds[name] = None

            print(
                f'[{index}/4] {name}: SKIPPED',
                flush=True
            )
            continue

        build = args.build_dir / name

        # A cached Kokkos_ARCH_* from an earlier configure survives
        # reconfiguring and conflicts with the new one, so wipe it on request.
        if args.clean and name in GPU_SOLVERS and build.exists():
            print(f'[{index}/4] {name}: removing old build dir', flush=True)
            shutil.rmtree(build)

        configure = [
            'cmake',
            '-S', str(ROOT / name),
            '-B', str(build),
            '-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CXX_FLAGS=-march=znver4',
            '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG'
        ]

        # HIP/ROCm configuration for the Radeon 780M.
        if name in GPU_SOLVERS:
            configure += [
                '-DLBM_USE_HIP=ON',
                f'-DKokkos_ARCH_{GPU_ARCH}=ON',
                f'-DCMAKE_CXX_COMPILER={args.hip_cxx}'
            ]

        if name == 'openmp':
            configure += [
                '-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=ON'
            ]

        if name != 'serial' and args.kokkos_source:
            configure += [
                f'-DFETCHCONTENT_SOURCE_DIR_KOKKOS='
                f'{args.kokkos_source.resolve()}'
            ]

        log_path = args.output_dir / f'build-{name}.log'

        with log_path.open('w') as log:
            try:
                print(
                    f'[{index}/4] {name}: configuring...',
                    flush=True
                )

                subprocess.run(
                    configure,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True
                )

                print(
                    f'[{index}/4] {name}: compiling...',
                    flush=True
                )

                subprocess.run(
                    [
                        'cmake',
                        '--build',
                        str(build),
                        '--parallel',
                        str(args.jobs)
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True
                )

                builds[name] = build / EXECUTABLES[name]

                print(
                    f'[{index}/4] {name}: BUILD SUCCESS',
                    flush=True
                )

            except (subprocess.CalledProcessError, OSError) as exc:
                builds[name] = None

                print(
                    f'{name} BUILD FAILED: {exc}',
                    file=sys.stderr,
                    flush=True
                )

                print(f'Build log: {log_path}', flush=True)

    # =========================================================
    # Stage 2: Smoke tests
    # =========================================================

    print('\n' + '=' * 65)
    print('STAGE 2/3: SMOKE TESTS')
    print('=' * 65, flush=True)

    smoke_failed = False

    for index, name in enumerate(SOLVERS, 1):

        if name in skipped:
            print(
                f'[{index}/4] {name}: SKIPPED',
                flush=True
            )
            continue

        if builds[name] is None:
            print(
                f'[{index}/4] {name}: SKIPPED (BUILD FAILED)',
                flush=True
            )

            smoke_failed = True
            continue

        print(
            f'[{index}/4] {name}: running one-step test...',
            flush=True
        )

        env = os.environ.copy()

        env.update(
            OMP_NUM_THREADS='1',
            OMP_DYNAMIC='FALSE',
            OMP_PROC_BIND='FALSE'
        )

        log_path = args.output_dir / f'smoke-{name}.log'

        failure = ''

        with tempfile.TemporaryDirectory(
            prefix=f'smoke-{name}-',
            dir=args.output_dir
        ) as output:

            command = [
                str(builds[name]),
                '--nx', '28',
                '--ny', '28',
                '--nz', '64',
                '--steps', '1',
                '--every', '1',
                '--progress-every', str(args.progress_every),
                '--out', output
            ]

            if name == 'openmp':
                command.append('--kokkos-num-threads=1')

            with log_path.open('w') as log:
                try:
                    result = subprocess.run(
                        command,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT
                    )

                    if result.returncode:
                        failure = f'exit {result.returncode}'

                except OSError as exc:
                    failure = str(exc)

        if failure:
            print(
                f'[{index}/4] {name}: FAILED ({failure})',
                flush=True
            )

            print(f'Log: {log_path}', flush=True)
            smoke_failed = True

        else:
            print(
                f'[{index}/4] {name}: PASSED',
                flush=True
            )

    if smoke_failed:
        print(
            '\nBuild or smoke test failed; benchmark stopped.',
            file=sys.stderr,
            flush=True
        )

        return 1

    # =========================================================
    # Stage 3: Benchmark
    # =========================================================

    cases = (
        [('serial', 'serial', None)]
        + [
            (f'openmp-{n}', 'openmp', n)
            for n in THREADS
        ]
        + [
            ('hip', 'cuda', None),
            ('hip-openmp', 'cuda-openmp', args.hip_host_threads)
        ]
    )

    results = []

    nx, ny, nz = args.grid

    print('\n' + '=' * 65)
    print('STAGE 3/3: BENCHMARK')
    print('=' * 65, flush=True)

    print(
        f'Grid: {nx}x{ny}x{nz} | '
        f'Steps: {args.steps} | '
        f'Snapshots: every {args.every} steps | '
        f'Solver progress: every {args.progress_every} steps | '
        '3 runs per configuration',
        flush=True
    )

    print(
        'Wall time includes initialization and snapshots; lower is better.\n',
        flush=True
    )

    for label, name, threads in cases:

        if name in skipped:
            results.append(
                (label, 'SKIPPED', '', '', '', '')
            )

            print(
                f'\n{label}: SKIPPED',
                flush=True
            )

            continue

        executable = builds[name]

        if executable is None:
            results.append(
                (label, 'BUILD FAILED', '', '', '', '')
            )

            print(
                f'\n{label}: BUILD FAILED',
                flush=True
            )

            continue

        samples = []
        failure = ''

        print('\n' + '-' * 65)
        print(f'BENCHMARK: {label}')
        print(f'CPU threads: {threads if threads is not None else "default"}')
        print('-' * 65, flush=True)

        for trial in range(1, 4):

            print(
                f'\n{label}: run {trial}/3 starting...',
                flush=True
            )

            env = os.environ.copy()

            if threads is not None:
                env.update(
                    OMP_NUM_THREADS=str(threads),
                    OMP_DYNAMIC='FALSE',
                    OMP_PROC_BIND='FALSE'
                )

            with tempfile.TemporaryDirectory(
                prefix=f'{label}-{trial}-',
                dir=args.output_dir
            ) as output:

                command = [
                    str(executable),
                    '--nx', str(nx),
                    '--ny', str(ny),
                    '--nz', str(nz),
                    '--steps', str(args.steps),
                    '--every', str(args.every),
                    '--progress-every', str(args.progress_every),
                    '--out', output
                ]

                if name == 'openmp':
                    command.append(
                        f'--kokkos-num-threads={threads}'
                    )

                log_path = (
                    args.output_dir /
                    f'{label}-{trial}.log'
                )

                returncode, elapsed, process_error = (
                    run_with_progress(
                        command=command,
                        env=env,
                        log_path=log_path,
                        label=label,
                        args=args
                    )
                )

                if process_error:
                    failure = process_error

                elif returncode:
                    failure = (
                        f'exit {returncode}, '
                        f'see {log_path.name}'
                    )

                if failure:
                    break

                samples.append(elapsed)

            print(
                f'{label}: run {trial}/3 completed in '
                f'{elapsed:.3f} seconds',
                flush=True
            )

        if failure:
            results.append(
                (
                    label,
                    'FAILED: ' + failure,
                    '',
                    '',
                    '',
                    ''
                )
            )

            print(
                f'\n{label}: FAILED: {failure}',
                flush=True
            )

        else:
            best = min(samples)

            results.append(
                (
                    label,
                    'OK',
                    *(f'{x:.6f}' for x in samples),
                    f'{best:.6f}'
                )
            )

            print(
                f'\n{label}: BEST TIME: {best:.3f} seconds',
                flush=True
            )

    # =========================================================
    # Save results
    # =========================================================

    results_path = args.output_dir / 'results.csv'

    with results_path.open('w', newline='') as file:
        writer = csv.writer(file)

        writer.writerow((
            'version',
            'status',
            'run_1_seconds',
            'run_2_seconds',
            'run_3_seconds',
            'best_seconds'
        ))

        writer.writerows(results)

    # =========================================================
    # Final summary
    # =========================================================

    print('\n' + '=' * 65)
    print('BENCHMARK SUMMARY')
    print('=' * 65)

    for label, status, *times in results:
        if status == 'OK':
            print(
                f'{label:15} {status:10} '
                f'best: {times[-1]} seconds'
            )
        else:
            print(f'{label:15} {status}')

    print('=' * 65)
    print(f'Results CSV: {results_path}')
    print(f'Logs directory: {args.output_dir}')

    # Skipped configurations are intentional, not failures.
    return 1 if any(
        row[1] not in ('OK', 'SKIPPED')
        for row in results
    ) else 0


if __name__ == '__main__':
    sys.exit(main())
