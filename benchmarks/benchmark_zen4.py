#!/usr/bin/env python3
"""Build and benchmark Zen 4 / Radeon 780M solvers at -O0, then retest the top 3 at -O3."""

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

# Radeon 780M. The physical device is gfx1103; the benchmark defaults to the
# existing gfx1100 compatibility override unless --native-gfx1100 is selected.
GPU_ARCH = 'AMD_GFX1100'
GPU_COMPUTE_UNITS = 12
GPU_STREAM_PROCESSORS = 768
HSA_OVERRIDE = '11.0.0'

# Test physical CPU cores and all logical threads.
THREADS = (*range(1, CPU_CORES + 1), CPU_THREADS)

# The Zen 4 matrix intentionally excludes native CUDA, MPI and ROCm-SIMD.
SOLVERS = (
    'serial',
    'serial-SIMD',
    'openmp',
    'openmp-SIMD',
    'kokkos',
    'kokkos-SIMD',
    'kokkos-openmp',
    'kokkos-openmp-SIMD',
    'rocm',
)
OPENMP_SOLVERS = ('openmp', 'openmp-SIMD')
GPU_SOLVERS = (
    'kokkos', 'kokkos-SIMD',
    'kokkos-openmp', 'kokkos-openmp-SIMD',
    'rocm',
)
KOKKOS_GPU_SOLVERS = (
    'kokkos', 'kokkos-SIMD',
    'kokkos-openmp', 'kokkos-openmp-SIMD',
)
ROCM_SOLVERS = ('rocm',)

EXECUTABLES = {
    'serial': 'lbm_3d',
    'serial-SIMD': 'lbm_3d',
    'openmp': 'lbm_3d_openmp',
    'openmp-SIMD': 'lbm_3d_openmp',
    'kokkos': 'lbm_kokkos',
    'kokkos-SIMD': 'lbm_kokkos',
    'kokkos-openmp': 'lbm_cuda_openmp',
    'kokkos-openmp-SIMD': 'lbm_cuda_openmp',
    'rocm': 'lbm_rocm',
}

SKIP_ALIASES = {
    'cuda': 'kokkos',
    'cuda-simd': 'kokkos-SIMD',
    'cuda-openmp': 'kokkos-openmp',
    'cuda-openmp-simd': 'kokkos-openmp-SIMD',
    'hip': 'rocm',
}

STEP_TIME_PATTERN = re.compile(r'^Time stepping: ([0-9.eE+-]+) s\b')
DONE_PATTERN = re.compile(r'^\s*Done\s+(\d+)\s+steps?\.?\s*$', re.IGNORECASE)
O3_TOP_CASES = 3


def read_step_time(log_path):
    with log_path.open() as log:
        for line in log:
            match = STEP_TIME_PATTERN.match(line)
            if match:
                return float(match[1])
    raise ValueError(f'No solver time in {log_path.name}')


def parse_skipped(values, parser):
    """Parse repeated --skip arguments and comma-separated solver names."""
    skipped = set()
    for value in values:
        for item in value.split(','):
            name = item.strip().lower()
            if not name:
                parser.error('--skip contains an empty solver name')
            name = SKIP_ALIASES.get(name, name)
            name = next((solver for solver in SOLVERS if solver.lower() == name), name)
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
    """Run a solver, save complete output, and relay progress messages."""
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
                bufsize=1,
            ) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    match = DONE_PATTERN.match(line)
                    if match:
                        step = int(match[1])
                        if 0 < step <= args.steps:
                            print(f'{label:20} {line.strip()}', flush=True)
                returncode = process.wait()
    except OSError as exc:
        failure = str(exc)
    return returncode, time.perf_counter() - start, failure


def make_configure_command(name, build, args, optimization):
    """Create a CMake configure command for the requested optimization level."""
    configure = [
        'cmake',
        '-S', str(ROOT / name),
        '-B', str(build),
        '-DCMAKE_BUILD_TYPE=Release',
        f'-DCMAKE_CXX_FLAGS=-march={args.cpu_arch}',
        f'-DCMAKE_CXX_FLAGS_RELEASE=-O{optimization} -DNDEBUG',
    ]

    if name in GPU_SOLVERS:
        configure += [
            f'-DCMAKE_HIP_FLAGS=-march={args.cpu_arch}',
            f'-DCMAKE_HIP_FLAGS_RELEASE=-O{optimization} -DNDEBUG',
        ]
    if name in ROCM_SOLVERS:
        configure.append('-DCMAKE_HIP_ARCHITECTURES=gfx1100')
    if name in KOKKOS_GPU_SOLVERS:
        configure += [
            '-DLBM_USE_HIP=ON',
            f'-DKokkos_ARCH_{GPU_ARCH}=ON',
            f'-DCMAKE_CXX_COMPILER={args.hip_cxx}',
        ]
    if name in OPENMP_SOLVERS:
        configure.append('-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=ON')
    if name not in ('serial', *ROCM_SOLVERS) and args.kokkos_source:
        configure.append(
            f'-DFETCHCONTENT_SOURCE_DIR_KOKKOS={args.kokkos_source.resolve()}'
        )
    return configure


def build_solver(name, args, output_dir, optimization):
    """Configure and build one project. Return (executable, error)."""
    if optimization == 0:
        build = args.build_dir / name
        if args.clean and name in GPU_SOLVERS and build.exists():
            shutil.rmtree(build)
    else:
        # Use a separate, freshly configured tree so O3 never mutates the O0 build.
        build = args.build_dir / 'O3' / name
        if build.exists():
            shutil.rmtree(build)

    log_path = output_dir / f'build-O{optimization}-{name}.log'
    configure = make_configure_command(name, build, args, optimization)
    print(f'{name}: configuring O{optimization}...', flush=True)
    try:
        with log_path.open('w') as log:
            subprocess.run(configure, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f'{name}: compiling O{optimization}...', flush=True)
            subprocess.run(
                ['cmake', '--build', str(build), '--parallel', str(args.jobs)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    except (subprocess.CalledProcessError, OSError) as exc:
        return None, str(exc)

    return build / EXECUTABLES[name], ''


def make_environment(threads):
    env = os.environ.copy()
    if threads is not None:
        env.update(
            OMP_NUM_THREADS=str(threads),
            OMP_DYNAMIC='FALSE',
            OMP_PROC_BIND='FALSE',
        )
    return env


def make_solver_command(executable, name, threads, nx, ny, nz, steps, every,
                        progress_every, output):
    command = [
        str(executable),
        '--nx', str(nx), '--ny', str(ny), '--nz', str(nz),
        '--steps', str(steps), '--every', str(every),
        '--progress-every', str(progress_every), '--out', str(output),
    ]
    if name in OPENMP_SOLVERS:
        command.append(f'--kokkos-num-threads={threads}')
    return command


def smoke_test(executable, name, threads, args, output_dir, tag):
    env = make_environment(threads)
    log_path = output_dir / f'smoke-{tag}-{name}.log'
    with tempfile.TemporaryDirectory(prefix=f'smoke-{tag}-{name}-', dir=output_dir) as output:
        command = make_solver_command(
            executable, name, threads, 28, 28, 64, 1, 1,
            args.progress_every, output,
        )
        try:
            with log_path.open('w') as log:
                result = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            if result.returncode:
                return False, f'exit {result.returncode} (see {log_path.name})'
        except OSError as exc:
            return False, str(exc)
    return True, ''


def run_case(label, name, threads, executable, args, output_dir, optimization):
    samples = []
    solver_times = []
    failure = ''
    env = make_environment(threads)
    nx, ny, nz = args.grid

    print('\n' + '-' * 68)
    print(f'BENCHMARK O{optimization}: {label}')
    print(f'CPU threads: {threads if threads is not None else "default"}')
    print('-' * 68, flush=True)

    for trial in range(1, 4):
        print(f'{label}: O{optimization} run {trial}/3 starting...', flush=True)
        with tempfile.TemporaryDirectory(
            prefix=f'O{optimization}-{label}-{trial}-', dir=output_dir
        ) as output:
            log_path = output_dir / f'O{optimization}-{label}-{trial}.log'
            command = make_solver_command(
                executable, name, threads, nx, ny, nz,
                args.steps, args.every, args.progress_every, output,
            )
            returncode, elapsed, process_error = run_with_progress(
                command, env, log_path, f'{label}/O{optimization}', args
            )
            if process_error:
                failure = process_error
            elif returncode:
                failure = f'exit {returncode}, see {log_path.name}'
            if failure:
                break
            try:
                solver_times.append(read_step_time(log_path))
            except (ValueError, OSError) as exc:
                failure = str(exc)
                break
            samples.append(elapsed)
        print(
            f'{label}: O{optimization} run {trial}/3 completed in {elapsed:.3f} seconds',
            flush=True,
        )

    row = {
        'optimization': f'O{optimization}',
        'rank': '',
        'case': label,
        'solver': name,
        'threads': threads if threads is not None else 'default',
        'status': 'OK' if not failure and len(samples) == 3 else f'FAILED: {failure}',
        'runs': samples,
        'best_wall_seconds': '',
        'solver_seconds': '',
        'speedup_vs_serial_wall': '',
        'solver_speedup_vs_O0_same_case': '',
        'solver_improvement_vs_O0_percent': '',
    }
    if row['status'] == 'OK':
        best_index = min(range(len(samples)), key=samples.__getitem__)
        row['best_wall_seconds'] = samples[best_index]
        row['solver_seconds'] = solver_times[best_index]
    return row


def make_cases(args):
    return (
        [('serial', 'serial', None), ('serial-SIMD', 'serial-SIMD', None)]
        + [(f'openmp-{n}', 'openmp', n) for n in THREADS]
        + [(f'openmp-SIMD-{n}', 'openmp-SIMD', n) for n in THREADS]
        + [
            ('kokkos', 'kokkos', None),
            ('kokkos-SIMD', 'kokkos-SIMD', None),
            ('kokkos-openmp', 'kokkos-openmp', args.hip_host_threads),
            ('kokkos-openmp-SIMD', 'kokkos-openmp-SIMD', args.hip_host_threads),
            ('rocm', 'rocm', None),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--every', type=int, default=500)
    parser.add_argument(
        '--grid', type=int, nargs=3, metavar=('NX', 'NY', 'NZ'),
        default=(288, 288, 672),
    )
    parser.add_argument('--progress-every', type=int, default=200)
    parser.add_argument('--cpu-arch', default='znver4')
    parser.add_argument('--hip-cxx', default='hipcc')
    parser.add_argument(
        '--native-gfx1100', action='store_true',
        help='use a physical gfx1100 GPU without the Radeon 780M override',
    )
    parser.add_argument('--hip-host-threads', type=int, default=CPU_CORES)
    parser.add_argument('--jobs', type=int, default=CPU_THREADS)
    parser.add_argument('--kokkos-source', type=Path)
    parser.add_argument(
        '--clean', action='store_true',
        help='delete normal HIP build directories before configuring',
    )
    parser.add_argument(
        '--build-dir', type=Path, default=ROOT / 'build' / 'benchmark-zen4',
    )
    parser.add_argument(
        '--output-dir', type=Path, default=ROOT / 'build' / 'benchmark-zen4-results',
    )
    parser.add_argument(
        '--skip', action='append', default=[], metavar='SOLVER[,SOLVER...]',
        help=f'skip solvers in all stages: {", ".join(SOLVERS)}',
    )
    args = parser.parse_args()

    # The 780M (gfx1103) is not officially supported by all ROCm combinations;
    # default to the existing gfx1100 compatibility override. An exported
    # HSA_OVERRIDE_GFX_VERSION in the shell takes precedence.
    if args.native_gfx1100:
        os.environ.pop('HSA_OVERRIDE_GFX_VERSION', None)
    else:
        os.environ.setdefault('HSA_OVERRIDE_GFX_VERSION', HSA_OVERRIDE)

    if (
        args.steps < 1 or args.every < 1 or args.progress_every < 1
        or args.jobs < 1 or args.hip_host_threads < 1
        or any(n < m for n, m in zip(args.grid, (28, 28, 64)))
    ):
        parser.error(
            'steps, every, progress-every, jobs and hip-host-threads must be '
            'positive; grid must be at least 28 28 64'
        )

    skipped = parse_skipped(args.skip, parser)
    args.build_dir = args.build_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error('output directory must be empty; choose a fresh --output-dir')

    active = [name for name in SOLVERS if name not in skipped]
    print('=' * 68)
    print('HARDWARE CONFIGURATION')
    print('=' * 68)
    print('CPU: Ryzen 7 7840HS')
    print(f'CPU physical cores: {CPU_CORES}')
    print(f'CPU logical threads: {CPU_THREADS}')
    if args.native_gfx1100:
        print('GPU target: native gfx1100')
    else:
        print('GPU: Radeon 780M (gfx1103)')
        print(
            'GPU target: gfx1100, '
            f'HSA_OVERRIDE_GFX_VERSION={os.environ["HSA_OVERRIDE_GFX_VERSION"]}'
        )
        print(f'GPU Compute Units: {GPU_COMPUTE_UNITS}')
        print(f'GPU stream processors: {GPU_STREAM_PROCESSORS}')
    print(f'Host architecture: -march={args.cpu_arch}')
    print('Normal homework benchmark: -O0')
    print('Follow-up optimization pass: top 3 distinct solver projects rebuilt with -O3')
    print(f'Build jobs: {args.jobs}')
    print(f'HIP host threads: {args.hip_host_threads}')
    print(f'OpenMP thread sweep: {THREADS}')
    print('=' * 68)
    print('\nSIMULATION CONFIGURATION')
    print(f'Grid: {args.grid[0]}x{args.grid[1]}x{args.grid[2]}')
    print(f'Steps: {args.steps}')
    print(f'Snapshot interval: {args.every}')
    print(f'Solver progress interval: {args.progress_every}')
    print('Measured runs per configuration and optimization level: 3')
    print('Selected solvers:', ', '.join(active))
    if skipped:
        print('Skipped solvers:', ', '.join(sorted(skipped)))

    # ------------------------------------------------------------------
    # Stage 1: build all selected projects with homework-required -O0.
    # ------------------------------------------------------------------
    print('\n' + '=' * 68)
    print('STAGE 1/5: BUILD O0 BASELINES')
    print('=' * 68, flush=True)
    builds = {}
    build_errors = {}
    for index, name in enumerate(SOLVERS, 1):
        if name in skipped:
            builds[name] = None
            print(f'[{index}/{len(SOLVERS)}] {name}: SKIPPED', flush=True)
            continue
        executable, error = build_solver(name, args, args.output_dir, 0)
        builds[name] = executable
        build_errors[name] = error
        if error:
            print(f'{name}: O0 BUILD FAILED: {error}', file=sys.stderr, flush=True)
        else:
            print(f'[{index}/{len(SOLVERS)}] {name}: O0 BUILD SUCCESS', flush=True)

    # ------------------------------------------------------------------
    # Stage 2: smoke-test all O0 builds.
    # ------------------------------------------------------------------
    print('\n' + '=' * 68)
    print('STAGE 2/5: SMOKE TEST O0 BUILDS')
    print('=' * 68, flush=True)
    smoke_failed = False
    for index, name in enumerate(SOLVERS, 1):
        if name in skipped:
            print(f'[{index}/{len(SOLVERS)}] {name}: SKIPPED', flush=True)
            continue
        if builds[name] is None:
            print(f'[{index}/{len(SOLVERS)}] {name}: SKIPPED (BUILD FAILED)', flush=True)
            smoke_failed = True
            continue
        ok, error = smoke_test(builds[name], name, 1, args, args.output_dir, 'O0')
        if ok:
            print(f'[{index}/{len(SOLVERS)}] {name}: PASSED', flush=True)
        else:
            print(f'[{index}/{len(SOLVERS)}] {name}: FAILED ({error})', flush=True)
            smoke_failed = True
    if smoke_failed:
        print('\nO0 build or smoke test failed; benchmark stopped.', file=sys.stderr)
        return 1

    # ------------------------------------------------------------------
    # Stage 3: normal O0 benchmark.
    # ------------------------------------------------------------------
    print('\n' + '=' * 68)
    print('STAGE 3/5: HOMEWORK BENCHMARK (-O0)')
    print('=' * 68, flush=True)
    print(
        f'Grid: {args.grid[0]}x{args.grid[1]}x{args.grid[2]} | '
        f'Steps: {args.steps} | snapshots every {args.every} | '
        f'progress every {args.progress_every} | 3 runs per case',
        flush=True,
    )
    cases = make_cases(args)
    o0_results = []
    for label, name, threads in cases:
        if name in skipped:
            o0_results.append({
                'optimization': 'O0', 'rank': '', 'case': label, 'solver': name,
                'threads': threads if threads is not None else 'default',
                'status': 'SKIPPED', 'runs': [], 'best_wall_seconds': '',
                'solver_seconds': '', 'speedup_vs_serial_wall': '',
                'solver_speedup_vs_O0_same_case': '',
                'solver_improvement_vs_O0_percent': '',
            })
            print(f'{label}: SKIPPED', flush=True)
            continue
        o0_results.append(
            run_case(label, name, threads, builds[name], args, args.output_dir, 0)
        )

    successful_o0 = [row for row in o0_results if row['status'] == 'OK']
    serial_row = next(
        (row for row in o0_results if row['case'] == 'serial' and row['status'] == 'OK'),
        None,
    )
    serial_wall = serial_row['best_wall_seconds'] if serial_row else None
    if serial_wall:
        for row in successful_o0:
            row['speedup_vs_serial_wall'] = serial_wall / row['best_wall_seconds']

    # Rank by the timed solver phase, not by initialization/output wall time.
    # Keep only the fastest thread-count configuration for each solver project:
    # e.g. openmp-SIMD-8 and openmp-SIMD-16 are two thread settings of the
    # same implementation, not two distinct implementations to optimize.
    ranked_o0 = sorted(
        successful_o0,
        key=lambda row: (row['solver_seconds'], row['case']),
    )
    top_o0 = []
    selected_solvers = set()
    for row in ranked_o0:
        if row['solver'] in selected_solvers:
            continue
        top_o0.append(row)
        selected_solvers.add(row['solver'])
        if len(top_o0) == O3_TOP_CASES:
            break

    print(
        '\nTop O0 cases selected for the O3 follow-up '
        '(fastest thread count per distinct solver project):'
    )
    for rank, row in enumerate(top_o0, 1):
        row['rank'] = rank
        print(
            f'  {rank}. {row["case"]}: '
            f'{row["solver_seconds"]:.6f} s solver, '
            f'{row["best_wall_seconds"]:.6f} s wall',
            flush=True,
        )
    if not top_o0:
        print('No successful O0 cases; nothing can be rebuilt with O3.', flush=True)

    # ------------------------------------------------------------------
    # Stage 4: compile only the unique projects needed by the top 3 cases.
    # ------------------------------------------------------------------
    print('\n' + '=' * 68)
    print('STAGE 4/5: BUILD TOP CASES WITH -O3')
    print('=' * 68, flush=True)
    top_projects = list(dict.fromkeys(row['solver'] for row in top_o0))
    o3_builds = {}
    o3_build_errors = {}
    for name in top_projects:
        executable, error = build_solver(name, args, args.output_dir, 3)
        o3_builds[name] = executable
        o3_build_errors[name] = error
        if error:
            print(f'{name}: O3 BUILD FAILED: {error}', file=sys.stderr, flush=True)
        else:
            print(f'{name}: O3 BUILD SUCCESS', flush=True)

    # Smoke-test each unique O3 executable before the timed rerun.
    print('\n' + '=' * 68)
    print('STAGE 4B/5: SMOKE TEST O3 BUILDS')
    print('=' * 68, flush=True)
    o3_smoke_errors = {}
    for name in top_projects:
        if o3_builds[name] is None:
            o3_smoke_errors[name] = o3_build_errors[name]
            continue
        selected = next(row for row in top_o0 if row['solver'] == name)
        threads = None if selected['threads'] == 'default' else int(selected['threads'])
        ok, error = smoke_test(
            o3_builds[name], name, threads, args, args.output_dir, 'O3'
        )
        if not ok:
            o3_smoke_errors[name] = error
            print(f'{name}: O3 SMOKE TEST FAILED ({error})', flush=True)
        else:
            print(f'{name}: O3 SMOKE TEST PASSED', flush=True)

    # ------------------------------------------------------------------
    # Stage 5: rerun exactly the selected cases with the O3 executables.
    # ------------------------------------------------------------------
    print('\n' + '=' * 68)
    print('STAGE 5/5: RERUN TOP CASES WITH -O3')
    print('=' * 68, flush=True)
    o3_results = []
    o0_by_case = {row['case']: row for row in o0_results}
    for rank, base in enumerate(top_o0, 1):
        name = base['solver']
        label = base['case']
        threads = None if base['threads'] == 'default' else int(base['threads'])
        if name in o3_smoke_errors or o3_builds.get(name) is None:
            row = {
                'optimization': 'O3', 'rank': rank, 'case': label, 'solver': name,
                'threads': base['threads'],
                'status': f'BUILD/SMOKE FAILED: {o3_smoke_errors.get(name, "unknown error")}',
                'runs': [], 'best_wall_seconds': '', 'solver_seconds': '',
                'speedup_vs_serial_wall': '',
                'solver_speedup_vs_O0_same_case': '',
                'solver_improvement_vs_O0_percent': '',
            }
        else:
            row = run_case(
                label, name, threads, o3_builds[name], args, args.output_dir, 3
            )
            row['rank'] = rank
            if row['status'] == 'OK' and base['solver_seconds']:
                row['solver_speedup_vs_O0_same_case'] = (
                    base['solver_seconds'] / row['solver_seconds']
                )
                row['solver_improvement_vs_O0_percent'] = (
                    (base['solver_seconds'] - row['solver_seconds'])
                    / base['solver_seconds'] * 100.0
                )
        o3_results.append(row)

    # ------------------------------------------------------------------
    # Save both phases to one CSV.
    # ------------------------------------------------------------------
    results_path = args.output_dir / 'results.csv'
    columns = [
        'optimization', 'rank', 'case', 'solver', 'threads', 'status',
        'run_1_wall_seconds', 'run_2_wall_seconds', 'run_3_wall_seconds',
        'best_wall_seconds', 'solver_seconds_on_best_wall_run',
        'speedup_vs_serial_wall', 'solver_speedup_vs_O0_same_case',
        'solver_improvement_vs_O0_percent',
    ]
    with results_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in [*o0_results, *o3_results]:
            runs = row['runs']
            writer.writerow({
                'optimization': row['optimization'],
                'rank': row['rank'],
                'case': row['case'],
                'solver': row['solver'],
                'threads': row['threads'],
                'status': row['status'],
                'run_1_wall_seconds': f'{runs[0]:.6f}' if len(runs) > 0 else '',
                'run_2_wall_seconds': f'{runs[1]:.6f}' if len(runs) > 1 else '',
                'run_3_wall_seconds': f'{runs[2]:.6f}' if len(runs) > 2 else '',
                'best_wall_seconds': (
                    f'{row["best_wall_seconds"]:.6f}'
                    if row['best_wall_seconds'] != '' else ''
                ),
                'solver_seconds_on_best_wall_run': (
                    f'{row["solver_seconds"]:.6f}'
                    if row['solver_seconds'] != '' else ''
                ),
                'speedup_vs_serial_wall': (
                    f'{row["speedup_vs_serial_wall"]:.3f}'
                    if row['speedup_vs_serial_wall'] != '' else ''
                ),
                'solver_speedup_vs_O0_same_case': (
                    f'{row["solver_speedup_vs_O0_same_case"]:.3f}'
                    if row['solver_speedup_vs_O0_same_case'] != '' else ''
                ),
                'solver_improvement_vs_O0_percent': (
                    f'{row["solver_improvement_vs_O0_percent"]:.2f}'
                    if row['solver_improvement_vs_O0_percent'] != '' else ''
                ),
            })

    # ------------------------------------------------------------------
    # Final summaries.
    # ------------------------------------------------------------------
    print('\n' + '=' * 68)
    print('O0 HOMEWORK BENCHMARK SUMMARY')
    print('=' * 68)
    for row in o0_results:
        if row['status'] == 'OK':
            speedup = (
                f' | {row["speedup_vs_serial_wall"]:.3f}x vs serial'
                if row['speedup_vs_serial_wall'] != '' else ''
            )
            print(
                f'{row["case"]:22} OK         '
                f'best wall {row["best_wall_seconds"]:.6f} s | '
                f'solver {row["solver_seconds"]:.6f} s{speedup}'
            )
        else:
            print(f'{row["case"]:22} {row["status"]}')

    print('\n' + '=' * 68)
    print('TOP-3 DISTINCT SOLVER O3 FOLLOW-UP')
    print('=' * 68)
    for base, optimized in zip(top_o0, o3_results):
        if optimized['status'] == 'OK':
            print(
                f'{base["rank"]}. {base["case"]:20} '
                f'O0 {base["solver_seconds"]:.6f} s -> '
                f'O3 {optimized["solver_seconds"]:.6f} s | '
                f'{optimized["solver_speedup_vs_O0_same_case"]:.3f}x | '
                f'{optimized["solver_improvement_vs_O0_percent"]:+.2f}%'
            )
        else:
            print(f'{base["rank"]}. {base["case"]:20} {optimized["status"]}')
    print('=' * 68)
    print(f'Results CSV: {results_path}')
    print(f'Logs directory: {args.output_dir}')
    print('O0 build trees were retained; O3 builds are under build-dir/O3/.')

    return 1 if any(
        row['status'] != 'OK' for row in o0_results if row['status'] != 'SKIPPED'
    ) or any(row['status'] != 'OK' for row in o3_results) else 0


if __name__ == '__main__':
    sys.exit(main())
