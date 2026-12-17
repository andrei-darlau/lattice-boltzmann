#!/usr/bin/env python3
"""Compare original and -SIMD CMake projects. Run --help for build/run controls."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TARGETS = dict(openmp="lbm_3d_openmp", cuda="lbm_cuda", rocm="lbm_rocm",
               kokkos="lbm_kokkos", **{"kokkos-openmp": "lbm_cuda_openmp"})
for backend in ("cuda", "kokkos"):
    for suffix in ("", "-3d"):
        key = "mpi-" + backend + suffix
        TARGETS[key] = "lbm_" + key.replace("-", "_")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backends", nargs="*", help="default openmp. Choose all or " + ", ".join(TARGETS))
    p.add_argument("--build", action="store_true", help="configure and build both Release projects")
    p.add_argument("--build-root", type=Path, default=ROOT, help="parent of build-X directories")
    p.add_argument("--build-dir", action="append", default=[], metavar="PROJECT=PATH",
                   help="override one build directory, repeat for multiple projects")
    p.add_argument("--cmake-arg", action="append", default=[], help="repeat, e.g. --cmake-arg=-DKokkos_ROOT=/opt/kokkos")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--grid", nargs=3, type=int, default=[64, 64, 160], metavar=("NX","NY","NZ"))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--threads", type=int, help="set OMP_NUM_THREADS for both processes")
    p.add_argument("--ranks", type=int, default=2)
    p.add_argument("--launcher", default="mpiexec -n {ranks}")
    p.add_argument("--solver-args", default="", help='e.g. --solver-args="--smagorinsky 0.1"')
    p.add_argument("--atol", type=float, default=1e-8, help="force/Cd absolute tolerance")
    p.add_argument("--rtol", type=float, default=1e-6, help="force/Cd relative tolerance")
    p.add_argument("--forces-only", action="store_true", help="skip final VTI field validation")
    p.add_argument("--csv", type=Path, default=Path("simd-results.csv"))
    a = p.parse_args()
    a.backends = list(TARGETS) if a.backends == ["all"] else a.backends or ["openmp"]
    if set(a.backends) - TARGETS.keys():
        p.error("unknown solver, see --help")
    if min(*a.grid, a.steps, a.repeats, a.ranks, a.jobs, a.threads if a.threads is not None else 1)<1 or a.warmups<0:
        p.error("invalid size, thread count or repetition count")
    if not all(math.isfinite(x) and x>=0 for x in (a.atol,a.rtol)):
        p.error("invalid tolerance")
    a.extra = shlex.split(a.solver_args)
    if set(a.extra) & {"--nx","--ny","--nz","--steps","--every","--force-every","--out"}:
        p.error("grid, steps and output are managed by this script")
    a.paths = {}
    for spec in a.build_dir:
        project,sep,folder = spec.partition("=")
        if not sep or not folder or project not in {x+s for x in TARGETS for s in ("","-SIMD")}:
            p.error(f"invalid build directory override: {spec}")
        a.paths[project] = Path(folder).resolve()
    a.build_root = a.build_root.resolve()
    return a


def executable(a, name, suffix):
    project = name + suffix
    build = a.paths.get(project,a.build_root / ("build-" + project))
    if a.build:
        subprocess.run(["cmake","-S",ROOT/project,"-B",build,*a.cmake_arg,
                        "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake","--build",build,"--config","Release","--parallel",str(a.jobs)],check=True)
    for folder in (build, build/"Release"):
        exe = folder / (TARGETS[name] + (".exe" if os.name=="nt" else ""))
        if exe.is_file():
            return str(exe)
    raise FileNotFoundError(f"Missing {build / TARGETS[name]}. Try --build")


def run(a, name, exe, out):
    cmd = shlex.split(a.launcher.format(ranks=a.ranks)) if name.startswith("mpi-") else []
    nx,ny,nz = map(str,a.grid)
    snapshots = name in ("openmp","rocm","kokkos-openmp") or not a.forces_only
    cmd += [exe,"--nx",nx,"--ny",ny,"--nz",nz,"--steps",str(a.steps),
            "--every",str(a.steps if snapshots else 0),"--force-every","1","--out",str(out),*a.extra]
    start = time.perf_counter()
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wall = time.perf_counter()-start
    match = re.search(r"Time stepping:\s*([0-9.eE+-]+)\s*s",result.stdout)
    if result.returncode or not match or not 0<float(match[1])<math.inf:
        raise RuntimeError(f"{cmd} failed or gave no valid solver time\n{result.stdout[-3000:]}")
    kernel = re.search(r"Interior collision kernel: (.*)",result.stdout)
    with (out/"forces.csv").open(newline="") as file:
        reader = csv.reader(file)
        if next(reader,None)!=["step","Fx","Fy","Fz","Cd"]:
            raise ValueError("unexpected forces.csv format")
        rows = [list(map(float,row)) for row in reader]
    if len(rows)!=a.steps or any(len(row)!=5 or row[0]!=i or not all(map(math.isfinite,row))
                                 for i,row in enumerate(rows,1)):
        raise ValueError(f"{exe} produced incomplete or nonfinite forces")
    return float(match[1]),wall,rows,kernel[1] if kernel else ""


def check_fields(left,right,cells):
    # All solvers use raw appended little-endian VTI with UInt64 lengths.
    try:
        import numpy as np
    except ImportError:
        np = None
    with left.open("rb") as x, right.open("rb") as y:
        for f in (x,y):
            marker = b'<AppendedData encoding="raw">_'
            head = f.read(8192)
            f.seek(head.index(marker)+len(marker))
        for field,size in [("velocity",12),("speed",4),("density",4),("curl",4),("solid",1)]:
            count = cells*size
            if any(f.read(8)!=struct.pack("<Q",count) for f in (x,y)):
                raise ValueError(f"bad {field} block length")
            while count:
                n = min(count,1048576)
                u,v = x.read(n),y.read(n)
                if min(len(u),len(v))!=n:
                    raise ValueError("truncated VTI")
                if size==1:
                    ok = u==v
                elif np is not None:
                    b,c = np.frombuffer(u,"<f4"),np.frombuffer(v,"<f4")
                    ok = np.isfinite(b).all() and np.isfinite(c).all() and np.allclose(c,b,rtol=1e-5,atol=1e-6)
                else:
                    ok = all(math.isfinite(b) and math.isfinite(c) and abs(b-c)<=1e-6+1e-5*abs(b)
                             for (b,),(c,) in zip(struct.iter_unpack("<f",u),struct.iter_unpack("<f",v)))
                if not ok:
                    raise ValueError(f"final {field} mismatch or nonfinite data")
                count -= n


def compare(a,name,writer):
    exes = [executable(a,name,s) for s in ("","-SIMD")]
    if os.path.samefile(*exes):
        raise ValueError("Both builds resolve to the same executable")
    cells = math.prod(a.grid)
    times = [[],[]]
    ratios = []
    for trial in range(-a.warmups,a.repeats):
        with tempfile.TemporaryDirectory(prefix="lbm-") as tmp:
            dirs = [Path(tmp)/s for s in ("base","simd")]
            order = [1,0] if trial%2 else [0,1]
            runs = [None,None]
            for i in order:
                runs[i] = run(a,name,exes[i],dirs[i])
            base,new = runs
            err = 0.
            for x,y in zip(base[2],new[2]):
                for field,b,c in zip(("Fx","Fy","Fz","Cd"),x[1:],y[1:]):
                    err = max(err,abs(b-c))
                    if abs(b-c)>a.atol+a.rtol*abs(b):
                        raise ValueError(f"step {int(x[0])} {field} differs: {b} vs {c}")
            if trial<0:
                continue
            if trial==0:
                if new[3]:
                    print(f"{name} kernels: {base[3]} -> {new[3]}")
                    if "AVX-512" not in new[3]:
                        print("WARNING: AVX-512 unavailable, measuring the fallback")
                if not a.forces_only:
                    file = f"flow_{a.steps:06d}.vti"
                    check_fields(dirs[0]/file,dirs[1]/file,cells)
            for i in order:
                times[i].append(runs[i][0])
            ratio = base[0]/new[0]
            ratios.append(ratio)
            writer.writerow([name,*a.grid,a.steps,a.ranks if name.startswith("mpi-") else 1,
                             os.getenv("OMP_NUM_THREADS","default"),a.solver_args,trial+1,
                             "SIMD" if order[0] else "base",base[0],new[0],base[1],new[1],ratio,err,
                             "pass" if trial==0 and not a.forces_only else "unchecked",base[3],new[3]])
            print(f"{name} {trial+1}/{a.repeats}  {base[0]:.6g}s -> {new[0]:.6g}s  {ratio:.3f}x  max force/Cd delta {err:.3g}",flush=True)
    b,c = map(statistics.median,times)
    work = cells*a.steps/1e6
    wins = sum(r>1 for r in ratios)
    losses = sum(r<1 for r in ratios)
    n = wins+losses
    p = min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)
    print(f"{name} median solver time {b:.6g}s -> {c:.6g}s | {work/b:.2f} -> {work/c:.2f} MLUPS")
    print(f"Median paired speedup {statistics.median(ratios):.3f}x | {wins}/{a.repeats} wins | two-sided sign test p={p:.4g}")


def main():
    a = options()
    if a.threads:
        os.environ["OMP_NUM_THREADS"] = str(a.threads)
    failed = False
    with a.csv.open("w",newline="",encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow("backend nx ny nz steps ranks threads args pair first base_s simd_s base_wall_s simd_wall_s speedup max_abs_force_cd_error fields base_kernel simd_kernel".split())
        for name in a.backends:
            try:
                compare(a,name,writer)
            except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
                print(f"{name} FAILED: {exc}",file=sys.stderr)
                failed = True
            file.flush()
    print(f"Raw pairs: {a.csv}")
    return int(failed)


if __name__=="__main__":
    sys.exit(main())
