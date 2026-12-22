"""Fluent GPU 솔버 시험용 폴더 만들기: 이미 푼 2D 케이스를 한 셀 두께 3D로 바꿔 힘과 시간을 비교한다.

  python tools/gpu_pilot.py <끝난 케이스 폴더> <만들 폴더> [--copies 20] [--iterations 1000]

만든 폴더를 GPU PC로 복사해 run_gpu.bat 을 실행하면 summary.csv 에 2D와의 차이, 시간, GPU 메모리가 쌓인다.
Fluent GPU 솔버는 3D만 되므로 단면을 밀어내고 양 옆면은 symmetry로 둔다. --copies N 은 같은 단면을 N개 넣어
여러 형상을 한 번에 풀 때의 속도와 메모리를 잰다.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aero_automation.base_case import base_script, base_settings  # noqa: E402
from aero_automation.fluent_msh import BC_TYPES, read_msh  # noqa: E402
from aero_automation.meshing import mesh_name  # noqa: E402
from aero_automation.results import parse_report_file  # noqa: E402

THICKNESS = 0.01  # [m]
_WEDGE, _HEX = 6, 4


def extrude(src: Path, dst: Path, thickness: float = THICKNESS, copies: int = 1) -> dict:
    """write_msh가 쓴 2D 메쉬를 z로 한 셀 밀어내 dst(.msh.gz)에 쓴다. Fluent 3D 규칙대로 면 법선(오른손)은 c0 안쪽을 향한다."""
    mesh = read_msh(src)
    xy, faces = mesh["nodes"], mesh["faces"]
    n, n_cells = len(xy), max(max(f[2], f[3]) for f in faces)
    follow: list[dict[int, int]] = [{} for _ in range(n_cells + 1)]  # 셀마다 반시계 방향 변 a → b
    for a, b, c0, c1, _ in faces:
        follow[c0][a] = b
        if c1:
            follow[c1][b] = a
    loops = []
    for nxt in follow[1:]:
        loop = [next(iter(nxt))]
        while nxt[loop[-1]] != loop[0]:
            loop.append(nxt[loop[-1]])
        loops.append(loop)

    zones = [(zid, *mesh["names"][zid], [faces[i] for i in idx]) for zid, idx in mesh["zones"].items()]
    side_a = max(mesh["names"]) + 1
    total = len(faces) + 2 * n_cells
    with gzip.open(dst, "wt", encoding="ascii", newline="\n", compresslevel=4) as f:
        def section(lines):
            f.write("\n".join(lines) + "\n))\n")

        f.write('(0 "AERO_AUTOMATION extruded 2D mesh")\n(2 3)\n'
                f"(10 (0 1 {2 * n * copies:x} 0 3))\n(12 (0 1 {n_cells * copies:x} 0))\n(13 (0 1 {total * copies:x} 0))\n")
        f.write(f"(10 (1 1 {2 * n * copies:x} 1 3)(\n")
        section(f"{x:.12e} {y:.12e} {(2 * k + top) * thickness:.12e}"
                for k in range(copies) for top in (0, 1) for x, y in xy)
        f.write(f"(12 (2 1 {n_cells * copies:x} 1 0)(\n")
        section(str(_WEDGE if len(loop) == 3 else _HEX) for _ in range(copies) for loop in loops)
        first = 1

        def face_zone(zid, bc, kind, count, lines):
            nonlocal first
            f.write(f"(13 ({zid:x} {first:x} {first + count - 1:x} {BC_TYPES[bc]:x} {kind})(\n")
            section(lines)
            first += count

        for zid, bc, _, zone in zones:
            face_zone(zid, bc, 4, len(zone) * copies,
                      (f"{b + s:x} {a + s:x} {a + s + n:x} {b + s + n:x} {c0 + c:x} {c1 + c if c1 else 0:x}"
                       for k in range(copies) for s, c in [(2 * n * k, n_cells * k)] for a, b, c0, c1, _ in zone))
        for zid, top in ((side_a, 0), (side_a + 1, 1)):
            face_zone(zid, "symmetry", 0, n_cells * copies,
                      (f"{len(loop):x} " + " ".join(f"{v + (2 * k + top) * n:x}" for v in (loop[::-1] if top else loop))
                       + f" {i + n_cells * k:x} 0"
                       for k in range(copies) for i, loop in enumerate(loops, start=1)))
        f.write("(45 (2 fluid fluid)())\n")
        f.writelines(f"(45 ({zid} {bc} {name})())\n" for zid, bc, name, _ in zones)
        f.write(f"(45 ({side_a} symmetry side-a)())\n(45 ({side_a + 1} symmetry side-b)())\n")
    return {"cells": n_cells * copies, "zones": [name for _, _, name, _ in zones]}


_CHECK = '''    s.file.start_transcript(file_name="mesh_check.txt")
    s.mesh.check()
    s.file.stop_transcript()
    text = open("mesh_check.txt", encoding="utf-8", errors="replace").read()
    if "Mesh check failed" in text or "left-handed" in text or "Done" not in text:
        raise RuntimeError("Mesh check failed (see mesh_check.txt)")  # 불량 메쉬로 초기화하면 메모리가 폭증한다
'''
_SOLVE = '''    ref.area = cfg["area"]
    sol.initialization.hybrid_initialize()
    start = time.time()
    sol.run_calculation.iterate(iter_count=cfg["iterations"])
    seconds = time.time() - start
    try:
        memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], text=True).strip()
    except Exception:
        memory = "?"
    lines = open("coef-rfile.out").read().splitlines()
    names = [n.strip('"') for n in lines[2].strip("()").split('" "')]
    last = dict(zip(names, map(float, lines[-1].split())))
    result.update(ok=True, seconds=seconds, memory=memory, last=last)
    diff = {k: 100 * (last[k] / v - 1) for k, v in cfg["reference"].items()}
    result["diff_percent"] = diff
    row = [cfg["variant"], cfg["copies"], cfg["cells"], cfg["iterations"], "%.0f" % seconds, "%.1f" % (seconds / cfg["copies"]),
           memory, "%.5f" % last["cx"], "%.5f" % last["cy"], "%+.2f" % diff["cx"], "%+.2f" % diff["cy"]]
except Exception:
    result["error"] = traceback.format_exc()
    row = [cfg["variant"], cfg["copies"], cfg["cells"], "FAILED: see result.json"]
with open("result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
with open("../summary.csv", "a", encoding="utf-8") as f:
    f.write(",".join(map(str, row)) + "\\n")
exit()
'''
_HEADER = "variant,copies,cells,iterations,seconds,seconds_per_shape,gpu_memory_used,cx,cy,cx_diff_percent_vs_2d,cy_diff_percent_vs_2d\n"

_BAT = r'''@echo off
rem Runs each folder in turn and appends one line per run to summary.csv
cd /d "%~dp0"
set "FLUENT=%AWP_ROOT261%\fluent\ntbin\win64\fluent.exe"
if not exist "%FLUENT%" set "FLUENT=%AWP_ROOT252%\fluent\ntbin\win64\fluent.exe"
if not exist "%FLUENT%" (echo Fluent 2026 R1 / 2025 R2 not found & pause & exit /b 1)
nvidia-smi || (echo NVIDIA driver not found & pause & exit /b 1)
copy /y header.csv summary.csv >nul
{runs}
type summary.csv
pause
'''


def pilot_script(settings: dict, mesh: str) -> str:
    """베이스 케이스와 같은 설정 뒤에 풀이와 비교를 붙인다 (그래픽·저장 부분은 뺌)."""
    setup, found, _ = base_script(settings).partition("    g = s.results.graphics\n")
    assert found and 'file_name="mesh.msh"' in setup
    before, model, after = setup.partition("    setup.models.viscous.model = ")
    return (before + _CHECK + model + after).replace('file_name="mesh.msh"', f'file_name="{mesh}"').replace(
        "import json, traceback", "import json, subprocess, time, traceback") + _SOLVE


def make_pilot(case_dir: Path, out: Path, copies: int, iterations: int) -> None:
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    params = case.get("params", case)
    if params.get("turbulence_model") != "kw-sst":
        raise SystemExit("GPU 솔버는 Transition SST를 지원하지 않습니다. turbulence_model = kw-sst 로 푼 케이스를 고르세요.")
    header, rows = parse_report_file(case_dir / "coef-rfile.out")
    reference = {k: float(v) for k, v in zip(header, rows[-1]) if k.startswith(("cx", "cy"))}
    src = case_dir.parents[1] / "_meshes" / mesh_name(params) / "mesh.msh"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 가 비어 있지 않습니다. 새 폴더를 지정하세요.")
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for count in dict.fromkeys((1, copies)):
        info = extrude(src, out / f"mesh_x{count}.msh.gz", copies=count)
        for precision, mode in (("double", "3ddp"), ("single", "3d")):
            name = f"{precision}_x{count}"
            (out / name).mkdir()
            settings = base_settings(info["zones"], params) | {
                "area": float(params["chord"]) * THICKNESS * count, "iterations": iterations, "reference": reference,
                "variant": name, "copies": count, "cells": info["cells"]}
            (out / name / "run.py").write_text(pilot_script(settings, f"../mesh_x{count}.msh.gz"), encoding="utf-8")
            runs.append(f'echo {name} ... & pushd {name} & "%FLUENT%" {mode} -t1 -gpu -py -i run.py -hidden -wait & popd')
    (out / "header.csv").write_text(_HEADER, encoding="utf-8")
    (out / "run_gpu.bat").write_text(_BAT.replace("{runs}", "\n".join(runs)), encoding="utf-8", newline="\r\n")
    shutil.copy2(case_dir / "coef-rfile.out", out / "reference_2d.out")
    print(f"{out}: {', '.join(p.name for p in sorted(out.iterdir()))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--copies", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=1000)
    a = ap.parse_args()
    make_pilot(a.case_dir.resolve(), a.out.resolve(), a.copies, a.iterations)
