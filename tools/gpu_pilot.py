"""Fluent GPU 솔버 시험용 폴더 만들기: 이미 푼 2D 케이스를 한 셀 두께 3D로 바꿔 힘과 시간을 비교한다.

  python tools/gpu_pilot.py <끝난 케이스 폴더> <만들 폴더> [--copies 20] [--iterations 1000]

만든 폴더를 GPU PC로 복사해 run_gpu.bat 을 실행하면 summary.csv 에 2D와의 차이, 시간, GPU 메모리가 쌓인다.
Fluent GPU 솔버는 3D만 되므로 단면을 밀어내고 양 옆면은 symmetry로 둔다. --copies N 은 같은 단면을 N개 넣어
여러 형상을 한 번에 풀 때의 속도와 메모리를 잰다.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aero_automation.base_case import base_script, base_settings  # noqa: E402
from aero_automation.extrude import THICKNESS, extrude  # noqa: E402
from aero_automation.meshing import mesh_name  # noqa: E402
from aero_automation.results import parse_report_file  # noqa: E402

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
_YPLUS = '(("yplus-max", "surface-facetmax"), ("yplus-avg", "surface-areaavg"))'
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
    setup, found, _ = base_script(settings | {"mesh": mesh}).partition("    g = s.results.graphics\n")
    assert found
    for text, new in ((_YPLUS, "()"), (', "yplus-max", "yplus-avg"', "")):  # GPU 솔버에는 y-plus 필드가 없다
        assert text in setup
        setup = setup.replace(text, new)
    before, model, after = setup.partition("    setup.models.viscous.model = ")
    return (before + _CHECK + model + after).replace(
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
