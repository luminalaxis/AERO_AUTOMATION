"""optimize: 정답을 아는 가짜 솔버로 screen → 단계 실행 → 지역 탐색 → 검증 전체를 확인한다."""
import csv
import json
import textwrap

import pytest

from aero_automation.cases import build_cases
from aero_automation.cli import main
from aero_automation.config import ConfigError, load_config
from aero_automation.optimize import check_refine
from aero_automation.runner import read_status

# 설계 조건의 최적: 각도 27.5°, 갭 9 mm, 받음각 6°. 각도와 갭은 얽혀 있다(교차항).
# 항력은 각도에 따라 커진다. LIMIT 파일이 있으면 그 횟수만큼만 풀고 이후는 모두 실패한다 (중단 흉내).
FAKE = '''
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text(encoding="utf-8")
get = lambda k: re.search(k + r"=(\\S+)", text).group(1)
aoa, d, g, speed = (float(get(k)) for k in ("AOA", "DEF", "GAP", "SPEED"))
count = Path(__file__).with_name("count.txt")
with count.open("a") as f:
    f.write("x")
n = count.stat().st_size
limit = Path(__file__).with_name("LIMIT")
if limit.exists() and n > int(limit.read_text()):
    sys.exit(3)
if d == 30 and g == 4 and aoa == 6:
    sys.exit(3)  # 늘 실패하는 케이스 하나
x, y = (d - 27.5) / 10, (g - 9) / 4
cl = 3 - (x * x + y * y + 1.2 * x * y) - (aoa - 6) ** 2 / 50
if get("MODEL") == "transition-sst":
    cl -= 0.1
cd = 0.02 + 0.002 * d
rows = ['"coef-rfile"', '("Iteration" "cl" "cd")'] + [f"{i} {cl:.8e} {cd:.8e}" for i in range(1, 6)]
Path("coef-rfile.out").write_text("\\n".join(rows) + "\\n")
'''


def make_project(tmp_path, results="", verify=True):
    (tmp_path / "fake.py").write_text(FAKE, encoding="utf-8")
    (tmp_path / "journal.jou").write_text(
        "AOA=${aoa}\nDEF=${flap1_deflection}\nGAP=${flap1_gap}\nSPEED=${speed_kmh}\nMODEL=${turbulence_model}\n",
        encoding="utf-8")
    text = textwrap.dedent(f"""
        [project]
        template = "journal.jou"

        [solver]
        kind = "custom"
        command = ["${{python}}", "{(tmp_path / 'fake.py').as_posix()}", "${{journal}}"]

        [constants]
        turbulence_model = "kw-sst"
        downforce = true
        main_chord = 300
        main_airfoil = "4412"
        flap1_airfoil = "4412"
        flap1_chord = 100
        flap1_overlap = 5

        [cases.sweep]
        speed_kmh = [60]
        aoa = [0, 2, 4, 6, 8, 10]

        [[cases.set]]
        label = "2el"
        name = "d{{flap1_deflection}}g{{flap1_gap}}_v{{speed_kmh}}_a{{aoa}}"
        [cases.set.sweep]
        flap1_deflection = [10, 20, 30]
        flap1_gap = [4, 8, 12]

        [derived]
        chord = "main_chord / 1000"
        velocity = "speed_kmh / 3.6"
        reynolds = "1.225 * velocity * chord / 1.7894e-5"

        [screening]
        keep_top = 3
        prune_aoa = false
        n_side = 40
        workers = 1

        [refine]
        rounds = 12
        [refine.steps]
        flap1_deflection = [5, 1.25]
        flap1_gap = [2, 1]
        [refine.bounds]
        flap1_deflection = [5, 40]
        flap1_gap = [3, 14]

        [results]
        objective = "max_force"
        split_by = ["speed_kmh"]
        {results}
    """)
    if verify:
        text += textwrap.dedent("""
            [verify]
            top = 2
            [verify.sweep]
            turbulence_model = ["kw-sst", "transition-sst"]
            speed_kmh = [40, 100]
        """)
    (tmp_path / "project.toml").write_text(text, encoding="utf-8")
    return tmp_path / "project.toml"


def cli(cfg_path, *args):
    return main(["-c", str(cfg_path), "--no-banner", *args, "-j", "6"])


def optimum(cfg_path):
    with (cfg_path.parent / "runs" / "optimum.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def solves(tmp_path):
    return (tmp_path / "count.txt").stat().st_size


def test_optimize_finds_the_known_optimum_and_does_not_solve_again(tmp_path, capsys):
    cfg_path = make_project(tmp_path)
    assert cli(cfg_path, "optimize") == 0, capsys.readouterr()
    best = optimum(cfg_path)[0]
    assert best["eligible"] == "True" and float(best["aoa"]) == 6
    assert float(best["flap1_deflection"]) == pytest.approx(27.5, abs=1.3)
    assert float(best["flap1_gap"]) == pytest.approx(9, abs=1)
    assert best["rank_kw-sst"] == "1" and float(best["score_transition-sst"]) == pytest.approx(1)
    state = json.loads((tmp_path / "runs" / "optimize.json").read_text(encoding="utf-8"))
    assert all(s["converged"] for s in state["local"].values())
    # 검증 프로젝트는 다른 명령으로도 열린다. 같은 형상이 속도·모델마다 한 번씩
    vcfg = load_config(tmp_path / "verify.toml")
    assert len(build_cases(vcfg)) == 2 * 3 * 2 * 2 and vcfg.output_dir == tmp_path / "runs" / "verify"
    n = solves(tmp_path)
    assert cli(cfg_path, "optimize") == 0
    assert solves(tmp_path) == n  # 다시 실행해도 새로 풀지 않음


def test_optimize_resumes_to_the_same_answer(tmp_path, capsys):
    whole, cut = tmp_path / "a", tmp_path / "b"
    whole.mkdir(), cut.mkdir()
    assert cli(make_project(whole), "optimize") == 0
    cfg_path = make_project(cut)
    for limit in (3, 30, 50):  # 1단계 도중, 그 뒤 여러 지점에서 멈춤
        (cut / "LIMIT").write_text(str(limit))
        cli(cfg_path, "optimize")
    (cut / "LIMIT").unlink()
    (cut / "count.txt").unlink()
    assert cli(cfg_path, "optimize", "--restart") == 0, capsys.readouterr()
    a, b = optimum(whole / "project.toml")[0], optimum(cfg_path)[0]
    assert {k: a[k] for k in ("aoa", "flap1_deflection", "flap1_gap")} == {k: b[k] for k in ("aoa", "flap1_deflection", "flap1_gap")}


def test_interrupted_run_resumes_without_repeating(tmp_path, monkeypatch):
    from aero_automation import optimize as module

    cfg_path = make_project(tmp_path)
    real, calls = module.run_all, []

    def interrupted(cfg, cases, max_parallel=None):
        calls.append(len(cases))
        if len(calls) == 4:  # 지역 탐색 첫 묶음에서 두 개만 풀고 Ctrl+C
            real(cfg, cases[:2], max_parallel=max_parallel)
            raise KeyboardInterrupt
        return real(cfg, cases, max_parallel=max_parallel)

    monkeypatch.setattr(module, "run_all", interrupted)
    assert cli(cfg_path, "optimize") == 130
    monkeypatch.setattr(module, "run_all", real)
    done = [c.dir / "status.json" for c in build_cases(load_config(cfg_path)) if read_status(c).get("state") == "done"]
    stamps = {p: p.stat().st_mtime_ns for p in done}
    assert cli(cfg_path, "optimize") == 0
    assert all(p.stat().st_mtime_ns == t for p, t in stamps.items())  # 끝난 케이스는 다시 풀지 않음
    assert float(optimum(cfg_path)[0]["flap1_deflection"]) == pytest.approx(27.5, abs=1.3)


def test_drag_limit_moves_the_optimum(tmp_path):
    # cd*chord <= 0.0186 → cd <= 0.062 → 각도 21° 이하
    cfg_path = make_project(tmp_path, results="max_cda_per_m = 0.0186")
    assert cli(cfg_path, "optimize") == 0
    best = optimum(cfg_path)[0]
    assert 18 <= float(best["flap1_deflection"]) <= 21


def test_impossible_limit_is_reported(tmp_path, capsys):
    cfg_path = make_project(tmp_path, results="min_ld = 1000.0")
    assert cli(cfg_path, "optimize") == 2
    assert "제한 조건을 만족하는 형상이 없어" in capsys.readouterr().err


def test_changed_config_and_bad_refine_are_rejected(tmp_path, capsys):
    cfg_path = make_project(tmp_path, verify=False)
    assert cli(cfg_path, "optimize") == 0
    text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(text.replace("flap1_chord = 100", "flap1_chord = 120"), encoding="utf-8")
    assert cli(cfg_path, "optimize") == 2 and "--restart" in capsys.readouterr().err
    for old, new, match in (("flap1_gap = [2, 1]", "chord = [2, 1]", "계산되는 값"),
                            ("g{flap1_gap}_v", "_v", "이름 패턴"),
                            ("flap1_gap = [2, 1]", "flap1_gap = [1, 2]", "최소")):
        cfg_path.write_text(text.replace(old, new), encoding="utf-8")
        cfg = load_config(cfg_path)
        with pytest.raises(ConfigError, match=match):
            check_refine(cfg, build_cases(cfg) if "패턴" not in match else [
                c for c in build_cases(load_config(_restore(cfg_path, text)))])


def _restore(cfg_path, text):
    other = cfg_path.with_name("original.toml")
    other.write_text(text, encoding="utf-8")
    return other
