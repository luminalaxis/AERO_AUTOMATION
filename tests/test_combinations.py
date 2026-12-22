"""조합별 에어포일, 받음각 범위, 리어윙(지면 없음), 해석 전 제외, 갭 세분화, GUI의 TOML 저장."""

import json
import textwrap
import tomllib
from pathlib import Path

import pytest

from aero_automation.cases import build_cases
from aero_automation.config import ConfigError, load_config

PROJECT = """
[project]
template = "j.jou"

[solver]
kind = "custom"
command = ["x"]

[constants]
downforce = true
flap1_airfoil = "4412"
flap1_overlap = 5
flap1_deflection = 25

[cases]
group = "{case_set}_{main_airfoil}"

[cases.sweep]
main_airfoil = ["2412", "0012"]
main_chord = [300]
ground_clearance = [40, "none"]
aoa = { start = 0, stop = 2, step = 1 }

[derived]
chord = "main_chord / 1000"

[mesh]
farfield_shape = "box"

[results]
objective = "max_cl"

[screening]
exclude = EXCLUDE

[[cases.set]]
label = "2el"
name = "2el_{main_airfoil}_g{flap1_gap}_h{ground_clearance}_a{aoa}"
constants = { base_case = "base.cas.h5", base_case_free = "free.cas.h5", flap1_chord = 100 }
sweep = { main_airfoil = ["4412"], flap1_gap = GAPS }
"""


def make(tmp_path, gaps="[4, 8]", exclude='[]'):
    (tmp_path / "j.jou").write_text("${case_name}\n", encoding="utf-8")
    text = PROJECT.replace("GAPS", gaps).replace("EXCLUDE", exclude)
    (tmp_path / "project.toml").write_text(textwrap.dedent(text), encoding="utf-8")
    return load_config(tmp_path / "project.toml")


def test_set_airfoils_aoa_range_and_rear_wing(tmp_path):
    cfg = make(tmp_path)
    cases = build_cases(cfg)
    # 세트의 main_airfoil 목록이 공통 목록을 대신함 (곱해지지 않음) × 갭 2 × 지상고 2 × 받음각 0,1,2
    assert len(cases) == 1 * 2 * 2 * 3
    assert {c.params["main_airfoil"] for c in cases} == {"4412"}
    assert sorted({c.params["aoa"] for c in cases}) == [0, 1, 2]
    free = [c for c in cases if c.params["ground_clearance"] == ""]
    ground = [c for c in cases if c.params["ground_clearance"] == 40]
    assert len(free) == len(ground) == 6
    assert all(c.params["base_case"] == "free.cas.h5" and c.params.get("rotate_aoa") for c in free)
    assert all(c.params["base_case"] == "base.cas.h5" for c in ground)
    assert all("_hfree_" in c.name for c in free)
    assert all("_h" not in c.mesh.name for c in free) and all("_h40" in c.mesh.name for c in ground)


def test_range_validation(tmp_path):
    from aero_automation.config import sweep_range

    assert sweep_range({"start": 0, "stop": 1, "step": 0.5}, "x") == [0.0, 0.5, 1.0]
    with pytest.raises(ConfigError):
        sweep_range({"start": 0, "stop": 1}, "x")


def test_prefilter_removes_impossible_and_rule_cases(tmp_path):
    from aero_automation.screening import prefilter

    # 갭 0.2 mm는 오버랩 5 mm에서 위치를 못 잡거나 최소 간격 규칙에 걸림, 규칙은 받음각 2° 제외
    cfg = make(tmp_path, gaps="[0.0001, 8]", exclude='["aoa >= 2", "flap9_gap > 0"]')
    with pytest.raises(ConfigError, match="flap9_gap"):  # 어떤 케이스에도 없는 변수 규칙은 오류
        prefilter(cfg, build_cases(cfg))
    cfg = make(tmp_path, gaps="[-1, 8]", exclude='["aoa >= 2"]')
    kept, pruned = prefilter(cfg, build_cases(cfg))
    assert all(c.params["flap1_gap"] == 8 and c.params["aoa"] < 2 for c in kept)
    assert len(kept) == 2 * 2
    assert any(r.startswith("형상 불가") for r in pruned.values())
    assert any(r == "규칙: aoa >= 2" for r in pruned.values())


def test_refine_gap_adds_cases_between_neighbours(tmp_path, monkeypatch):
    import aero_automation.results as results
    from aero_automation.staging import refine_gap

    cfg = make(tmp_path, gaps="[4, 8, 12]")
    cases = [c for c in build_cases(cfg) if c.params["ground_clearance"] == 40]
    score = {4: 1.0, 8: 1.5, 12: 1.2}

    def fake(cfg, c):
        return {"case": c.name, "state": "done", "cl": score[c.params["flap1_gap"]] + 0.01 * c.params["aoa"],
                "geometry": c.mesh.name}

    monkeypatch.setattr(results, "summarize_case", fake)
    r = refine_gap(cfg, cases, step=1)
    assert [g["best"] for g in r["groups"]] == [8]
    assert r["groups"][0]["new_gaps"] == [5, 6, 7, 9, 10, 11]
    assert r["added"] == 6 * 3  # 1위 갭의 끝난 받음각 3개씩
    saved = json.loads((tmp_path / "runs" / "gap_refine.json").read_text(encoding="utf-8"))["cases"]
    assert len(saved) == 18
    names = {c.name for c in build_cases(cfg)}
    assert "2el_4412_g6_h40_a1" in names
    assert refine_gap(cfg, cases, step=1)["added"] == 0  # 다시 해도 중복 추가 없음


def test_gui_toml_roundtrip(tmp_path):
    from aero_automation.gui import dump_toml, keeps_names, name_pattern, new_set, parse_values

    example = Path(__file__).parents[1] / "examples" / "flap_optimization" / "project.toml"
    data = tomllib.loads(example.read_text(encoding="utf-8"))
    data["cases"]["sweep"].update(aoa=[0], speed_kmh=[40], main_chord=[300], ground_clearance=[40, "none"])
    data["cases"]["set"].append(new_set(2))
    data["cases"]["set"][-1]["label"] = "3el_new"
    data["cases"]["set"][-1]["constants"]["main_airfoil"] = "4412"
    data["cases"]["set"][-1]["name"] = name_pattern(data, data["cases"]["set"][-1])
    assert all(keeps_names(data, s) for s in data["cases"]["set"])  # 예제 이름 패턴은 저장해도 그대로
    text = dump_toml(data)
    assert tomllib.loads(text) == data
    assert parse_values("0012, 30, 2.5, airfoils/s1223.dat") == ["0012", 30, 2.5, "airfoils/s1223.dat"]
    (tmp_path / "project.toml").write_text(text, encoding="utf-8")
    (tmp_path / "journal.jou").write_text("x", encoding="utf-8")
    names = [c.name for c in build_cases(load_config(tmp_path / "project.toml")) if c.params["case_set"] == "3el_new"]
    assert len(names) == len(set(names)) > 0  # 자동 이름 패턴으로 이름이 겹치지 않음
