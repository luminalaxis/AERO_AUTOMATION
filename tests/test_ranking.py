"""형상 순위(ranking.csv): 세트마다 다른 변수, 발산 판정 케이스."""
import csv
import json
import textwrap

import pytest

from aero_automation.cases import build_cases
from aero_automation.config import load_config
from aero_automation.results import collect, geometry_keys, rank_geometries


def make_project(tmp_path):
    """2단 세트가 먼저, 3단 세트에만 flap2_* 변수가 있는 프로젝트 (예제 flap_optimization과 같은 구조)."""
    (tmp_path / "journal.jou").write_text("AOA=${aoa}\n", encoding="utf-8")
    (tmp_path / "project.toml").write_text(textwrap.dedent("""
        [project]
        template = "journal.jou"

        [solver]
        kind = "custom"
        command = ["unused"]

        [constants]
        main_airfoil = "2412"
        main_chord = 300
        flap1_airfoil = "4412"
        flap1_chord = 100
        flap1_gap = 6
        flap1_overlap = 5

        [cases.sweep]
        aoa = [0, 4]

        [[cases.set]]
        label = "2el"
        name = "2el_d{flap1_deflection}_a{aoa}"
        [cases.set.sweep]
        flap1_deflection = [20, 30]

        [[cases.set]]
        label = "3el"
        name = "3el_d{flap1_deflection}_f{flap2_deflection}_a{aoa}"
        [cases.set.constants]
        flap2_airfoil = "4412"
        flap2_chord = 80
        flap2_gap = 5
        flap2_overlap = 3
        [cases.set.sweep]
        flap1_deflection = [20]
        flap2_deflection = [35, 45]

        [results]
        objective = "max_cl"
    """), encoding="utf-8")
    return tmp_path / "project.toml"


def finish(case, cl: float, cd: float = 0.02) -> None:
    case.dir.mkdir(parents=True, exist_ok=True)
    (case.dir / "coef-rfile.out").write_text(
        '"r"\n("Iteration" "cl" "cd")\n' + "".join(f"{i} {cl} {cd}\n" for i in range(1, 4)), encoding="utf-8")
    (case.dir / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")


def test_ranking_separates_variables_only_some_sets_have(tmp_path):
    cfg = load_config(make_project(tmp_path))
    cases = build_cases(cfg)
    assert "flap2_deflection" not in cases[0].params  # 첫 케이스(2단)에는 없는 변수
    keys = geometry_keys(cfg, cases)
    assert "flap2_deflection" in keys
    # 받음각에서 자동으로 정해지는 유입 각도는 형상 변수가 아님 (넣으면 받음각마다 순위가 한 줄씩 나온다)
    assert {c.params["flow_angle"] for c in cases} == {0, 4} and "flow_angle" not in keys and "aoa" not in keys

    for c in cases:
        # 3단은 flap2 각도가 클수록 다운포스가 큰 가상의 결과
        finish(c, cl=1.0 + 0.01 * c.params["aoa"] + 0.02 * c.params.get("flap2_deflection", 0))
    r = collect(cfg, cases, plots=False)
    with open(r["ranking"], encoding="utf-8-sig") as f:
        ranking = list(csv.DictReader(f))
    # 형상 4개(2단 2 + 3단 2)가 따로 나오고, 형상마다 받음각 2개씩
    assert len(ranking) == 4 and {e["n_aoa"] for e in ranking} == {"2"}
    three = {e["flap2_deflection"]: e for e in ranking if e["case_set"] == "3el"}
    assert set(three) == {"35", "45"}
    assert three["45"]["rank"] == "1" and float(three["45"]["cl_max"]) > float(three["35"]["cl_max"])
    # 형상 이름도 그 형상의 것 (합쳐지면 다른 형상 이름이 찍힌다)
    assert "d45" in three["45"]["geometry"] and "d35" in three["35"]["geometry"]


def test_diverged_cases_do_not_rank(tmp_path):
    rows = [{"state": "done", "conv_state": "converged", "g": "A", "aoa": 4, "cl": 1.2, "cd": 0.03, "l/d": 40.0},
            {"state": "done", "conv_state": "converged", "g": "B", "aoa": 4, "cl": 1.5, "cd": 0.04, "l/d": 37.5},
            {"state": "done", "conv_state": "diverged", "g": "A", "aoa": 8, "cl": 57.3, "cd": 9.1, "l/d": 6.3},
            {"state": "done", "conv_state": "converged", "g": "B", "aoa": 8, "cl": float("nan"), "cd": 0.04}]
    ranking = rank_geometries(rows, ["g"], "aoa", "max_cl")
    assert [(e["g"], e["cl_max"], e["n_aoa"]) for e in ranking] == [("B", 1.5, 1), ("A", 1.2, 1)]

    # collect: 계수가 비정상적으로 큰 케이스(Fluent 발산 메시지 없이 끝남)는 diverged 판정 → 순위에서 빠지고 경고
    cfg = load_config(make_project(tmp_path))
    cases = build_cases(cfg)
    for c in cases:
        finish(c, cl=1.0 + 0.01 * c.params["aoa"])
    bad = next(c for c in cases if c.name == "2el_d30_a4")
    finish(bad, cl=57.3, cd=9.1)
    r = collect(cfg, cases, plots=True)
    with open(r["summary"], encoding="utf-8-sig") as f:
        summary = {row["case"]: row for row in csv.DictReader(f)}
    assert summary[bad.name]["state"] == "done" and summary[bad.name]["conv_state"] == "diverged"
    assert max(e["cl_max"] for e in r["top"]) < 2
    d30 = next(e for e in r["top"] if e["case_set"] == "2el" and e["flap1_deflection"] == 30)
    assert d30["n_aoa"] == 1 and d30["aoa@cl_max"] == 0
    assert any("발산 판정" in w and "1개" in w for w in r["warnings"])


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path)


def test_force_objective_ranks_by_newtons_not_by_coefficient(project):
    """메인 코드가 형상마다 다르면 Cl이 큰 쪽이 실제 힘은 작을 수 있다."""
    from aero_automation.config import ConfigError

    text = project.read_text(encoding="utf-8")
    project.write_text(text.replace('objective = "max_cl"', 'objective = "max_force"')
                       .replace("main_chord = 300", "main_chord = 300\nvelocity = 20.0\nturbulence_model = \"kw-sst\"")
                       + '\n[derived]\nchord = "main_chord / 1000"\n',
                       encoding="utf-8")
    cfg = load_config(project)
    rows = [{"state": "done", "g": g, "aoa": 0, "cl": cl, "cd": 0.05, "l/d": cl / 0.05, "downforce_N_per_m": n,
             "conv_state": s} for g, cl, n, s in (("작은 코드", 3.0, 500.0, "converged"), ("큰 코드", 2.0, 600.0, "oscillating"))]
    ranking = rank_geometries(rows, ["g"], "aoa", "max_force")
    assert [e["g"] for e in ranking] == ["큰 코드", "작은 코드"]
    assert ranking[0]["force_max"] == 600 and ranking[0]["aoa@force_max"] == 0 and ranking[0]["conv_state"] == "oscillating"
    assert [e["g"] for e in rank_geometries(rows, ["g"], "aoa", "max_cl")] == ["작은 코드", "큰 코드"]
    for case in build_cases(cfg):
        finish(case, 2.0)
    assert collect(cfg, build_cases(cfg), plots=True)["top"][0]["force_max"] == pytest.approx(0.5 * 1.225 * 400 * 0.3 * 2)
    project.write_text(project.read_text(encoding="utf-8").replace("max_force", "max_downforce"), encoding="utf-8")
    with pytest.raises(ConfigError, match="objective"):
        load_config(project)


def _models(project, base):
    text = project.read_text(encoding="utf-8").replace("aoa = [0, 4]", 'aoa = [0, 4]\nturbulence_model = ["kw-sst", "transition-sst"]')
    text = text.replace("_a{aoa}", "_{turbulence_model}_a{aoa}").replace("main_chord = 300", f'main_chord = 300\nbase_case = "{base}"')
    project.write_text(text, encoding="utf-8")
    return project


def test_turbulence_model_per_case_uses_its_own_base_case_and_ranking(project):
    cfg = load_config(_models(project, "base_{turbulence_model}.cas.h5"))
    cases = build_cases(cfg)
    assert {(c.params["turbulence_model"], c.params["base_case"]) for c in cases} == {
        ("kw-sst", "base_kw-sst.cas.h5"), ("transition-sst", "base_transition-sst.cas.h5")}
    for case in cases:
        finish(case, 2.0 if case.params["turbulence_model"] == "kw-sst" else 1.0)
    top = collect(cfg, cases, plots=False)["top"]
    assert {e["turbulence_model"] for e in top if e["rank"] == 1} == {"kw-sst", "transition-sst"}  # 모델이 다르면 순위를 섞지 않음


def test_models_cannot_share_one_base_case(project):
    from aero_automation.config import ConfigError

    with pytest.raises(ConfigError, match="turbulence_model"):
        build_cases(load_config(_models(project, "base.cas.h5")))
