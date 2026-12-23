"""제한 조건([results] max_cda_per_m, min_ld): 순위, narrow-aoa, refine-gap, 스크리닝, GUI 저장."""
import tomllib
from pathlib import Path

import pytest
from test_ranking import finish, make_project
from test_staging import cli
from test_staging import make_project as staging_project

from aero_automation.cases import build_cases
from aero_automation.config import ConfigError, ResultsConfig, load_config
from aero_automation.gui import dump_toml
from aero_automation.results import case_score, collect, rank_geometries, within_limits
from aero_automation.screening import ScreeningConfig, check_spot, evaluate_geometry, screen
from aero_automation.staging import narrow_aoa, refine_gap

CHORD = '\n[derived]\nchord = "main_chord / 1000"\nvelocity = "20"\n'


def limited(path: Path, limits: str, objective: str = "max_cl") -> Path:
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('objective = "max_cl"', f'objective = "{objective}"\n{limits}')
                    + (CHORD if "[derived]" not in text else ""), encoding="utf-8")
    return path


def solve(cfg, results: dict) -> list:
    """results: {케이스 이름 앞부분: {aoa: (cl, cd)}}"""
    cases = build_cases(cfg)
    for c in cases:
        for prefix, polar in results.items():
            if c.name.startswith(prefix) and c.params["aoa"] in polar:
                finish(c, *polar[c.params["aoa"]])
    return cases


POLARS = {"2el_d20": {0: (1.0, 0.02), 4: (1.5, 0.03)},   # 코드 0.3 m → cd × 코드 0.006, 0.009
          "2el_d30": {0: (1.2, 0.02), 4: (2.5, 0.10)},   # 최대 Cl은 1위지만 4°는 제한 초과
          "3el_d20_f35": {0: (3.0, 0.20), 4: (3.5, 0.25)}}


def test_limit_filters_cases_before_picking_best_aoa(tmp_path):
    cfg = load_config(limited(make_project(tmp_path), "max_cda_per_m = 0.01"))
    r = collect(cfg, solve(cfg, POLARS), plots=False)
    top = r["top"]
    assert [(e["flap1_deflection"], e["cl_max"], e["aoa@cl_max"]) for e in top] == [(20, 1.5, 4), (30, 1.2, 0)]
    assert any("1/3개" in w and "feasible=False" in w for w in r["warnings"])
    import csv
    with open(r["ranking"], encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [e["feasible"] for e in rows] == ["True", "True", "False"]
    assert float(rows[-1]["cl_max"]) == 3.5 and rows[-1]["rank"] == "3"  # 불만족 형상도 값은 남긴다


def test_no_limit_keeps_ranking_unchanged_and_impossible_limit_leaves_no_winner(tmp_path):
    path = make_project(tmp_path)
    cfg = load_config(path)
    r = collect(cfg, solve(cfg, POLARS), plots=False)
    assert [e["cl_max"] for e in r["top"]] == [3.5, 2.5, 1.5] and r["warnings"] == []
    assert all("feasible" not in e for e in r["top"])

    cfg = load_config(limited(path, "min_ld = 1000"))
    cases = build_cases(cfg)
    r = collect(cfg, cases, plots=False)
    assert r["top"] == [] and any("3/3개" in w for w in r["warnings"])


def test_case_score_uses_objective_and_limits(tmp_path):
    path = limited(make_project(tmp_path), "min_ld = 50", "max_force")
    cfg = load_config(path)
    row = {"state": "done", "cl": 1.0, "cd": 0.01, "l/d": 100.0, "chord": 0.3, "downforce_N_per_m": 70.0}
    assert case_score(cfg, row) == 70.0 and within_limits(cfg, row)
    assert case_score(cfg, {**row, "l/d": 49.0}) is None
    assert case_score(cfg, {**row, "conv_state": "diverged"}) is None and case_score(cfg, {"state": "pending"}) is None
    cfg.results.objective = "max_ld"
    assert case_score(cfg, row) == 100.0
    cfg.results.max_cda_per_m = 0.01
    with pytest.raises(ConfigError, match="chord"):
        within_limits(cfg, {k: v for k, v in row.items() if k != "chord"})


@pytest.mark.parametrize("line", ["min_ld = 0", "max_cda_per_m = -1", 'min_ld = "10"', "min_ld = nan"])
def test_bad_limits_are_rejected(tmp_path, line):
    with pytest.raises(ConfigError, match="0보다 큰 숫자"):
        load_config(limited(make_project(tmp_path), line))


def test_narrow_aoa_centres_on_best_allowed_angle(tmp_path, capsys):
    path = staging_project(tmp_path)  # 가짜 솔버: Cl 최대 8°(1.2), Cd = 0.02 + 0.001 aoa
    limited(path, "min_ld = 42.9")   # L/D: 4° 43.3, 8° 42.9 미만 → 4°가 최대
    assert cli(path, "screen") == 0 and cli(path, "run", "--stage1") == 0
    cfg = load_config(path)
    cases = build_cases(cfg)
    (g,) = narrow_aoa(cfg, cases, keep=3, dry_run=True)["groups"]
    assert g["peak"] == 4 and g["window"] == [0, 4, 8]
    cfg.results.min_ld = 1000
    r = narrow_aoa(cfg, cases, keep=3)
    assert r["removed"] == 0 and "만족하는 받음각이 없음" in r["groups"][0]["status"]
    capsys.readouterr()


def test_refine_gap_searches_around_best_allowed_gap(tmp_path):
    path = limited(make_project(tmp_path), "min_ld = 50")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("flap1_gap = 6\n", "").replace("aoa = [0, 4]", "aoa = [0, 4]\nflap1_gap = [4, 8, 12]")
                    .replace("_a{aoa}", "_g{flap1_gap}_a{aoa}"), encoding="utf-8")
    cfg = load_config(path)
    cases = [c for c in build_cases(cfg) if c.name.startswith("2el_d20")]
    for c in cases:
        cl = {4: 1.0, 8: 1.1, 12: 1.5}[c.params["flap1_gap"]]
        finish(c, cl, 0.05 if c.params["flap1_gap"] == 12 else 0.01)  # 12 mm는 L/D 30 → 제한 초과
    (g,) = refine_gap(cfg, cases, dry_run=True)["groups"]
    assert g["best"] == 8 and g["score"] == 1.1 and g["new_gaps"] == [5, 6, 7, 9, 10, 11] and g["added"] == 12


def test_screening_estimate_respects_limit_but_never_calls_a_shape_infeasible(tmp_path):
    params = {"main_airfoil": "4412", "main_chord": 300, "chord": 0.3}
    args = (params, tmp_path, [0.0, 4.0, 8.0], 5e5, 0.0, ScreeningConfig(n_side=50), "aoa")
    free = evaluate_geometry(*args)
    assert "limits_est" not in free
    best = free["_by_alpha"][free["aoa@cl_max_est"]]
    tight = evaluate_geometry(*args, limits=ResultsConfig(max_cda_per_m=best.cd * 0.3 * 0.9))
    assert tight["limits_est"] is True and tight["aoa@cl_max_est"] < free["aoa@cl_max_est"]
    impossible = evaluate_geometry(*args, limits=ResultsConfig(max_cda_per_m=1e-6))
    assert impossible["limits_est"] is False and 0 < impossible["cl_max_est"] < 0.1 * tight["cl_max_est"]

    path = limited(staging_project(tmp_path), "max_cda_per_m = 1e-6")
    cfg = load_config(path)
    r = screen(cfg, build_cases(cfg), log=lambda *_: None)
    assert r["kept"] and all(g["feasible"] for g in r["geometries"])  # 추정만으로는 형상 불가로 두지 않는다


def test_spot_check_ignores_shapes_over_the_limit():
    selection = {"metric": "cl_max_est", "spot_check": [{"geometry": "S", "condition": {}, "cases": []}]}
    spot, kept = {"geometry": "S", "cl_max": 2.0, "feasible": False}, {"geometry": "K", "cl_max": 1.0, "feasible": True}
    assert check_spot(selection, [spot, kept]) == []
    (w,) = check_spot(selection, [{**spot, "feasible": True}, {**kept, "feasible": False}])
    assert "모두 제한 조건을 넘는데" in w


def test_rank_without_limits_has_no_new_column():
    row = {"g": "A", "aoa": 0, "state": "done", "cl": 1.0}
    assert "feasible" not in rank_geometries([row], ["g"], "aoa", "max_cl")[0]


def test_gui_save_keeps_limits_and_new_tables(tmp_path):
    path = limited(make_project(tmp_path), "max_cda_per_m = 0.02\nmin_ld = 5")
    path.write_text(path.read_text(encoding="utf-8") + '\n[refine]\nmin_step = 0.5\n[refine.steps]\nflap1_gap = 1\n'
                    '\n[verify]\ntop = 3\n[[verify.conditions]]\nspeed_kmh = 60\n', encoding="utf-8")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    path.write_text(dump_toml(data), encoding="utf-8")
    assert tomllib.loads(path.read_text(encoding="utf-8")) == data
    cfg = load_config(path)
    assert (cfg.results.max_cda_per_m, cfg.results.min_ld) == (0.02, 5)
    assert cfg.refine["steps"] == {"flap1_gap": 1} and cfg.verify["conditions"] == [{"speed_kmh": 60}]
