"""베이스 케이스 자동 생성 (Fluent 대신 가짜 실행)."""
import json
import textwrap

import pytest

from aero_automation.base_case import base_script, base_settings, base_targets, create_base_case
from aero_automation.cases import build_cases, check_shared_base_cases
from aero_automation.config import ConfigError, load_config

PARAMS = {"flap1_airfoil": "4412", "flap2_airfoil": "4412", "velocity": 27.78, "chord": 0.375}
GROUND = ["interior-fluid", "main", "flap1", "flap2", "ground", "inlet", "outlet", "top"]
FREE = ["interior-fluid", "main", "flap1", "flap2", "inlet", "outlet", "top", "bottom"]


def test_ground_moves_and_free_stream_walls_slip():
    ground, free = base_settings(GROUND, PARAMS), base_settings(FREE, PARAMS)
    assert ground["moving"] == ["ground"] and ground["slip"] == []
    assert free["moving"] == [] and free["slip"] == ["top", "bottom"]


def test_reports_only_use_wing_zones():
    r = base_settings(GROUND, PARAMS)["reports"]
    assert r["cx"] == (["main", "flap1", "flap2"], [1, 0]) and r["cy-flap2"] == (["flap2"], [0, 1]) and len(r) == 8
    assert set(base_settings(["main", "inlet", "outlet"], {"velocity": 10, "chord": 0.3})["reports"]) == {"cx", "cy"}


def test_models_and_errors():
    assert base_settings(FREE, PARAMS)["model"] == "transition-sst"
    s = base_settings(FREE, {**PARAMS, "turbulence_model": "kw-sst", "turbulence_intensity": 0.1})
    assert (s["model"], s["model_option"], s["intensity"]) == ("k-omega", "sst", pytest.approx(0.001))
    with pytest.raises(ConfigError, match="turbulence_model"):
        base_settings(FREE, {**PARAMS, "turbulence_model": "sa"})
    with pytest.raises(ConfigError, match="flap2"):
        base_settings([z for z in FREE if z != "flap2"], PARAMS)
    compile(base_script({**s, "views": {}}), "base.py", "exec")


@pytest.fixture
def project(tmp_path):
    (tmp_path / "journal.jou").write_text("x\n", encoding="utf-8")
    (tmp_path / "project.toml").write_text(textwrap.dedent("""
        [project]
        template = "journal.jou"
        [constants]
        main_airfoil = "0012"
        base_case = "base.cas.h5"
        base_case_free = "base_free.cas.h5"
        velocity = 20.0
        chord = 0.3
        [cases]
        name = "h{ground_clearance}_a{aoa}"
        [cases.sweep]
        ground_clearance = [40, "none"]
        aoa = [0, 4]
        [mesh]
        farfield_shape = "box"
    """), encoding="utf-8")
    return load_config(tmp_path / "project.toml")


def _launch(ok=True, change=None):
    def run(cfg, work):
        s = json.loads((work / "settings.json").read_text(encoding="utf-8"))
        result = {"ok": ok, "error": "boom", "model": s["model"], "inlet": "speed", "slip": dict.fromkeys(s["slip"], "Specified Shear"),
                  "moving": {z: ["Moving Wall", "speed"] for z in s["moving"]}, "reports": list(s["reports"]),
                  "zones": {n: z for n, (z, _) in s["reports"].items()}, **(change or {})}
        (work / "base.cas.h5").write_text("new", encoding="utf-8")
        (work / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return run


def test_targets_and_safe_replacement(project, monkeypatch):
    targets = base_targets(project, build_cases(project))
    assert {p.name for p in targets} == {"base.cas.h5", "base_free.cas.h5"}
    target, case = next((p, c) for p, c in targets.items() if p.name == "base.cas.h5")
    monkeypatch.setattr("aero_automation.base_case.ensure_meshes", lambda *a: {})
    case.mesh.dir.mkdir(parents=True)
    case.mesh.mesh_file.write_text("m", encoding="utf-8")
    (case.mesh.dir / "mesh_info.json").write_text(json.dumps({"zones": {z: 1 for z in ("main", "ground", "inlet", "outlet", "top")}}),
                                                  encoding="utf-8")
    assert create_base_case(project, case, target, launch=_launch())
    target.write_text("old", encoding="utf-8")
    assert not create_base_case(project, case, target, launch=_launch())  # 이미 있으면 그대로
    for bad in (_launch(ok=False), _launch(change={"inlet": 0}), lambda cfg, work: None):
        with pytest.raises(ConfigError):
            create_base_case(project, case, target, force=True, launch=bad)
        assert target.read_text(encoding="utf-8") == "old"
    assert create_base_case(project, case, target, force=True, launch=_launch())
    assert target.read_text(encoding="utf-8") == "new"


def test_shared_base_case_needs_one_physics_setup(project):
    cases = build_cases(project)
    next(c for c in cases if c.params["base_case"] == "base.cas.h5").params["turbulence_intensity"] = 0.1
    with pytest.raises(ConfigError, match="turbulence_intensity"):
        check_shared_base_cases(cases)
