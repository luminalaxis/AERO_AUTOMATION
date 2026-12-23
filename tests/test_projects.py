"""examples/의 다요소 최적화 프로젝트가 그대로 실행 가능한 상태인지 확인 (Fluent, 메쉬 없음)."""

import tomllib
from pathlib import Path

import pytest

from aero_automation.airfoil_db import coordinate_files
from aero_automation.cases import build_cases
from aero_automation.config import load_config
from aero_automation.geometry import build_geometry

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize("name", ["front_wing_3el", "side_diffuser_2el", "rear_wing_3el"])
def test_example_project_is_ready(name):
    cfg = load_config(EXAMPLES / name / "project.toml")
    cfg.sweep["aoa"] = [cfg.sweep["aoa"][0], cfg.sweep["aoa"][-1]]  # 시간 절약
    cases = build_cases(cfg)  # 이름이 겹치면 ConfigError
    assert cfg.template.is_file() and cfg.constants["iterations"] == 1000
    assert all(path.is_file() for path in coordinate_files(cfg, cases).values())
    for case in cases[::max(1, len(cases) // 25)]:
        geom = build_geometry(case.mesh.geometry_params, cfg.root)
        assert geom.info["min_clearance"] > 0
    # 국소 탐색·검증이 만드는 케이스의 이름이 겹치지 않으려면 바뀌는 변수가 모두 이름에 있어야 한다
    data = tomllib.loads(cfg.path.read_text(encoding="utf-8"))
    steps, bounds = data["refine"]["steps"], data["refine"]["bounds"]
    assert steps.keys() == bounds.keys()
    pattern = cfg.case_sets[0]["name"]
    swept = [k for k, v in {**cfg.sweep, **cfg.case_sets[0]["sweep"]}.items() if len(v) > 1]
    for key in {*steps, *data["verify"]["sweep"], *swept}:
        assert f"{{{key}}}" in pattern, key
