import csv
import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from aero_automation.cases import build_cases
from aero_automation.cli import main
from aero_automation.config import ConfigError, load_config
from aero_automation.fluent_msh import Boundary, check_msh, read_msh, write_msh
from aero_automation.geometry import build_geometry, naca4, normalize, signed_distance

FAKE_SOLVER = Path(__file__).with_name("fake_solver.py")
FLAP = dict(main_airfoil="2412", flap1_airfoil="4412", flap1_chord=0.3, flap1_deflection=25, flap1_overlap=0.01)


def test_naca4_normalized():
    xy, le = normalize(naca4("2412"))
    assert xy[le] == pytest.approx([0, 0], abs=1e-9)
    assert xy[0, 0] == pytest.approx(1.0, abs=1e-3)
    assert xy[: le + 1, 1].mean() > xy[le:, 1].mean()  # 윗면 먼저 (Selig)
    assert xy[:, 1].max() - xy[:, 1].min() == pytest.approx(0.12, abs=0.01)


def test_read_dat_file(tmp_path):
    xy = naca4("0012", n=60)
    lines = ["NACA 0012 test"] + [f"{x:.6f} {y:.6f}" for x, y in xy]
    (tmp_path / "foil.dat").write_text("\n".join(lines))
    geom = build_geometry({"main_airfoil": "foil.dat"}, tmp_path)
    assert len(geom.elements) == 1
    assert geom.elements[0].xy[:, 0].max() == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("gap", [0.01, 0.02, 0.035])
def test_flap_gap_is_exact(gap):
    geom = build_geometry({**FLAP, "flap1_gap": gap}, Path("."))
    main, flap = geom.elements
    assert signed_distance(main.te_lower, flap.xy)[0] == pytest.approx(gap, abs=1e-6)
    assert geom.info["min_clearance"] > 0
    # overlap: 메인익 뒷전 x - 플랩 앞쪽 끝 x
    assert main.te_lower[0] - flap.xy[:, 0].min() == pytest.approx(0.01, abs=1e-9)


def test_impossible_gap_rejected():
    with pytest.raises(ConfigError):
        build_geometry({**FLAP, "flap1_overlap": -0.05, "flap1_gap": 0.01}, Path("."))


def test_fluent_msh_orientation(tmp_path):
    # 2x1 사각형 2개 + 삼각형 섞인 작은 메쉬 (일부러 시계방향 셀 포함)
    nodes = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [3, 0.5]], float)
    cells = [(0, 1, 4, 3), (1, 2, 5, 4)[::-1], (2, 6, 5)]
    edges = [(0, 1), (1, 2), (2, 6), (6, 5), (5, 4), (4, 3), (3, 0)]
    stats = write_msh(tmp_path / "t.msh", nodes, cells, [Boundary("wall", "wall", edges)])
    assert stats["zones"] == {"interior-fluid": 2, "wall": 7}
    check = check_msh(tmp_path / "t.msh")
    assert check["bad_cells"] == 0 and check["open_cells"] == 0
    assert check["total_area"] == pytest.approx(2.5)
    # Fluent 규칙: n0→n1 진행 방향 기준 c0 셀은 왼쪽, c1 셀은 오른쪽, 경계면은 c1 = 0
    data = read_msh(tmp_path / "t.msh")
    centroid = {i: nodes[list(c)].mean(0) for i, c in enumerate(cells, start=1)}
    for n0, n1, c0, c1, _ in data["faces"]:
        a, b = data["nodes"][n0 - 1], data["nodes"][n1 - 1]
        def side(c):  # +: 왼쪽
            d, v = b - a, centroid[c] - a
            return d[0] * v[1] - d[1] * v[0]

        assert c0 != 0 and side(c0) > 0
        if c1:
            assert side(c1) < 0


def test_orthogonal_quality_matches_fluent_definition(tmp_path):
    from aero_automation.fluent_msh import orthogonal_quality

    # 정사각형 2개: 모든 면에서 면 벡터와 (중심→면 중심), (중심→이웃 중심)이 나란함 → 1
    nodes = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], float)
    edges = [(0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0)]
    write_msh(tmp_path / "sq.msh", nodes, [(0, 1, 4, 3), (1, 2, 5, 4)], [Boundary("wall", "wall", edges)])
    check = check_msh(tmp_path / "sq.msh")
    assert check["min_orthogonal_quality"] == pytest.approx(1.0)
    # 직각이등변삼각형 하나: 면 기준 최솟값은 2/√5 = 0.894지만
    # 1 − 등체적 왜도 = 0.5 / (3√3/4 · 0.5) = 0.770이 더 작다
    tri = np.array([[0, 0], [1, 0], [0, 1]], float)
    write_msh(tmp_path / "tri.msh", tri, [(0, 1, 2)], [Boundary("wall", "wall", [(0, 1), (1, 2), (2, 0)])])
    data = read_msh(tmp_path / "tri.msh")
    oq = orthogonal_quality(data["nodes"], data["faces"], 1)
    assert oq[0] == pytest.approx(4 / 27**0.5)
    # 심하게 찌그러진 사각형은 낮게 나온다
    skew = np.array([[0, 0], [1, 0], [1.9, 0.2], [0.9, 0.2]], float)
    write_msh(tmp_path / "sk.msh", skew, [(0, 1, 2, 3)], [Boundary("wall", "wall", [(0, 1), (1, 2), (2, 3), (3, 0)])])
    assert check_msh(tmp_path / "sk.msh")["min_orthogonal_quality"] < 0.3


def test_mesh_worker_uses_fresh_process_per_mesh():
    # gmsh는 한 프로세스 안에서 앞서 만든 메쉬에 따라 같은 설정이어도 셀이 조금씩 달라진다 (지면 모드 실제 크기
    # 메쉬에서 73,452 → 73,454 → 73,406). 형상마다 새 프로세스를 써야 순서·동시 개수·분담과 관계없이 재현된다.
    import os

    from aero_automation.meshing import MeshWorker

    with MeshWorker() as w:
        pids = [w._call(os.getpid, (), "pid", None) for _ in range(2)]
    assert pids[0] != pids[1] and os.getpid() not in pids


def test_mesh_worker_reports_crashed_process():
    # gmsh가 세그폴트 등으로 프로세스째 죽으면 시간 제한(기본 300초)을 기다리지 않고 바로 그 형상만 실패 처리한다.
    # (multiprocessing.Pool은 작업 프로세스가 죽어도 알려 주지 않아 결과를 끝없이 기다렸다)
    import os
    import time

    from aero_automation.config import ConfigError
    from aero_automation.meshing import MeshWorker, MeshWorkerError

    start = time.monotonic()
    with MeshWorker() as w:
        with pytest.raises(ConfigError, match="비정상 종료.*종료 코드 3"):
            w._call(os._exit, (3,), "crash", 300)
        # 작업 프로세스 안의 일반 오류는 내용이 그대로 전달되고, 그 뒤에도 같은 worker를 계속 쓸 수 있다
        with pytest.raises(MeshWorkerError, match="ZeroDivisionError"):
            w._call(divmod, (1, 0), "error", 300)
        assert w._call(divmod, (7, 2), "ok", 300) == (3, 1)
    assert time.monotonic() - start < 60


def test_unassigned_boundary_rejected(tmp_path):
    nodes = np.array([[0, 0], [1, 0], [0, 1]], float)
    with pytest.raises(ValueError, match="경계"):
        write_msh(tmp_path / "t.msh", nodes, [(0, 1, 2)], [Boundary("wall", "wall", [(0, 1)])])


def make_flap_project(tmp_path, gaps="[0.015, 0.02, 0.03]"):
    (tmp_path / "journal.jou").write_text(
        "AOA=${aoa} GAP=${flap1_gap} MESH=${mesh_file}\n/solve/iterate ${iterations}\n", encoding="utf-8")
    (tmp_path / "project.toml").write_text(textwrap.dedent(f"""
        [project]
        template = "journal.jou"
        max_parallel = 2

        [solver]
        kind = "custom"
        command = ["${{python}}", "{FAKE_SOLVER.as_posix()}", "${{journal}}"]

        [constants]
        main_airfoil = "2412"
        flap1_airfoil = "4412"
        flap1_chord = 0.3
        flap1_deflection = 25
        flap1_overlap = 0.01
        iterations = 10

        [cases]
        name = "g{{flap1_gap}}_a{{aoa}}"
        group = "g{{flap1_gap}}"

        [cases.sweep]
        flap1_gap = {gaps}
        aoa = [0, 5, 10]

        [mesh]   # 테스트용 거친 메쉬
        reynolds = 1e5
        surface_cells = 60
        flap_surface_cells = 40
        farfield_radius = 10
        farfield_size = 1.0
        near_size = 0.03
        wake_size = 0.05
        wake_length = 1.0
    """), encoding="utf-8")
    return tmp_path / "project.toml"


def test_flap_pipeline_end_to_end(tmp_path, capsys):
    cfg_path = make_flap_project(tmp_path)
    cfg = load_config(cfg_path)
    cases = build_cases(cfg)
    assert len(cases) == 9
    assert len({c.mesh.name for c in cases}) == 3  # 받음각만 다른 케이스는 메쉬 공유

    assert main(["-c", str(cfg_path), "run"]) == 0
    out = capsys.readouterr().out
    assert "형상 3개 중 3개 생성 필요" in out

    mesh_dir = cases[0].mesh.dir
    for f in ("mesh.msh", "mesh_info.json", "geometry.png", "mesh.png", "mesh_slot1.png"):
        assert (mesh_dir / f).is_file(), f
    info = json.loads((mesh_dir / "mesh_info.json").read_text(encoding="utf-8"))
    assert set(info["zones"]) == {"interior-fluid", "main", "flap1", "farfield"}
    assert info["min_quality"] > 0.05
    check = check_msh(mesh_dir / "mesh.msh")
    assert check["bad_cells"] == 0 and check["open_cells"] == 0
    assert check["names"][4] == ("wall", "main")

    with open(cfg.output_dir / "summary.csv", encoding="utf-8-sig") as f:
        rows = {r["case"]: r for r in csv.DictReader(f)}
    r = rows["g0.03_a10"]
    assert float(r["cl"]) == pytest.approx(1.0 + 1.0 - 50 * 0.01**2, rel=1e-6)  # cx,cy → cl 회전
    assert float(r["cd"]) == pytest.approx(0.03, rel=1e-6)
    assert float(r["l/d"]) == pytest.approx(float(r["cl"]) / float(r["cd"]))

    with open(cfg.output_dir / "ranking.csv", encoding="utf-8-sig") as f:
        ranking = list(csv.DictReader(f))
    assert [row["flap1_gap"] for row in ranking][0] == "0.02"  # 가상 해석에서 갭 0.02가 최적
    assert ranking[0]["rank"] == "1"
    for f in ("cl_alpha.png", "cd_alpha.png", "ld_alpha.png", "polar.png"):
        assert (cfg.output_dir / "plots" / f).is_file()
    assert (cases[0].dir / "convergence.png").is_file()

    # 다시 실행하면 메쉬도 케이스도 건너뜀
    assert main(["-c", str(cfg_path), "run"]) == 0
    out = capsys.readouterr().out
    assert "형상 3개 중 0개" in out or "메쉬:" not in out


def test_mesh_failure_marks_cases_failed(tmp_path):
    cfg_path = make_flap_project(tmp_path, gaps="[0.02]")
    text = cfg_path.read_text(encoding="utf-8").replace("flap1_overlap = 0.01", "flap1_overlap = -0.2")
    cfg_path.write_text(text, encoding="utf-8")
    assert main(["-c", str(cfg_path), "run"]) == 1
    cfg = load_config(cfg_path)
    status = json.loads((build_cases(cfg)[0].dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and "메쉬 실패" in status["message"]
    assert "gap" in status["message"]  # 실제 실패 사유가 남아야 함


def _oq_project(tmp_path, monkeypatch, qualities):
    """직교 품질만 정해진 순서로 바꿔 돌려주는 check_msh로 재메싱 흐름을 확인한다 (작업 프로세스 없이)."""
    from aero_automation import meshing

    path = make_flap_project(tmp_path, gaps="[0.02]")
    path.write_text(path.read_text(encoding="utf-8").replace("aoa = [0, 5, 10]", "aoa = [0]")
                    + "timeout = 0\nmin_quality = 0\n", encoding="utf-8")
    cfg = load_config(path)
    case = build_cases(cfg)[0]
    real, used = meshing.check_msh, []

    def fake(msh):
        q = qualities[len(used)]
        used.append(q)
        worst = [{"x": 1.0, "y": -0.02, "oq": q}, {"x": 0.5, "y": 0.0, "oq": 0.5}]
        return {**real(msh), "min_orthogonal_quality": q, "worst_cells": worst}

    monkeypatch.setattr(meshing, "check_msh", fake)
    return cfg, case, used


def test_oq_below_limit_retries_three_times(tmp_path, monkeypatch):
    from aero_automation.meshing import generate_mesh

    cfg, case, used = _oq_project(tmp_path, monkeypatch, [0.05, 0.0999, 0.02, 0.1])
    info = generate_mesh(case.mesh, cfg.root, plots=False)
    assert len(used) == 4 and info["attempts"] == 4  # 최초 1회 + 재메싱 3회, 0.1은 통과
    assert case.mesh.is_current()


def test_oq_failure_lists_cells_and_blocks_solver(tmp_path, monkeypatch):
    from aero_automation.config import ConfigError
    from aero_automation.meshing import generate_mesh
    from aero_automation.runner import run_case

    cfg, case, used = _oq_project(tmp_path, monkeypatch, [0.05, 0.05, 0.05, 0.05])
    with pytest.raises(ConfigError, match="직교 품질 0.050 < 0.1") as err:
        generate_mesh(case.mesh, cfg.root, plots=False)
    assert len(used) == 4
    text = str(err.value)
    assert "(1.00000, -0.02000) m" in text and "근처 0.050" in text
    assert "0.500" not in text  # 기준을 넘는 셀은 불량 셀로 나열하지 않음
    assert not case.mesh.mesh_file.exists()
    r = run_case(cfg, case)
    assert r.state == "failed" and "직교 품질" in r.message
    assert not (case.dir / "run.jou").exists() and not (case.dir / "solver.log").exists()


def test_existing_low_oq_mesh_is_not_current(tmp_path, monkeypatch):
    from aero_automation.meshing import generate_mesh

    cfg, case, _ = _oq_project(tmp_path, monkeypatch, [0.3])
    generate_mesh(case.mesh, cfg.root, plots=False)
    path = case.mesh.dir / "mesh_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    for value, current in ((0.3, True), (0.059, False), (None, False)):
        info["min_orthogonal_quality"] = value
        if value is None:
            del info["min_orthogonal_quality"]
        path.write_text(json.dumps(info), encoding="utf-8")
        assert case.mesh.is_current() is current


def test_worst_cells_location(tmp_path):
    nodes = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2.9, 0.2], [2.9, 1.2]], float)
    write_msh(tmp_path / "w.msh", nodes, [(0, 1, 2, 3), (1, 4, 5, 2)],
              [Boundary("wall", "wall", [(0, 1), (1, 4), (4, 5), (5, 2), (2, 3), (3, 0)])])
    worst = check_msh(tmp_path / "w.msh")["worst_cells"]
    assert len(worst) == 2 and worst[0]["oq"] <= worst[1]["oq"]
    assert sorted(round(c["x"], 2) for c in worst) == [0.5, 1.95]


def test_triangle_quality_includes_equivolume_skew(tmp_path):
    # 정삼각형은 1, 납작한 이등변삼각형은 Fluent처럼 1 − 등체적 왜도가 최솟값
    for h, expected in ((3**0.5 / 2, 1.0), (0.1, None)):
        nodes = np.array([[0, 0], [1, 0], [0.5, h]], float)
        write_msh(tmp_path / "t.msh", nodes, [(0, 1, 2)], [Boundary("wall", "wall", [(0, 1), (1, 2), (2, 0)])])
        if expected is None:
            side = (0.25 + h * h) ** 0.5
            radius = side * side / (4 * 0.5 * h)
            expected = 0.5 * h / (0.75 * 3**0.5 * radius**2)
        assert check_msh(tmp_path / "t.msh")["min_orthogonal_quality"] == pytest.approx(expected)


def test_repair_fixes_sliver_without_moving_fixed_nodes():
    from aero_automation.mesh_repair import repair_triangles, triangle_quality

    # 가운데 절점(4)이 아래 변에 거의 붙어 납작한 삼각형이 생긴 사각형
    nodes = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.01]], float)
    cells = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    new, tris, n = repair_triangles(nodes, cells, fixed={0, 1, 2, 3})
    assert n and np.array_equal(new[:4], nodes[:4])
    assert min(triangle_quality(*new[list(c)]) for c in tris) > 0.3
    area = sum(0.5 * np.linalg.det(np.c_[new[list(c)], np.ones(3)]) for c in tris)
    assert area == pytest.approx(1.0)
    # 좋은 메쉬는 그대로
    same, _, n = repair_triangles(np.array([[0, 0], [1, 0], [0.5, 0.8]], float), [(0, 1, 2)], fixed=set())
    assert n == 0 and same[2].tolist() == [0.5, 0.8]


def test_oq_limit_cannot_be_lowered():
    from aero_automation.config import ConfigError
    from aero_automation.meshing import MeshSettings

    assert MeshSettings.from_dict({"min_orthogonal_quality": 0.2}).min_orthogonal_quality == 0.2
    for value in (0, 0.099, float("nan")):
        with pytest.raises(ConfigError, match="0.1"):
            MeshSettings.from_dict({"min_orthogonal_quality": value})


def test_sicn_failure_lists_positions(tmp_path, monkeypatch):
    from aero_automation.config import ConfigError
    from aero_automation.meshing import generate_mesh

    cfg, case, used = _oq_project(tmp_path, monkeypatch, [0.3] * 4)
    case.mesh.settings.min_quality = 0.999
    with pytest.raises(ConfigError, match="최소 셀 품질") as err:
        generate_mesh(case.mesh, cfg.root, plots=False)
    assert len(used) == 4 and "(1.00000, -0.02000) m" in str(err.value)


def test_all_bad_cells_are_listed(tmp_path):
    nodes = [[0.0, 0.0], [0.0, 1.0]]
    cells = []
    for i in range(1, 9):  # 심하게 기울어진 평행사변형 8개
        nodes += [[i * 1.0, 0.0], [i * 1.0, 1.0]]
        cells.append((2 * i - 2, 2 * i, 2 * i + 1, 2 * i - 1))
    nodes = np.array(nodes)
    nodes[1::2, 0] += 30
    edges = [(2 * i - 2, 2 * i) for i in range(1, 9)] + [(16, 17)] + [(2 * i + 1, 2 * i - 1) for i in range(8, 0, -1)] + [(1, 0)]
    write_msh(tmp_path / "s.msh", nodes, cells, [Boundary("wall", "wall", edges)])
    check = check_msh(tmp_path / "s.msh")
    assert check["cells_oq_below_0.1"] == 8 == len(check["worst_cells"])
