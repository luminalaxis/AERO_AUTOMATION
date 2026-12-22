"""--device cpu|gpu: PC마다 고르는 해석 장치. GPU 솔버는 3D만 되므로 한 셀 두께 메쉬와 3D 베이스 케이스를 쓴다."""

import json
import textwrap

import pytest

from aero_automation import cli, preflight, runner
from aero_automation.cases import build_cases
from aero_automation.casedata import export_journal
from aero_automation.config import ConfigError, load_config
from aero_automation.geometry import build_geometry
from aero_automation.resume import saved_device


@pytest.fixture
def project(tmp_path):
    (tmp_path / "journal.jou").write_text(
        '/file/read-case "${project_dir}/${base_case}"\n/file/replace-mesh "${mesh_file}"\n', encoding="utf-8")
    (tmp_path / "project.toml").write_text(textwrap.dedent("""
        [project]
        template = "journal.jou"
        [solver]
        executable = "fluent.exe"
        mode = "2ddp"
        processes = 4
        [constants]
        main_airfoil = "4412"
        velocity = 20
        turbulence_model = "kw-sst"
        base_case = "base_{turbulence_model}.cas.h5"
        [mesh]
        chord = 0.3
        reynolds = 4e5
        farfield_shape = "box"
        surface_cells = 40
        [cases]
        name = "{turbulence_model}_a{aoa}"
        [cases.sweep]
        aoa = [0, 4]
        """), encoding="utf-8")
    return tmp_path / "project.toml"


def load(project, device):
    cfg = load_config(project)
    cfg.solver.device = device
    return cfg, build_cases(cfg)


def test_cpu_is_default_and_unchanged(project):
    cfg = load_config(project)
    cases = build_cases(cfg)
    assert cfg.solver.device == "cpu" and cases[0].params["base_case"] == "base_kw-sst.cas.h5"
    cmd = runner.build_command(cfg, cases[0])
    assert cmd[1:3] == ["2ddp", "-t4"] and "-gpu" not in cmd
    assert runner.case_variables(cfg, cases[0])["mesh_file"].endswith("/mesh.msh")


def test_gpu_uses_3d_solver_mesh_and_base_case(project):
    cfg, cases = load(project, "gpu")
    cmd = runner.build_command(cfg, cases[0])
    assert cmd[1:4] == ["3ddp", "-t1", "-gpu"]
    assert cases[0].params["base_case"] == "base_kw-sst_3d.cas.h5"
    assert runner.case_variables(cfg, cases[0])["mesh_file"].endswith("/mesh3d.msh.gz")
    cfg.solver.gpu_mode = "3d"
    assert runner.build_command(cfg, cases[0])[1] == "3d"


def test_gpu_rejects_transition_sst(project):
    project.write_text(project.read_text(encoding="utf-8").replace('"kw-sst"', '"transition-sst"'), encoding="utf-8")
    cfg, cases = load(project, "gpu")
    with pytest.raises(ConfigError, match="transition-sst"):
        runner.run_all(cfg, cases)


def test_bad_device_is_rejected(project):
    project.write_text(project.read_text(encoding="utf-8").replace("processes = 4", 'processes = 4\ndevice = "tpu"'), encoding="utf-8")
    with pytest.raises(ConfigError, match="device"):
        load_config(project)


def test_command_line_overrides_project(project, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "run_all", lambda cfg, cases, **kw: seen.update(device=cfg.solver.device, base=cases[0].params["base_case"]) or [])
    monkeypatch.setattr(cli, "collect", lambda *a: {})
    monkeypatch.setattr(cli, "_print_collect", lambda *a: None)
    base = ["-c", str(project), "--no-banner", "--no-clear", "run"]
    assert cli.main([*base, "--device", "gpu"]) == 0
    assert seen == {"device": "gpu", "base": "base_kw-sst_3d.cas.h5"}
    assert cli.main(base) == 0
    assert seen["device"] == "cpu"


def test_check_reports_missing_nvidia_driver(project, monkeypatch):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
    cfg, cases = load(project, "gpu")
    items = preflight.run_checks(cfg, cases)
    assert any(it.level == preflight.ERROR and "NVIDIA" in it.title for it in items)


def test_3d_export_uses_three_coordinates():
    geom = build_geometry({"main_airfoil": "4412", "main_chord": 300}, None)
    flat, solid = export_journal(geom, 0.3), export_journal(geom, 0.3, extruded=True)
    line = next(ln for ln in solid.splitlines() if ln.startswith("/surface/line-surface"))
    assert len(line.split()) == 2 + 6
    assert "() 1 0 yes" in flat and "() 1 0 0 yes" in solid


def test_resume_opens_a_gpu_case_in_3d_even_on_cpu(project):
    cfg, cases = load(project, "gpu")
    case = cases[0]
    runner.prepare_case(cfg, case)
    assert json.loads((case.dir / "case.json").read_text(encoding="utf-8"))["device"] == "gpu"
    assert saved_device(case) == "gpu"
    cfg.solver.device = "cpu"  # CPU 노트북에서 이어서 처리
    cmd = runner.build_command(cfg, case, extruded=True)
    assert cmd[1:3] == ["3ddp", "-t4"] and "-gpu" not in cmd


def test_extruded_mesh_is_rebuilt_only_when_the_2d_mesh_changes(tmp_path, monkeypatch):
    import os

    from aero_automation import extrude

    calls = []
    monkeypatch.setattr(extrude, "extrude", lambda src, dst: calls.append(src) or dst.write_bytes(b"x"))
    mesh = tmp_path / "mesh.msh"
    mesh.write_text("2d")
    out = extrude.ensure_extruded(mesh)
    extrude.ensure_extruded(mesh)
    assert out.name == extrude.MESH_3D and len(calls) == 1
    os.utime(mesh, (out.stat().st_mtime + 10,) * 2)
    extrude.ensure_extruded(mesh)
    assert len(calls) == 2 and len(list(tmp_path.iterdir())) == 2
