"""Fluent 베이스 케이스 자동 생성 (aero-auto base-case).

Fluent에 내장된 Python(-py)으로 설정하므로 PyFluent를 따로 설치하지 않아도 된다. 설정값은
docs/FLUENT_BASE_CASE.md, docs/FLUENT_BASE_CASE_AIRFOIL.md 와 같다. Fluent 2026 R1에서 확인했다.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .casedata import section_lines
from .cases import Case
from .config import ConfigError, ProjectConfig, safe_name
from .extrude import THICKNESS, ensure_extruded
from .geometry import Geometry, build_geometry, n_flaps
from .meshing import INFO_FILE
from .runner import IS_WINDOWS, _kill_tree, check_device, ensure_meshes, find_fluent, log

WORK_DIR = "_base_case"
TURBULENCE_MODELS = {"transition-sst": ("transition-sst", None), "kw-sst": ("k-omega", "sst")}
TIMEOUT_SECONDS = 600


def base_targets(cfg: ProjectConfig, cases: list[Case]) -> dict[Path, Case]:
    """만들 베이스 케이스 파일 → 그 파일을 쓰는 첫 케이스 (경계 구성이 같으므로 하나면 된다)."""
    out: dict[Path, Case] = {}
    for c in cases:
        name = c.params.get("base_case")
        if name:
            if c.mesh is None:
                raise ConfigError("베이스 케이스 생성에는 [mesh] 설정이 필요합니다.")
            out.setdefault((cfg.root / str(name)).resolve(), c)
    if not out:
        raise ConfigError("케이스 변수 base_case가 없습니다 ([constants] 또는 [cases.set.constants]에 파일 이름 지정).")
    return out


def view_boxes(geom: Geometry, chord: float) -> dict[str, list[float]]:
    """저장 뷰 이름 → [중심 x, 중심 y, 폭, 높이] [m]. near = 날개 전체, slot = 첫 번째 갭 (단일 익형은 앞전)."""
    xy = np.vstack([el.xy for el in geom.elements])
    lo, hi = xy.min(0), xy.max(0)
    ground = geom.info.get("ground_y")
    if ground is not None:
        lo[1] = ground
    size = 1.3 * max(hi[0] - lo[0], (hi[1] - lo[1]) * 1.6)
    if geom.info.get("flaps"):
        x0, y0, x1, y1 = section_lines(geom, 1.0)["gap-1"]
        slot, width = ((x0 + x1) / 2, (y0 + y1) / 2), 0.25
    else:
        slot, width = geom.elements[0].xy[geom.elements[0].le_index], 0.2
    boxes = {"near": (*(lo + hi) / 2, size, size / 1.6), "slot": (*slot, width, width / 1.6)}
    return {k: [float(v) * chord for v in b] for k, b in boxes.items()}


def base_settings(zones: list[str], params: dict) -> dict:
    """경계 이름과 케이스 변수로 베이스 케이스 설정을 정한다 (Fluent 없이 시험할 수 있게 분리)."""
    wings = ["main"] + [f"flap{i}" for i in range(1, n_flaps(params) + 1)]
    if missing := [z for z in [*wings, "inlet", "outlet"] if z not in zones]:
        raise ConfigError(f"메쉬에 필요한 경계가 없습니다: {', '.join(missing)}. 베이스 케이스 자동 생성은 "
                          "inlet/outlet이 있는 영역(지면 또는 farfield_shape = \"box\")만 지원합니다.")
    name = str(params.get("turbulence_model", "transition-sst"))
    if name not in TURBULENCE_MODELS:
        raise ConfigError(f"turbulence_model은 {', '.join(TURBULENCE_MODELS)} 중 하나여야 합니다: {name!r}")
    model, option = TURBULENCE_MODELS[name]
    reports = {"cx": (wings, [1, 0]), "cy": (wings, [0, 1])}
    for w in wings if len(wings) > 1 else []:
        reports[f"cx-{w}"], reports[f"cy-{w}"] = ([w], [1, 0]), ([w], [0, 1])
    return {
        "model": model, "model_option": option, "wings": wings,
        "velocity": float(params["velocity"]), "chord": float(params["chord"]),
        "intensity": float(params.get("turbulence_intensity", 0.5)) / 100, "viscosity_ratio": 10,
        "moving": [z for z in zones if z == "ground"],
        # box 영역의 위·아래는 미끄럼 벽, 지면 영역의 위(top)는 메쉬에서 이미 symmetry
        "slip": [z for z in ("top", "bottom") if z in zones and "ground" not in zones],
        "reports": reports, "residual": 1e-6, "mesh": "mesh.msh", "surfaces": [], "z": 0.0,
    }


_SCRIPT = '''# aero-auto가 만든 베이스 케이스 설정 (Fluent 내장 Python)
import json, traceback
cfg = json.loads({cfg!r})
result = {{"ok": False}}
try:
    s = solver.settings
    setup, sol = s.setup, s.solution
    s.file.read(file_type="mesh", file_name=cfg["mesh"])
    setup.models.viscous.model = cfg["model"]
    if cfg["model_option"]:
        setup.models.viscous.k_omega_model = cfg["model_option"]
    air = setup.materials.fluid["air"]
    air.density.value = 1.225
    air.viscosity.value = 1.7894e-05
    setup.named_expressions["speed"] = {{"definition": "%.6f [m/s]" % cfg["velocity"]}}
    bc = setup.boundary_conditions
    inlet, outlet = bc.velocity_inlet["inlet"], bc.pressure_outlet["outlet"]
    inlet.momentum.velocity_magnitude.value = "speed"
    inlet.turbulence.turbulent_intensity = cfg["intensity"]
    inlet.turbulence.turbulent_viscosity_ratio = cfg["viscosity_ratio"]
    outlet.turbulence.backflow_turbulent_intensity = cfg["intensity"]
    outlet.turbulence.backflow_turbulent_viscosity_ratio = cfg["viscosity_ratio"]
    for z in cfg["slip"]:
        bc.wall[z].momentum.shear_condition = "Specified Shear"
    for z in cfg["moving"]:
        m = bc.wall[z].momentum
        m.wall_motion = "Moving Wall"
        m.relative = "Absolute"
        m.velocity_spec = "Translational"
        m.speed.value = "speed"
        m.direction = [1, 0]
    ref = setup.reference_values
    ref.density, ref.viscosity = 1.225, 1.7894e-05
    ref.velocity, ref.length, ref.area = cfg["velocity"], cfg["chord"], cfg["chord"]
    sol.methods.p_v_coupling.flow_scheme = "Coupled"
    sol.methods.pseudo_time_method.formulation.coupled_solver = "global-time-step"
    for scheme in sol.methods.spatial_discretization.discretization_scheme.keys():
        sol.methods.spatial_discretization.discretization_scheme[scheme] = (
            "second-order" if scheme == "pressure" else "second-order-upwind")
    for eq in sol.monitor.residual.equations.keys():
        sol.monitor.residual.equations[eq].absolute_criteria = cfg["residual"]
    rd = sol.report_definitions
    for name, (zones, vector) in cfg["reports"].items():
        rd.drag.create(name)
        rd.drag[name].report_output_type = "Drag Coefficient"
        rd.drag[name].zones = zones
        rd.drag[name].force_vector = vector + [0]
    for name, kind in (("yplus-max", "surface-facetmax"), ("yplus-avg", "surface-areaavg")):
        rd.surface.create(name)
        rd.surface[name].report_type = kind
        rd.surface[name].field = "y-plus"
        rd.surface[name].surface_names = cfg["wings"]
    sol.monitor.report_files.create("coef-rfile")
    rf = sol.monitor.report_files["coef-rfile"]
    rf.report_defs = [*cfg["reports"], "yplus-max", "yplus-avg"]
    rf.file_name = "coef-rfile.out"
    g = s.results.graphics
    for name, fld in (("contour-pressure", "pressure-coefficient"), ("contour-velocity", "velocity-magnitude")):
        g.contour.create(name)
        g.contour[name].field = fld
        if cfg["surfaces"]:
            g.contour[name].surfaces_list = cfg["surfaces"]
    views = g.views
    for name, (x, y, w, h) in cfg["views"].items():
        cam = views.camera
        cam.projection = "orthographic"
        cam.target = [x, y, cfg["z"]]
        cam.position = [x, y, cfg["z"] + 1]
        cam.up_vector = [0, 1, 0]
        cam.field = [w, h]
        views.save_view(view_name=name)
    s.file.write(file_type="case", file_name="base.cas.h5")
    # 저장한 파일을 다시 열어 핵심 설정이 남아 있는지 확인
    s.file.read(file_type="case", file_name="base.cas.h5")
    bc = setup.boundary_conditions
    result.update(
        ok=True, model=setup.models.viscous.model(), speed=setup.named_expressions["speed"].definition(),
        inlet=bc.velocity_inlet["inlet"].momentum.velocity_magnitude.value(),
        slip={{z: bc.wall[z].momentum.shear_condition() for z in cfg["slip"]}},
        moving={{z: [bc.wall[z].momentum.wall_motion(), bc.wall[z].momentum.speed.value()] for z in cfg["moving"]}},
        reports=list(sol.monitor.report_files["coef-rfile"].report_defs()),
        zones={{n: list(sol.report_definitions.drag[n].zones()) for n in cfg["reports"]}})
except Exception:
    result["error"] = traceback.format_exc()
with open("result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
exit()
'''


def base_script(settings: dict) -> str:
    return _SCRIPT.format(cfg=json.dumps(settings))


def _run_fluent(cfg: ProjectConfig, work: Path) -> None:
    exe = cfg.solver.executable or find_fluent()
    mode = "3ddp" if cfg.solver.device == "gpu" else cfg.solver.mode  # 설정만 하므로 3D도 CPU로 연다
    cmd = [exe, mode, f"-t{cfg.solver.processes}", "-py", "-i", "base.py",
           *(["-hidden", "-wait"] if IS_WINDOWS else ["-gu", "-driver", "null"])]
    with (work / "fluent.log").open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=work, stdout=f, stderr=subprocess.STDOUT,
                                **({} if IS_WINDOWS else {"start_new_session": True}))
        try:
            proc.wait(TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            raise ConfigError(f"베이스 케이스 생성 시간 초과 ({TIMEOUT_SECONDS}초). 라이선스와 {work}를 확인하세요.") from None
        finally:
            if proc.poll() is None:
                _kill_tree(proc)


def _verify(settings: dict, result: dict) -> None:
    if not result.get("ok"):
        raise ConfigError("Fluent 설정 오류:\n" + str(result.get("error", "결과 없음"))[-1500:])
    expected = {"model": settings["model"], "inlet": "speed",
                "slip": dict.fromkeys(settings["slip"], "Specified Shear"),
                "moving": {z: ["Moving Wall", "speed"] for z in settings["moving"]}}
    wrong = [k for k, v in expected.items() if result.get(k) != v]
    wrong += [n for n, (zones, _) in settings["reports"].items() if sorted(result["zones"].get(n, [])) != sorted(zones)]
    if set(settings["reports"]) - set(result["reports"]):
        wrong.append("reports")
    if wrong:
        raise ConfigError(f"저장한 베이스 케이스의 설정이 요청과 다릅니다: {', '.join(wrong)}")


def create_base_case(cfg: ProjectConfig, case: Case, target: Path, force: bool = False, launch=_run_fluent) -> bool:
    """target에 베이스 케이스를 만든다. 이미 있으면 force 없이는 그대로 둔다. 만들었으면 True.

    작업 폴더에서 만들고 다시 열어 확인한 뒤에만 target으로 옮기므로, 실패해도 기존 파일은 바뀌지 않는다.
    """
    if target.exists() and not force:
        log(f"{target.name}: 이미 있음 (다시 만들려면 --force)")
        return False
    check_device(cfg, [case])
    if errors := ensure_meshes(cfg, [case]):
        raise ConfigError(next(iter(errors.values())))
    zones = list(json.loads((case.mesh.dir / INFO_FILE).read_text(encoding="utf-8"))["zones"])
    settings = base_settings(zones, case.params)
    settings["views"] = view_boxes(build_geometry(case.mesh.geometry_params, cfg.root), case.mesh.settings.chord)
    work = cfg.output_dir / WORK_DIR / safe_name(target.name)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    mesh_file = case.mesh.mesh_file
    if cfg.solver.device == "gpu":
        mesh_file = ensure_extruded(mesh_file)
        settings |= {"mesh": mesh_file.name, "surfaces": ["side-b"], "z": THICKNESS}
    shutil.copy2(mesh_file, work / settings["mesh"])
    (work / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    (work / "base.py").write_text(base_script(settings), encoding="utf-8")
    log(f"{target.name}: Fluent로 만드는 중 (형상 {case.mesh.name})")
    launch(cfg, work)
    result = work / "result.json"
    if not result.is_file():
        raise ConfigError(f"Fluent가 결과를 남기지 않고 끝났습니다. 라이선스와 {work}의 fluent.log, *.trn을 확인하세요.")
    _verify(settings, json.loads(result.read_text(encoding="utf-8")))
    os.replace(work / "base.cas.h5", target)
    log(f"{target.name}: 저장하고 다시 열어 설정을 확인했습니다")
    return True
