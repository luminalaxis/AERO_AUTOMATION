"""규칙 기반 보고서: 내보낸 데이터 읽기, 지표, 규칙, 기준안 비교, HTML."""
import json
import math
import re
import textwrap

import numpy as np
import pytest

from aero_automation.baseline import BETTER, SAME, UNDECIDED, WORSE, compare_cases, judge, load_gci
from aero_automation.casedata import export_journal, load_case_data, section_lines
from aero_automation.cases import build_cases
from aero_automation.cli import main
from aero_automation.config import ConfigError, load_config
from aero_automation.geometry import build_geometry
from aero_automation.metrics import branches, case_metrics, force_change, reversed_zones, surface_line
from aero_automation.report import analyze
from aero_automation.rules import CLEAR, FOUND, NOT_APPLICABLE, UNKNOWN, apply_rules, check_reliability, load_rules

V, CHORD = 20.0, 0.3
Q = 0.5 * 1.225 * V**2
PARAMS = {"main_airfoil": "4412", "main_chord": 300, "flap1_airfoil": "4412", "flap1_chord": 100, "flap1_deflection": 25,
          "flap1_gap": 6, "flap1_overlap": 4, "downforce": True}
ROW = {**PARAMS, "chord": CHORD, "velocity": V, "aoa": 4, "turbulence_model": "transition-sst", "conv_state": "converged"}


def surface(el, chord=CHORD, separation=None, bubble=None, downforce=True, yplus=1.0, scale=1.0):
    """요소 표면에 정해진 박리 위치(요소 코드 x/c)를 가진 데이터를 만든다. 셀 순서는 일부러 섞는다."""
    xy = el.xy * chord
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = (np.linspace(0, seg[-1], 401)[:-1] + np.linspace(0, seg[-1], 401)[1:]) / 2
    x, y = np.interp(s, seg, xy[:, 0]), np.interp(s, seg, xy[:, 1])
    k = np.clip(np.searchsorted(seg, s) - 1, 0, len(xy) - 2)
    t = np.diff(xy, axis=0)[k]
    t /= np.linalg.norm(t, axis=1)[:, None]
    le = xy[el.le_index]
    axis = 0.5 * (xy[0] + xy[-1]) - le
    xc = (np.c_[x, y] - le) @ axis / (axis @ axis)
    lower = s > seg[el.le_index]
    suction = lower if downforce else ~lower
    stag = int(np.argmin(np.where(suction, 9, abs(xc - 0.02))))  # 정체점은 압력면 x/c 0.02
    toward_te = np.where(np.arange(len(s)) > stag, 1.0, -1.0)
    tau = np.ones(len(s))
    if separation is not None:
        tau[suction & (xc > separation)] = -1
    if bubble is not None:
        tau[suction & (xc > bubble[0]) & (xc < bubble[1])] = -1
    cp = np.where(suction, -2 * scale * (1 - xc), 0.3)
    cp[stag] = 1.0
    tau_xy = (tau * toward_te)[:, None] * t
    order = np.random.default_rng(0).permutation(len(s))
    return {k: v[order] for k, v in dict(x=x, y=y, cp=cp, tau_x=tau_xy[:, 0], tau_y=tau_xy[:, 1],
                                         yplus=np.full(len(s), yplus)).items()}


def write_table(path, table, names):
    # Fluent처럼 열 순서를 뒤집고 공백을 넣는다
    cols = ["x", "y"] + [c for c in list(table)[::-1] if c not in ("x", "y")]
    lines = [",".join(["cellnumber", *(f"  {names[c]}" for c in cols)])]
    lines += [",".join([str(i), *(f" {table[c][i]:.9E}" for c in cols)]) for i in range(len(table["x"]))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


NAMES = {"x": "x-coordinate", "y": "y-coordinate", "cp": "pressure-coefficient", "tau_x": "x-wall-shear",
         "tau_y": "y-wall-shear", "yplus": "y-plus", "p_total": "total-pressure", "u": "x-velocity", "v": "y-velocity"}


def write_case(folder, geom, forces=None, mass_net=0.0, ground_u=None, skip=(), **kw):
    folder.mkdir(parents=True, exist_ok=True)
    for el in geom.elements:
        write_table(folder / f"surface_{el.name}.csv", surface(el, **kw.get(el.name, {})), NAMES)
    for name, (x0, y0, x1, y1) in section_lines(geom, CHORD).items():
        t = np.linspace(0, 1, 60)
        pt = Q * (1 - 0.8 * np.exp(-(((t - 0.5) / 0.05) ** 2)))
        write_table(folder / f"section_{name}.csv", {"x": x0 + t * (x1 - x0), "y": y0 + t * (y1 - y0), "p_total": pt,
                                                     "u": V * np.sqrt(pt / Q), "v": 0 * t}, NAMES)
    if ground_u is not None:
        write_table(folder / "surface_ground.csv", {"x": np.arange(5.0), "y": np.zeros(5), "u": np.full(5, ground_u)}, NAMES)
    forces = forces or {"main": (-5, -100, 1, 0), "flap1": (12, -30, 0.5, 0)}
    rows = [f"{n}   ({px} {py} 0)  ({vx} {vy} 0)  (0 0 0)  (0 0 0)  (0 0 0)  (0 0 0)" for n, (px, py, vx, vy) in forces.items()]
    (folder / "forces.txt").write_text("Forces\nZone  Pressure\n" + "\n".join(rows) + "\nNet (1 1 0) (1 1 0) (1 1 0) (1 1 0) (1 1 0) (1 1 0)\n",
                                       encoding="utf-8")
    (folder / "mass.txt").write_text(f"  Mass Flow Rate   [kg/s]\n ----  ----\n inlet  100.0\n outlet  -100.0\n Net  {mass_net}\n",
                                     encoding="utf-8")
    for name in skip:
        (folder / name).unlink()
    return load_case_data(folder, [el.name for el in geom.elements], ground_u is not None)


def history(n=1200, cl0=2.0, cl1=2.0):
    cl = np.full(n, cl1)
    cl[: n - 500] = cl0
    return cl, np.full(n, 0.05)


@pytest.fixture(scope="module")
def geom(tmp_path_factory):
    return build_geometry(PARAMS, tmp_path_factory.mktemp("g"))


@pytest.fixture(scope="module")
def rules():
    return load_rules()


def metrics_of(tmp_path, geom, hist=None, info=None, **kw):
    data = write_case(tmp_path / "c", geom, **kw)
    return case_metrics(data, ROW, geom, hist or history(), info or {"min_orthogonal_quality": 0.3})


# ---------------------------------------------------------------- 데이터

def test_read_exported_files(tmp_path, geom):
    data = write_case(tmp_path / "c", geom)
    assert not data.problems and set(data.surfaces) == {"main", "flap1"}
    assert set(data.sections) == {"wake-1", "wake-2", "wake-3", "wake-4", "gap-1"}
    assert data.surfaces["main"]["cp"].max() == pytest.approx(1.0)  # 열 순서가 바뀌어도 머리글로 읽음
    assert data.forces["flap1"] == {"px": 12, "py": -30, "vx": 0.5, "vy": 0} and "Net" not in data.forces
    assert data.mass["inlet"] == 100


def test_missing_and_broken_files_are_reported(tmp_path, geom):
    write_case(tmp_path / "c", geom, skip=("forces.txt",))
    (tmp_path / "c" / "surface_main.csv").write_text("cellnumber, x-coordinate\n1, 0\n", encoding="utf-8")
    data = load_case_data(tmp_path / "c", ["main", "flap1"])
    assert "forces.txt: 파일 없음" in data.problems
    assert any(p.startswith("surface_main.csv: 열 없음") for p in data.problems)
    assert "flap1" in data.surfaces and "main" not in data.surfaces


def test_export_journal_covers_every_file(geom):
    text = export_journal(geom, CHORD)
    for name in ("surface_main.csv", "surface_flap1.csv", "section_wake-4.csv", "section_gap-1.csv", "forces.txt", "mass.txt"):
        assert f'"{name}"' in text
    assert "/views/" not in text  # 그래픽 없이(-g) 실행하면 뷰 명령을 쓸 수 없다
    assert ".out" not in text and "surface_ground" not in text  # .out은 힘 이력으로 읽힌다
    x0, y0, x1, y1 = section_lines(geom, CHORD)["gap-1"]
    assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(0.006, rel=0.02)  # 지정한 갭 6 mm


def _cameras(text):
    """저장 뷰 이름 → (중심 xyz, 폭·높이)."""
    found = re.findall(r'target (.+)\n.*\n.*\n/views/camera/field (.+)\n/views/save-view "(.+)"', text)
    return {n: ([float(v) for v in t.split()], [float(v) for v in f.split()]) for t, f, n in found}


@pytest.mark.parametrize("extra", [{}, {"ground_clearance": 40}])
def test_views_follow_the_gap_of_each_case(tmp_path, extra):
    centers = []
    for aoa in (0, 16):
        g = build_geometry({**PARAMS, **extra, "rotate_aoa": True, "aoa": aoa}, tmp_path)
        cams = _cameras(export_journal(g, CHORD, extruded=True, views=True))
        assert set(cams) == {"near", "slot"}
        (x, y, z), (w, h) = cams["slot"]
        x0, y0, x1, y1 = section_lines(g, CHORD)["gap-1"]
        assert z == 1.0 and abs(x - (x0 + x1) / 2) < 1e-6 and abs(y - (y0 + y1) / 2) < 1e-6
        centers.append((y, h))
    assert abs(centers[0][0] - centers[1][0]) > centers[0][1] / 2  # 뷰를 고정하면 화면을 벗어나는 차이
    single = build_geometry({"main_airfoil": "0012", "main_chord": 300}, tmp_path)
    assert set(_cameras(export_journal(single, CHORD, views=True))) == {"near", "slot"}


# ---------------------------------------------------------------- 지표

@pytest.mark.parametrize("aoa", [0, 12])
def test_separation_position_in_element_coordinates(tmp_path, aoa):
    g = build_geometry({**PARAMS, "rotate_aoa": True, "aoa": aoa}, tmp_path)
    for el, x_sep in ((g.elements[0], 0.72), (g.elements[1], 0.40)):  # 플랩은 각도 25°로 놓여 있음
        line = surface_line(surface(el, separation=x_sep), el, CHORD)
        zones = reversed_zones(branches(line, True)["suction"])
        assert len(zones) == 1 and zones[0][1] is None
        assert zones[0][0] == pytest.approx(x_sep, abs=0.01)
        assert reversed_zones(branches(line, True)["pressure"]) == []


def test_upright_wing_uses_upper_side(tmp_path):
    g = build_geometry({**PARAMS, "downforce": False}, tmp_path)
    el = g.elements[0]
    line = surface_line(surface(el, separation=0.6, downforce=False), el, CHORD)
    assert reversed_zones(branches(line, False)["suction"])[0][0] == pytest.approx(0.6, abs=0.01)


def test_attached_flow_has_no_separation_at_stagnation(tmp_path, geom):
    m = metrics_of(tmp_path, geom)["elements"]["main"]
    assert m["sep_xc"] == 1.0 and m["sep_xc_pressure"] == 1.0 and m["bubble_length"] == 0


def test_reattaching_bubble_is_not_separation(tmp_path, geom):
    m = metrics_of(tmp_path, geom, main={"bubble": (0.3, 0.42)})["elements"]["main"]
    assert m["sep_xc"] == 1.0
    assert (m["bubble_start"], m["bubble_end"]) == (pytest.approx(0.3, abs=0.01), pytest.approx(0.42, abs=0.01))


def test_short_positive_patch_does_not_hide_separation(geom):
    el = geom.elements[1]
    line = surface_line(surface(el, separation=0.5), el, CHORD)
    b = branches(line, True)["suction"]
    last = int(np.flatnonzero(b["xc"] < 0.985)[-1])
    patches = (slice(last, last + 1), (b["xc"] > 0.905) & (b["xc"] < 0.92))  # 뒷전 앞 한 셀, 0.015c 구간
    for patch in patches:
        tau = b["tau"].copy()
        tau[patch] = 1
        zones = reversed_zones({**b, "tau": tau})
        assert len(zones) == 1 and zones[0] == (pytest.approx(0.5, abs=0.01), None)


def test_non_finite_surface_values_are_not_clear(tmp_path, geom, rules):
    write_case(tmp_path / "c", geom)
    path = tmp_path / "c" / "surface_flap1.csv"
    rows = path.read_text(encoding="utf-8").splitlines()
    rows[5] = ",".join([*rows[5].split(",")[:3], *(["nan"] * 4)])
    path.write_text("\n".join(rows), encoding="utf-8")
    data = load_case_data(tmp_path / "c", ["main", "flap1"])
    assert any("surface_flap1.csv" in p for p in data.problems)
    m = case_metrics(data, ROW, geom, history(), {"min_orthogonal_quality": 0.3})
    assert {f.rule: f.status for f in check_reliability(m, rules)}["YPLUS_01"] == UNKNOWN
    assert {f.key: f.status for f in apply_rules(m, rules)}["SEP_01_flap1"] == UNKNOWN


def test_element_loads_use_averaged_coefficients(tmp_path, geom):
    data = write_case(tmp_path / "c", geom)
    m = case_metrics(data, {**ROW, "cl": 1.5, "cl-main": 1.2, "cl-flap1": 0.3}, geom, history())
    assert m["elements"]["main"]["load_N"] == pytest.approx(1.2 * Q * CHORD)  # 마지막 반복 값 100 N이 아님
    assert m["elements"]["flap1"]["load_share"] == pytest.approx(0.2)
    assert m["case"]["snapshot_error"] == pytest.approx(abs(130 / (Q * CHORD * 1.5) - 1))


def test_wake_loss_ignores_local_overshoot(tmp_path, geom):
    data = write_case(tmp_path / "c", geom)
    before = case_metrics(data, ROW, geom, history())["case"]["wake_loss_first"]
    data.sections["wake-1"]["p_total"][0] = 1.03 * Q  # 한 점의 수치 오버슈트
    assert case_metrics(data, ROW, geom, history())["case"]["wake_loss_first"] == pytest.approx(before, rel=0.01)


def test_loads_drag_and_wake(tmp_path, geom):
    m = metrics_of(tmp_path, geom)
    assert m["elements"]["main"]["load_N"] == 100 and m["elements"]["flap1"]["load_N"] == 30
    assert sum(e["load_share"] for e in m["elements"].values()) == pytest.approx(1)
    assert m["case"]["drag_pressure_share"] == pytest.approx(7 / 8.5)
    x0, y0, x1, y1 = section_lines(geom, CHORD)["wake-1"]
    expected = 0.8 * 0.05 * math.sqrt(math.pi) * (y1 - y0) / CHORD
    assert m["case"]["wake_loss_first"] == pytest.approx(expected, rel=0.02)
    assert m["case"]["wake_growth"] == pytest.approx(1.0)


def test_force_change_needs_1000_iterations():
    assert force_change(history(999)) is None and force_change(None) is None
    assert force_change(history(2000, 2.0, 2.03)) == pytest.approx(0.015)
    n = np.arange(1000)
    settled = 2.0 * (1 - np.exp(-n / 40))  # 200회쯤 안정: 초기 흔들림은 판정에 넣지 않는다
    assert force_change((settled, np.full(1000, 0.05))) < 1e-3
    drift = 2.0 + 8e-5 * n  # 500회마다 약 2%씩 계속 변함
    assert force_change((drift, np.full(1000, 0.05))) == pytest.approx(0.04 / 2.05, rel=0.02)
    assert force_change(history(1200, 1e-5, 2e-5)) < 0.01  # 대칭 익형 0°처럼 Cl이 0에 가까운 경우


# ---------------------------------------------------------------- 규칙

def test_reliability_catches_each_bad_case(tmp_path, geom, rules):
    def found(**kw):
        return {f.rule for f in check_reliability(metrics_of(tmp_path, geom, **kw), rules) if f.status == FOUND}

    assert found() == set()
    assert found(info={"min_orthogonal_quality": 0.099}) == {"MESH_01"}
    assert found(hist=history(2000, 2.0, 2.03)) == {"CONV_02"}
    assert found(mass_net=0.2) == {"MASS_01"}
    assert found(main={"yplus": 5.0}, flap1={"yplus": 5.0}) == {"YPLUS_01"}
    ground = build_geometry({**PARAMS, "ground_clearance": 40, "aoa": 4}, tmp_path)
    for u, expected in ((V, set()), (0.0, {"BC_01"})):
        m = case_metrics(write_case(tmp_path / "g", ground, ground_u=u), ROW, ground, history(), {"min_orthogonal_quality": 0.3})
        assert {f.rule for f in check_reliability(m, rules) if f.status == FOUND} == expected


def test_oscillation_and_vortex_shedding_are_flagged(tmp_path, geom, rules):
    data = write_case(tmp_path / "c", geom, flap1={"bubble": (0.5, 0.55)})
    row = {**ROW, "conv_state": "oscillating", "cl": 2.0, "conv_cl_amp": 0.2}
    m = case_metrics(data, row, geom, history(), {"min_orthogonal_quality": 0.3})
    f = {f.rule: f for f in check_reliability(m, rules)}["CONV_04"]
    assert f.status == FOUND and not f.blocks and "10.0%" in f.text and "순간값" in f.text
    assert m["case"]["snapshot_error"] == pytest.approx(abs(130 / (Q * CHORD * 2) - 1))
    m["elements"]["flap1"].update(reversed_count=3, reversed_first=0.55)
    assert "x/c 0.55부터 역류 구간 3개" in next(f for f in apply_rules(m, rules) if f.key == "SEP_04_flap1").text


def test_missing_values_are_never_clear(tmp_path, geom, rules):
    m = metrics_of(tmp_path, geom, hist=history(600), skip=("mass.txt", "surface_main.csv"))
    status = {f.rule: f for f in check_reliability(m, rules)}
    assert status["MASS_01"].status == UNKNOWN and status["YPLUS_01"].status == UNKNOWN
    assert status["CONV_02"].status == UNKNOWN and "이력 부족" in status["CONV_02"].text and "600" in status["CONV_02"].text
    assert status["BC_01"].status == NOT_APPLICABLE and status["MESH_01"].status == CLEAR
    flow = {f.key: f.status for f in apply_rules(m, rules)}
    assert flow["SEP_01_main"] == UNKNOWN and flow["SEP_01_flap1"] == CLEAR
    m["case"]["mass_imbalance"] = math.nan
    assert {f.rule: f.status for f in check_reliability(m, rules)}["MASS_01"] == UNKNOWN


def test_flow_rules_text_and_determinism(tmp_path, geom, rules):
    m = metrics_of(tmp_path, geom, flap1={"separation": 0.72})
    first = apply_rules(m, rules)
    assert first == apply_rules(m, rules)
    sep = next(f for f in first if f.key == "SEP_01_flap1")
    assert sep.status == FOUND and "flap1 흡입면 x/c 0.72" in sep.text and "받음각 과다" in sep.candidates


def test_rule_file_typos_are_errors(tmp_path):
    path = tmp_path / "r.toml"
    base = '[[flow]]\nid = "A"\ntitle = "t"\nlevel = "주의"\n'
    for body in ('when = "sep_xcc < 0.9"\nfact = "x"\nscope = "element"', 'when = "sep_xc < 0.9"\nfact = "x"',
                 'when = "iters <"\nfact = "x"', 'when = "iters > 1"\nfact = "{nope}"', 'when = "iters > 1"\nfact = "x"\nlevl = 1'):
        path.write_text(base + body, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_rules(path)


# ---------------------------------------------------------------- 비교

def analyzed(tmp_path, geom, name, row=None, info=None, **kw):
    m = case_metrics(write_case(tmp_path / name, geom, **kw), {**ROW, **(row or {})}, geom, history(), {"min_orthogonal_quality": 0.3})
    r = {**ROW, "cl": 2.0, "cd": 0.05, "conv_cl_std": 0.001, "conv_cd_std": 1e-5, **(row or {})}
    r["downforce_N_per_m"], r["drag_N_per_m"] = Q * CHORD * r["cl"], Q * CHORD * r["cd"]
    return {"row": r, "metrics": m, "mesh_info": {"settings": {"y_plus": 1.0, "refine": 1.0, "chord": CHORD, **(info or {})}},
            "base_hash": "a"}


def test_significance_threshold():
    assert judge("d", 103, 100, 1.5, 1.5, True)["verdict"] == UNDECIDED  # 기준 4.24
    assert judge("d", 103, 100, 1.5, 1.5, True)["limit"] == pytest.approx(4.243, abs=1e-3)
    assert judge("d", 108.2, 100, 1.5, 1.5, True)["verdict"] == BETTER
    assert judge("d", 108.2, 100, 1.5, 1.5, False)["verdict"] == WORSE  # 항력 증가
    assert judge("d", 100, 100, None, None, True)["verdict"] == SAME
    q = judge("d", 150, 100, None, 1.5, True)
    assert q["verdict"] == UNDECIDED and "격자 오차 없음" in q["note"]


def test_same_case_has_no_difference(tmp_path, geom):
    a = analyzed(tmp_path, geom, "a")
    c = compare_cases(a, a, {"cl": 0.01, "cd": 0.02})
    assert not c.blocked and {q["verdict"] for q in c.quantities} == {SAME}
    assert all(e["delta_N"] == 0 for e in c.elements) and not c.warning and not c.location


def test_comparison_blocked_when_conditions_differ(tmp_path, geom):
    a = analyzed(tmp_path, geom, "a")
    for row, info, text in (({"velocity": 25.0}, None, "속도"), ({"aoa": 5}, None, "받음각"), ({"flow_angle": 2.0}, None, "유동 각도"), ({"density": 1.1}, None, "밀도"),
                            ({"turbulence_model": "kw-sst"}, None, "난류 모델"), ({"turbulence_model": None}, None, "기록 없음"),
                            (None, {"refine": 1.5}, "refine")):
        c = compare_cases(a, analyzed(tmp_path, geom, "b", row, info), {})
        assert any(text in b for b in c.blocked), text
    # 코드 길이에 따라 자동으로 바뀌는 항목은 막지 않음
    assert not compare_cases(a, analyzed(tmp_path, geom, "b", None, {"chord": 0.4}), {}).blocked


def test_change_in_unmodified_element_warns(tmp_path, geom):
    base = analyzed(tmp_path, geom, "a")
    new = analyzed(tmp_path, geom, "b", {"main_chord": 310, "cl": 2.4}, forces={"main": (-5, -101, 1, 0), "flap1": (12, -40, 0.5, 0)},
                   flap1={"scale": 1.5})
    c = compare_cases(new, base, {"cl": 0.01, "cd": 0.02})
    assert c.modified == ["main"] and c.elements[0] == {"element": "flap1", "delta_N": 10, "changed": False}
    assert "하류 간섭 의심" in c.warning and c.quantities[0]["verdict"] == BETTER
    x = [float(v) for v in c.location.split("x = ")[1].split(" m")[0].split(" ~ ")]
    flap_x = geom.elements[1].xy[:, 0] * CHORD
    assert flap_x.min() - 0.02 <= x[0] and x[1] <= flap_x.max() + 0.02  # 실제로 바뀐 플랩 위치


def test_noise_does_not_warn_about_interference(tmp_path, geom):
    base = analyzed(tmp_path, geom, "a")
    noisy = {"main_chord": 310, "conv_cl_std": 0.2}
    new = analyzed(tmp_path, geom, "b", noisy, forces={"main": (-5, -101, 1, 0), "flap1": (12, -40, 0.5, 0)}, flap1={"scale": 1.5})
    for gci in ({"cl": 0.01, "cd": 0.02}, {}):  # 진동보다 작은 변화, 격자 오차를 모르는 경우
        c = compare_cases(new, base, gci)
        assert c.elements[0]["delta_N"] == 10 and not c.warning and not c.location


def test_gci_uses_worst_value_and_rejects_divergent(tmp_path):
    p = tmp_path / "gci.csv"
    p.write_text("quantity,gci_medium\ncl,0.01\ncl,0.03\ncd,0.02\ncd,nan\ncl-main,0.5\n", encoding="utf-8")
    assert load_gci([tmp_path / "none.csv", p]) == {"cl": 0.03}
    assert load_gci([tmp_path / "none.csv"]) == {}


# ---------------------------------------------------------------- 전체 흐름

SOLVER = '''
import sys
from pathlib import Path
sys.path[:0] = [{tests!r}, {root!r}]
import json
from aero_automation.geometry import build_geometry
import test_report as T
assert "surface_main.csv" in Path("export.jou").read_text(encoding="utf-8")
p = json.loads(Path("case.json").read_text(encoding="utf-8"))["params"]
T.write_case(Path("."), build_geometry(p, Path(".")), flap1={{"separation": 0.6}} if p["flap1_gap"] == 8 else {{}})
n = 1200 if p["flap1_gap"] != 10 else 300
rows = ['"r"', '("Iteration" "cx" "cy")'] + [f"{{i}} 0.05 {{-2.0 - (0.3 * (i % 7) if n < 1000 else 0)}}" for i in range(1, n + 1)]
Path("coef-rfile.out").write_text("\\n".join(rows), encoding="utf-8")
'''


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    from pathlib import Path
    root = tmp_path_factory.mktemp("proj")
    (root / "fake.py").write_text(SOLVER.format(tests=str(Path(__file__).parent), root=str(Path(__file__).parents[1])), encoding="utf-8")
    (root / "journal.jou").write_text('/file/read-journal "export.jou"\n', encoding="utf-8")
    (root / "project.toml").write_text(textwrap.dedent(f"""
        [project]
        name = "wing"
        template = "journal.jou"
        [solver]
        kind = "custom"
        command = ["${{python}}", "{(root / 'fake.py').as_posix()}"]
        [constants]
        main_airfoil = "4412"
        flap1_airfoil = "4412"
        main_chord = 300
        flap1_chord = 100
        flap1_deflection = 25
        flap1_overlap = 4
        downforce = true
        rotate_aoa = true
        velocity = 20.0
        chord = 0.3
        turbulence_model = "transition-sst"
        [cases]
        name = "g{{flap1_gap}}"
        [cases.sweep]
        flap1_gap = [6, 8, 10]
        aoa = [4]
        [mesh]
        reynolds = 1e5
        surface_cells = 60
        flap_surface_cells = 40
        farfield_radius = 8
        farfield_size = 1.0
        near_size = 0.03
        wake_size = 0.05
        wake_length = 1.0
        [results]
        average_last = 100
    """), encoding="utf-8")
    assert main(["-c", str(root / "project.toml"), "run"]) == 0
    return root / "project.toml"


def _dir(project, name):
    return next(c.dir for c in build_cases(load_config(project)) if c.name == name)


def test_run_then_report(project, capsys):
    assert main(["-c", str(project), "report", "--baseline", "g6"]) == 0
    out = capsys.readouterr().out
    assert "g8: 신뢰성 양호" in out and "g10: 신뢰성 사용 불가" in out and "보고서 3개 완료" in out

    text = (_dir(project, "g8") / "report.html").read_text(encoding="utf-8")
    for i, title in enumerate(("요약", "해석 설정", "메쉬", "수렴과 신뢰성", "힘", "유동 분석", "기준안 비교", "한계와 담당자 결론", "부록"), start=1):
        assert f"<h2>{i}. {title}</h2>" in text
    assert "flap1 흡입면 x/c 0.60에서 박리" in text and "의심 원인(후보)" in text and "data:image/png;base64," in text
    assert "DRS" not in re.sub(r"base64,[^\"]+", "", text)
    same = (_dir(project, "g6") / "report.html").read_text(encoding="utf-8")
    assert "차이 없음" in same and "개선" not in same

    blocked = (_dir(project, "g10") / "report.html").read_text(encoding="utf-8")
    assert "유동 분석과 기준안 비교를 하지 않았습니다" in blocked and "이력 부족" in blocked
    assert "의심 원인(후보)" not in blocked and "힘 변화 [N/m]" not in blocked


def test_review_survives_regeneration_and_is_escaped(project):
    path = _dir(project, "g8") / "review.toml"
    text = 'conclusion = "갭이 넓어 <b>박리</b>"\n[verdicts]\nSEP_01_flap1 = "맞음"\n'
    path.write_text(text, encoding="utf-8")
    assert main(["-c", str(project), "report", "--only", "g8"]) == 0
    assert path.read_text(encoding="utf-8") == text
    page = (path.parent / "report.html").read_text(encoding="utf-8")
    assert "갭이 넓어 &lt;b&gt;박리&lt;/b&gt;" in page and "담당자 판정: 맞음" in page
    path.write_text("conclusion = 깨진", encoding="utf-8")
    assert main(["-c", str(project), "report", "--only", "g8"]) == 1  # 깨진 파일은 덮어쓰지 않고 알림
    assert path.read_text(encoding="utf-8") == "conclusion = 깨진"
    path.write_text(text, encoding="utf-8")


def test_case_keeps_quality_of_the_mesh_it_was_solved_on(project):
    from aero_automation.resume import resume_case

    cfg = load_config(project)
    case = build_cases(cfg)[0]
    shared, own = case.mesh.dir / "mesh_info.json", case.dir / "mesh_info.json"
    original, solved = shared.read_text(encoding="utf-8"), own.read_text(encoding="utf-8")
    try:
        shared.write_text(json.dumps({**json.loads(original), "min_orthogonal_quality": 0.9}), encoding="utf-8")  # 나중에 다시 만든 메쉬
        result = analyze(cfg, case, load_rules())
        assert result["metrics"]["case"]["orthogonal_quality"] == json.loads(solved)["min_orthogonal_quality"] != 0.9
        for bad in ({"min_orthogonal_quality": 0.02}, {"oq_version": 1}):
            own.write_text(json.dumps({**json.loads(solved), **bad}), encoding="utf-8")
            with pytest.raises(ConfigError, match="직교 품질"):
                resume_case(cfg, case, 50)
        assert {f.rule: f.status for f in analyze(cfg, case, load_rules())["reliability"]}["MESH_01"] == UNKNOWN  # 예전 정의
    finally:
        shared.write_text(original, encoding="utf-8")
        own.write_text(solved, encoding="utf-8")


def test_rerun_removes_old_exports(project):
    from aero_automation.runner import run_case

    cfg = load_config(project)
    case = build_cases(cfg)[0]
    stale = case.dir / "surface_old.csv"
    stale.write_text("x", encoding="utf-8")
    assert run_case(cfg, case, force=True).state == "done" and not stale.exists()
    assert json.loads((case.dir / "case.json").read_text(encoding="utf-8"))["base_case_sha1"] is None


def test_pdf_failure_keeps_html(project, monkeypatch, capsys):
    monkeypatch.setattr("aero_automation.report.find_browser", lambda: None)
    assert main(["-c", str(project), "report", "--only", "g6", "--pdf"]) == 1
    assert "직접 PDF로 인쇄" in capsys.readouterr().out and (_dir(project, "g6") / "report.html").is_file()


RESUME_SOLVER = '''
import sys
from pathlib import Path
text = Path("run.jou").read_text(encoding="utf-8")
assert "read-case-data" in text and Path("../g6.dat.h5").is_file()
if "FAIL" in Path("../mode.txt").read_text():
    print("Error: license"); sys.exit(0)
import re
for name in re.findall(r'"([^"]+\.(?:csv|txt))"', Path("export.jou").read_text(encoding="utf-8")):
    Path(name).write_text("new")
if "PARTIAL" in Path("../mode.txt").read_text():
    Path("surface_main.csv").unlink()
if "/solve/iterate 50" in text:
    assert text.index("/solve/report-files/edit") < text.index("/solve/iterate 50") < text.index("write-case-data")
    Path("coef-rfile.out").write_text(\'"r"\\n("Iteration" "cx" "cy")\\n\' + "".join(f"{i} 0.06 -3.0\\n" for i in range(1, 51)))
    Path("g6.cas.h5").write_text("new"); Path("g6.dat.h5").write_text("new")
'''


@pytest.fixture
def resumable(project):
    """g6에 저장된 결과가 있고, 원래 폴더는 시험 뒤 그대로 되돌린다."""
    import shutil

    cfg = load_config(project)
    case = build_cases(cfg)[0]
    keep = cfg.root / "keep"
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(case.dir, keep)
    fake = cfg.root / "resume.py"
    fake.write_text(RESUME_SOLVER, encoding="utf-8")
    cfg.solver.command = ["${python}", fake.as_posix()]
    for name in ("g6.cas.h5", "g6.dat.h5"):
        (case.dir / name).write_text("old", encoding="utf-8")
    (case.dir / "run.jou").write_text('/solve/report-files/edit "coef-rfile" file-name "coef-rfile.out" q\n'
                                      '/solve/iterate 1200\n/file/write-case-data "g6.cas.h5"\n/exit yes\n', encoding="utf-8")
    (case.dir / "mode.txt").write_text("OK", encoding="utf-8")
    yield cfg, case
    shutil.rmtree(case.dir)
    shutil.copytree(keep, case.dir)


def test_extend_and_export_keep_originals_on_failure(resumable):
    from aero_automation.resume import resume_case
    from aero_automation.results import parse_report_file
    from aero_automation.runner import read_status

    cfg, case = resumable
    for name in ("g6.cas.h5", "g6.dat.h5"):
        (case.dir / name).unlink()
    with pytest.raises(ConfigError, match="dat.h5"):
        resume_case(cfg, case)
    for name in ("g6.cas.h5", "g6.dat.h5"):
        (case.dir / name).write_text("old", encoding="utf-8")
    before = (case.dir / "coef-rfile.out").read_text(encoding="utf-8")
    (case.dir / "mode.txt").write_text("FAIL", encoding="utf-8")
    with pytest.raises(ConfigError, match="license"):
        resume_case(cfg, case, 50)
    assert (case.dir / "coef-rfile.out").read_text(encoding="utf-8") == before
    assert (case.dir / "g6.dat.h5").read_text(encoding="utf-8") == "old"

    (case.dir / "mode.txt").write_text("OK", encoding="utf-8")
    resume_case(cfg, case)  # 내보내기만
    assert (case.dir / "forces.txt").read_text(encoding="utf-8") == "new"
    assert (case.dir / "g6.dat.h5").read_text(encoding="utf-8") == "old"
    resume_case(cfg, case, 50)
    _, rows = parse_report_file(case.dir / "coef-rfile.out")
    assert [r[0] for r in rows] == list(range(1, 1251)) and rows[-1][2] == -3.0
    assert (case.dir / "g6.dat.h5").read_text(encoding="utf-8") == "new"
    assert read_status(case)["extended_iterations"] == 50 and not (case.dir / "_resume").exists()


def _contents(case):
    return {p.name: p.read_bytes() for p in case.dir.iterdir() if p.is_file() and not p.name.endswith(".lock")}


def test_interrupted_move_restores_every_file(resumable, monkeypatch):
    import os
    from aero_automation import resume

    cfg, case = resumable
    before, real = _contents(case), os.replace

    def locked(src, dst):
        if str(src).endswith("coef-rfile.out") and "_resume" == os.path.basename(os.path.dirname(src)):
            raise PermissionError("열려 있음")
        return real(src, dst)

    monkeypatch.setattr(resume.os, "replace", locked)
    with pytest.raises(ConfigError, match="원래 결과"):
        resume.resume_case(cfg, case, 50)
    assert _contents(case) == before
    monkeypatch.setattr(resume.os, "replace", real)
    resume.resume_case(cfg, case, 50)  # 다시 하면 성공하고 이력도 한 번만 붙는다
    assert (case.dir / "coef-rfile.out").read_text(encoding="utf-8").splitlines()[-1].startswith("1250 ")


def test_leftover_backup_is_restored_first(resumable):
    from aero_automation import resume

    cfg, case = resumable
    backup = case.dir / resume.BACKUP_DIR  # 파일을 옮기던 중 PC가 꺼진 상태
    backup.mkdir()
    (case.dir / "g6.dat.h5").replace(backup / "g6.dat.h5")
    resume.resume_case(cfg, case)
    assert (case.dir / "g6.dat.h5").read_text(encoding="utf-8") == "old" and not backup.exists()


def test_partial_export_and_concurrent_run_are_rejected(resumable):
    from aero_automation import resume

    cfg, case = resumable
    (case.dir / "mode.txt").write_text("PARTIAL", encoding="utf-8")
    before = _contents(case)
    with pytest.raises(ConfigError, match="surface_main.csv"):
        resume.resume_case(cfg, case, 50)
    assert _contents(case) == before
    with resume._case_lock(case), pytest.raises(ConfigError, match="이미"):
        resume.resume_case(cfg, case)


def test_extend_removes_old_report_and_rejects_case_dir_paths(resumable):
    from aero_automation import resume

    cfg, case = resumable
    for name in ("report.html", "report.pdf"):
        (case.dir / name).write_text("old", encoding="utf-8")
    resume.resume_case(cfg, case, 50)
    assert not (case.dir / "report.html").exists() and not (case.dir / "report.pdf").exists()
    with (case.dir / "run.jou").open("a", encoding="utf-8") as f:
        f.write(f'/display/save-picture "{case.dir.as_posix()}/a.png"\n')
    with pytest.raises(ConfigError, match="case_dir"):
        resume.resume_case(cfg, case, 50)


def test_plan_keeps_records_of_finished_cases(project):
    folder = _dir(project, "g8")
    path = folder / "case.json"
    solved = path.read_text(encoding="utf-8").replace('"base_case_sha1": null', '"base_case_sha1": "solved"')
    path.write_text(solved, encoding="utf-8")
    assert main(["-c", str(project), "plan"]) == 0
    assert "solved" in solved and path.read_text(encoding="utf-8") == solved


def test_one_bad_file_does_not_stop_the_batch(project, capsys):
    review = _dir(project, "g6") / "review.toml"
    main(["-c", str(project), "report", "--only", "g6"])
    text = review.read_bytes()
    (_dir(project, "g8") / "report.pdf").write_text("이전 PDF", encoding="utf-8")
    review.write_bytes('conclusion = "한글"'.encode("cp949"))
    try:
        assert main(["-c", str(project), "report"]) == 1
    finally:
        review.write_bytes(text)
    out = capsys.readouterr()
    assert "g6: 보고서 실패" in out.err and "UTF-8" in out.err and "g8: 신뢰성" in out.out
    assert not (_dir(project, "g8") / "report.pdf").exists()  # 새 HTML 옆에 예전 PDF를 남기지 않음


def test_resume_journal_ends_file_list_with_blank_line(tmp_path):
    from aero_automation.resume import resume_journal

    saved = tmp_path / "a.cas.h5"
    for text in (resume_journal(saved, "", 0), resume_journal(saved, '/file/write-case-data "a.cas.h5"\n/exit yes\n', 10)):
        assert '/file/read-journal "export.jou"\n\n' in text  # Fluent은 빈 줄까지 파일 이름으로 읽는다


def test_merge_history_with_continued_numbering(tmp_path):
    from aero_automation.resume import merge_history
    from aero_automation.results import parse_report_file

    head = '"r"\n("Iteration" "cx" "cy")\n'
    old, new, out = tmp_path / "o.out", tmp_path / "n.out", tmp_path / "m.out"
    old.write_text(head + "1 0.1 1.0\n2 0.2 2.0\n", encoding="utf-8")
    new.write_text(head + "2 0.2 2.0\n3 0.3 3.0\n", encoding="utf-8")  # 실제 Fluent: 마지막 반복부터 다시 기록
    merge_history(old, new, out)
    assert [r[0] for r in parse_report_file(out)[1]] == [1, 2, 3]
