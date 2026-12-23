"""Fluent가 케이스마다 내보내는 분석용 데이터: 내보내기 저널(export.jou) 생성과 읽기.

저널 템플릿이 write-case-data 뒤에 /file/read-journal "export.jou" 를 부르면 케이스 폴더에 다음이 생긴다.
  surface_<요소>.csv  날개 표면 셀: Cp, 전단응력, y+          surface_ground.csv  지면의 x 방향 속도
  section_<이름>.csv  단면(wake-1.., gap-1..): 전압, 속도      forces.txt, mass.txt  요소별 힘, 경계별 질량유량
힘 이력(*.out)으로 읽히지 않도록 확장자를 .out으로 쓰지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .extrude import THICKNESS
from .geometry import Geometry

EXPORT_JOURNAL = "export.jou"
EXPORT_FILES = ("surface_*.csv", "section_*.csv", "forces.txt", "mass.txt")
WAKE_STATIONS = (0.05, 0.25, 0.5, 1.0)  # 마지막 요소 뒷전에서 후류 단면까지 거리 [메인 코드]
WAKE_MARGIN = 0.5                       # 후류 단면이 날개 위아래로 더 뻗는 길이 [메인 코드]
_FIELDS = {"x-coordinate": "x", "y-coordinate": "y", "pressure-coefficient": "cp", "x-wall-shear": "tau_x",
           "y-wall-shear": "tau_y", "y-plus": "yplus", "total-pressure": "p_total", "x-velocity": "u",
           "y-velocity": "v"}
SURFACE_COLUMNS = ("x", "y", "cp", "tau_x", "tau_y", "yplus")
SECTION_COLUMNS = ("x", "y", "p_total", "u", "v")
_TUPLE = re.compile(r"\(([^()]*)\)")


@dataclass
class CaseData:
    surfaces: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    sections: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    forces: dict[str, dict[str, float]] = field(default_factory=dict)  # 요소 → px, py, vx, vy [N]
    mass: dict[str, float] = field(default_factory=dict)               # 경계 → [kg/s], Net 포함
    ground_u: float | None = None
    problems: list[str] = field(default_factory=list)                  # 없거나 읽지 못한 파일


def section_lines(geom: Geometry, chord: float) -> dict[str, tuple[float, float, float, float]]:
    """단면 이름 → (x0, y0, x1, y1) [m]. 후류 수직선과, 앞 요소 뒷전에서 플랩 표면까지의 갭 선."""
    allxy = np.vstack([el.xy for el in geom.elements])
    lo, hi = allxy[:, 1].min() - WAKE_MARGIN, allxy[:, 1].max() + WAKE_MARGIN
    ground = geom.info.get("ground_y")
    if ground is not None:
        lo = max(lo, ground + 1e-4)
    x_end = allxy[:, 0].max()
    lines = {f"wake-{i}": (x_end + d, lo, x_end + d, hi) for i, d in enumerate(WAKE_STATIONS, start=1)}
    for i, (prev, flap) in enumerate(zip(geom.elements, geom.elements[1:]), start=1):
        ends = np.array([prev.te_upper, prev.te_lower])
        a, b = flap.xy[:-1], flap.xy[1:]
        best = None
        for te in ends:
            t = np.clip(((te - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-30), 0, 1)
            near = a + t[:, None] * (b - a)
            d = np.linalg.norm(near - te, axis=1)
            k = int(d.argmin())
            if best is None or d[k] < best[0]:
                best = (d[k], te, near[k])
        lines[f"gap-{i}"] = (*best[1], *best[2])
    return {k: tuple(float(v) * chord for v in line) for k, line in lines.items()}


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


def export_journal(geom: Geometry, chord: float, extruded: bool = False, views: bool = False) -> str:
    """extruded: 한 셀 두께 3D 메쉬 (z = 0 ~ THICKNESS). views: 저장 뷰(near, slot)를 이 형상에 맞게 바꾼다. Fluent 2026 R1에서 확인한 TUI 형식. 열 순서는 Fluent가 바꾸므로 읽을 때 머리글을 쓴다."""
    names = [el.name for el in geom.elements]
    z = f" {THICKNESS / 2:g}" if extruded else ""
    out = ["; aero-auto가 만든 분석 데이터 내보내기 (직접 고치지 마세요)"]
    for n in names:
        out.append(f'/file/export/ascii "surface_{n}.csv" "{n}" () yes '
                   "pressure-coefficient x-wall-shear y-wall-shear y-plus () yes")
    if geom.info.get("ground_y") is not None:
        out.append('/file/export/ascii "surface_ground.csv" "ground" () yes x-velocity () yes')
    for n, (x0, y0, x1, y1) in section_lines(geom, chord).items():
        out.append(f'/surface/line-surface "{n}" {x0:.8g} {y0:.8g}{z} {x1:.8g} {y1:.8g}{z}')
        out.append(f'/file/export/ascii "section_{n}.csv" "{n}" () yes total-pressure x-velocity y-velocity () no')
    out.append(f'/report/forces/wall-forces no {" ".join(names)} () 1 0{" 0" if extruded else ""} yes "forces.txt"')
    out.append('/report/fluxes/mass-flow yes yes "mass.txt"')
    if views:  # 베이스 케이스의 뷰는 형상·받음각 하나에 맞춘 것이라 다른 케이스에서는 갭이 화면을 벗어난다
        z0 = THICKNESS if extruded else 0
        out.append("/views/camera/projection orthographic")
        for n, (x, y, w, h) in view_boxes(geom, chord).items():
            out += [f"/views/camera/target {x:.8g} {y:.8g} {z0:g}", f"/views/camera/position {x:.8g} {y:.8g} {z0 + 1:g}",
                    "/views/camera/up-vector 0 1 0", f"/views/camera/field {w:.8g} {h:.8g}", f'/views/save-view "{n}"']
    return "\n".join(out) + "\n"


def _read_table(path: Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError("데이터 없음")
    header = [_FIELDS.get(h.strip(), h.strip()) for h in lines[0].split(",")]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"열 없음: {', '.join(missing)}")
    data = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:] if ln.strip()])
    if data.ndim != 2 or data.shape[1] != len(header):
        raise ValueError("열 개수가 머리글과 다름")
    if not np.isfinite(data).all():  # NaN 비교는 항상 거짓이라 규칙이 "이상 없음"으로 잘못 판정한다
        raise ValueError("숫자가 아닌 값(NaN)이 있음")
    return {c: data[:, header.index(c)] for c in required}


def _read_forces(path: Path) -> dict[str, dict[str, float]]:
    """첫 표의 "이름 (압력 x y z) (점성 x y z) ..." 줄. 단위 N."""
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        groups = _TUPLE.findall(line)
        if len(groups) == 6:
            (px, py, *_), (vx, vy, *_) = ([float(v) for v in g.split()] for g in groups[:2])
            out[line.split()[0]] = {"px": px, "py": py, "vx": vx, "vy": vy}
    out.pop("Net", None)
    if not out:
        raise ValueError("힘 표를 찾지 못함")
    return out


def _read_mass(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.split()
        if len(tokens) == 2:
            try:
                out[tokens[0]] = float(tokens[1])
            except ValueError:
                pass
    if "Net" not in out:
        raise ValueError("질량유량 합계(Net)를 찾지 못함")
    return out


def load_case_data(case_dir: Path, elements: list[str], ground: bool = False) -> CaseData:
    """케이스 폴더의 분석 데이터. 없거나 깨진 파일은 problems에 남기고 나머지를 읽는다."""
    data = CaseData()

    def read(name: str, func):
        path = case_dir / name
        if not path.is_file():
            data.problems.append(f"{name}: 파일 없음")
            return None
        try:
            return func(path)
        except ValueError as exc:
            data.problems.append(f"{name}: {exc}")
            return None

    for n in elements:
        table = read(f"surface_{n}.csv", lambda p: _read_table(p, SURFACE_COLUMNS))
        if table is not None:
            data.surfaces[n] = table
    if ground:
        table = read("surface_ground.csv", lambda p: _read_table(p, ("x", "u")))
        if table is not None:
            data.ground_u = float(np.mean(table["u"]))
    wanted = [f"wake-{i}" for i in range(1, len(WAKE_STATIONS) + 1)] + [f"gap-{i}" for i in range(1, len(elements))]
    for n in wanted:
        table = read(f"section_{n}.csv", lambda p: _read_table(p, SECTION_COLUMNS))
        if table is not None:
            data.sections[n] = table
    data.forces = read("forces.txt", _read_forces) or {}
    data.mass = read("mass.txt", _read_mass) or {}
    return data
