"""gmsh 기반 2D 혼합 격자 자동 생성 (벽면 경계층 사각형 + 외부 삼각형).

형상 파라미터가 같은 케이스(받음각만 다른 케이스)는 메쉬를 공유한다.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .config import ConfigError, safe_name
from .fluent_msh import Boundary, check_msh, write_msh
from .geometry import Geometry, build_geometry, geometry_params, n_flaps, signed_distance
from .mesh_repair import repair_triangles

ROTATED_WAKE_ANGLES = (-5.0, 0.0, 5.0)  # 날개를 회전하는 방식(rotate_aoa)의 기본 후류 세분화 방향 [deg]
MESH_FILE = "mesh.msh"
INFO_FILE = "mesh_info.json"
ERROR_FILE = "mesh_error.txt"
MIN_OQ = 0.1    # 이보다 낮은 메쉬는 설정으로도 해석에 쓸 수 없다
OQ_VERSION = 2  # 2 = 삼각형 등체적 왜도 포함 + 불량 삼각형 국소 수정. 버전 1 메쉬는 Fluent보다 품질을 높게 봤으므로 다시 만든다


@dataclass
class MeshSettings:
    chord: float = 1.0            # 메인익 시위 [m] (메쉬 좌표 스케일)
    reynolds: float = 3e6         # 메인익 시위 기준 레이놀즈수 (첫 셀 높이 계산용)
    y_plus: float = 1.0           # 목표 y+
    growth_rate: float = 1.15     # 경계층 성장률
    bl_thickness: float = 0.02    # 경계층 사각형 영역 최대 두께 [c]
    gap_bl_fraction: float = 0.3  # 슬롯에서 경계층 두께 ≤ 최소간격 × 이 값 (양쪽 물체에서 자라므로 < 0.5)
    surface_cells: int = 200      # 메인익 윗면/아랫면 각각 셀 수
    flap_surface_cells: int = 150 # 플랩 윗면/아랫면 각각 셀 수
    te_cells: int = 6             # 뭉툭한 뒷전 면 셀 수
    surface_bump: float = 0.15    # 앞전/뒷전 집중도 (작을수록 양 끝에 집중)
    near_size: float = 0.01       # 물체 주변 삼각형 크기 [c]
    wake_size: float = 0.01       # 후류 영역 셀 크기 [c]
    wake_length: float = 3.0      # 후류 세분화 길이 [c]
    wake_angles: list = None      # 뒷전에서 뻗는 후류선 각도 [deg] (받음각 범위를 덮도록)
    # 지면이 없을 때(자유류) 영역 모양: "circle" = 원형 원거리 경계, "box" = 직사각형 인클로저
    farfield_shape: str = "circle"
    farfield_radius: float = 50.0 # (circle) 원거리 경계 반지름 [c]
    farfield_size: float = 5.0    # (circle) 원거리 경계 셀 크기 [c]
    farfield_split: bool = False  # (circle) true면 앞쪽 반원 inlet(velocity-inlet) +
                                  # 뒤쪽 반원 outlet(pressure-outlet)으로 나눔 (밀도 일정 비압축 해석용)
    # (box) 직사각형 인클로저: 앞 = inlet(velocity-inlet), 위·아래 = top·bottom(wall,
    #       Fluent에서 미끄럼 벽 = Specified Shear 0), 뒤 = outlet(pressure-outlet)
    box_upstream: float = 20.0    # 앞전 ~ inlet(앞 경계) 거리 [c]
    box_downstream: float = 40.0  # 앞전 ~ outlet(뒤 경계) 거리 [c]
    box_height: float = 20.0      # 시위선 ~ 위쪽/아래쪽 경계 거리 [c] (전체 높이는 2배)
    box_far_size: float = 2.0     # 바깥 경계 셀 크기 [c]
    # 지면이 있을 때 (케이스 변수 ground_clearance): 직사각형 영역
    ground_upstream: float = 5.0     # 메인 앞전 ~ inlet 거리 [c]
    ground_downstream: float = 12.0  # 메인 앞전 ~ outlet 거리 [c]
    ground_height: float = 6.0       # 지면 ~ 위쪽 경계(symmetry) 높이 [c]
    ground_far_size: float = 0.5     # inlet/outlet/top 근처 셀 크기 [c]
    min_quality: float = 0.05     # 허용 최소 셀 품질 (0~1, 삼각형 SICN / 사각형 SJ)
    min_orthogonal_quality: float = 0.1  # 허용 최소 직교 품질 (Fluent 정의). 재메싱 3회 뒤에도 미달이면 해석하지 않음
    refine: float = 1.0           # 메쉬 전체 세분화 비율 (메쉬 독립성 확인용). 1.5면 모든 셀 크기·첫 셀 높이 ÷1.5,
                                  # 표면 셀 수 ×1.5, 경계층 성장률^(1/1.5). 슬롯·지면 통로·뒷전 세분화도 같은 비율
    timeout: float = 300.0        # 형상 하나의 메쉬 생성 제한 시간 [s]. 넘으면 그 형상만 실패 처리 (0 = 제한 없음)

    @classmethod
    def from_dict(cls, data: dict) -> "MeshSettings":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ConfigError(f"[mesh]에 알 수 없는 항목: {', '.join(sorted(unknown))}")
        obj = cls(**data)
        if obj.wake_angles is None:
            obj.wake_angles = [-10.0, 0.0, 10.0, 20.0]
        if obj.farfield_shape not in ("circle", "box"):
            raise ConfigError(f"[mesh] farfield_shape는 'circle' 또는 'box'여야 합니다: {obj.farfield_shape!r}")
        if obj.farfield_shape == "box" and min(obj.box_upstream, obj.box_downstream - 1, obj.box_height) <= 0:
            raise ConfigError("[mesh] box_upstream, box_height는 0보다, box_downstream은 1(시위)보다 커야 합니다.")
        if not obj.refine > 0:
            raise ConfigError(f"[mesh] refine은 0보다 커야 합니다: {obj.refine}")
        if not obj.min_orthogonal_quality >= MIN_OQ:
            raise ConfigError(f"[mesh] min_orthogonal_quality는 {MIN_OQ} 이상이어야 합니다: {obj.min_orthogonal_quality}")
        return obj

    def first_cell_height(self) -> float:
        """평판 난류 마찰계수 추정으로 목표 y+에 맞는 첫 셀 높이 [c] (refine으로 나눔)."""
        cf = 0.026 / self.reynolds ** (1 / 7)
        return self.y_plus / self.refine * math.sqrt(2 / cf) / self.reynolds

    def bl_ratio(self) -> float:
        """경계층 성장률 (refine을 반영: 같은 두께를 refine배 많은 층으로)."""
        return self.growth_rate ** (1 / self.refine)


# 메쉬를 다시 만들 이유가 안 되는 항목 (직교 품질 기준은 is_current가 기록된 품질과 직접 비교한다)
_NOT_IN_FINGERPRINT = ("timeout", "min_orthogonal_quality")
ATTEMPT_BL_FACTORS = (1.0, 0.6, 0.35, 0.8)  # 최초 1회 + 재메싱 3회의 경계층 두께 비율
_ADDED_DEFAULTS = {                         # 나중에 추가된 항목과 그 기본값
    "farfield_split": False, "farfield_shape": "circle",
    "box_upstream": 20.0, "box_downstream": 40.0, "box_height": 20.0, "box_far_size": 2.0,
    "refine": 1.0,
}


@dataclass
class MeshJob:
    name: str
    dir: Path
    geometry_params: dict
    settings: MeshSettings

    @property
    def mesh_file(self) -> Path:
        return self.dir / MESH_FILE

    def fingerprint(self) -> str:
        settings = asdict(self.settings)
        for key in _NOT_IN_FINGERPRINT:
            settings.pop(key, None)
        # 나중에 추가된 항목은 기본값이면 빼서, 기존 메쉬가 불필요하게 다시 만들어지지 않게 한다
        for key, default in _ADDED_DEFAULTS.items():
            if settings.get(key) == default:
                settings.pop(key)
        if settings.get("farfield_shape") == "box":
            # box 위·아래 경계를 inlet → wall(top/bottom)로 바꾼 뒤의 메쉬. 예전 box 메쉬는 다시 만든다
            settings["box_bc"] = "top_bottom_wall"
        payload = json.dumps([self.geometry_params, settings], sort_keys=True, default=str)
        return hashlib.sha1(payload.encode()).hexdigest()[:12]

    def is_current(self) -> bool:
        info = self.dir / INFO_FILE
        if not (self.mesh_file.is_file() and info.is_file()):
            return False
        try:
            data = json.loads(info.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        # 기준 미달 메쉬와 직교 품질 기록이 없거나 예전 계산식인 메쉬는 다시 만든다
        return (data.get("fingerprint") == self.fingerprint() and data.get("oq_version") == OQ_VERSION
                and data.get("min_orthogonal_quality", -1.0) >= self.settings.min_orthogonal_quality)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return Path(str(v)).stem if ("/" in str(v) or "." in str(v)) else str(v)


def mesh_name(params: dict) -> str:
    """메쉬(형상) 이름. 예: 2412c350_4412c120d20g7o5_4412c90d40g5o3
    (요소별 익형 + c코드, 플랩은 d각도 g갭 o오버랩). 케이스 변수 mesh_level이 있으면 끝에 _m<단계>
    (같은 형상을 메쉬 설정만 바꿔 푸는 메쉬 독립성 확인용)."""
    p = geometry_params(params)
    name = _fmt(p["main_airfoil"]) + (f"c{_fmt(p['main_chord'])}" if "main_chord" in p else "")
    for i in range(1, n_flaps(p) + 1):
        name += (f"_{_fmt(p[f'flap{i}_airfoil'])}c{_fmt(p.get(f'flap{i}_chord', ''))}"
                 f"d{_fmt(p.get(f'flap{i}_deflection', 0))}g{_fmt(p.get(f'flap{i}_gap', ''))}"
                 f"o{_fmt(p.get(f'flap{i}_overlap', 0))}")
    if "main_chord" not in p and "chord" in p:
        name += f"_c{_fmt(p['chord'])}"
    if p.get("downforce"):
        name += "_inv"
    if "ground_clearance" in p:
        name += (f"_h{_fmt(p['ground_clearance'])}" + ("le" if p.get("ground_ref") == "main_le" else "")
                 + (f"_a{_fmt(p['aoa'])}" if "aoa" in p else ""))
    elif p.get("rotate_aoa") and "aoa" in p:
        name += f"_a{_fmt(p['aoa'])}"  # 날개를 회전하는 방식: 받음각마다 메쉬
    if params.get("mesh_level") not in (None, ""):
        name += f"_m{_fmt(params['mesh_level'])}"
    return name


def make_job(params: dict, mesh_cfg: dict, meshes_dir: Path) -> MeshJob:
    if "main_airfoil" not in params:
        raise ConfigError("메쉬 생성에는 main_airfoil 변수가 필요합니다 ([constants] 또는 케이스에 지정).")
    geo = geometry_params(params)
    # [mesh] 항목과 같은 이름의 케이스 변수가 있으면 케이스 값 사용 (예: reynolds)
    merged = {**mesh_cfg, **{k: params[k] for k in mesh_cfg.keys() | {f.name for f in fields(MeshSettings)} if k in params}}
    if geo.get("rotate_aoa") and "ground_clearance" not in geo and merged.get("wake_angles") is None:
        # 날개를 회전하는 방식은 유동이 항상 수평이라 후류도 수평 근처로만 세분화한다
        merged["wake_angles"] = list(ROTATED_WAKE_ANGLES)
    settings = MeshSettings.from_dict(merged)
    name = safe_name(mesh_name(params))
    return MeshJob(name, meshes_dir / name, geo, settings)


# ---------------------------------------------------------------- gmsh 메쉬 생성

def _build_gmsh_model(geom: Geometry, s: MeshSettings, bl_thickness: float):
    import gmsh

    geo = gmsh.model.geo
    walls: dict[str, list[int]] = {}
    fan_points: list[int] = []
    te_points: list[int] = []
    lc = 1.0
    f = s.refine  # 메쉬 독립성 확인용 세분화 비율: 모든 크기 ÷f, 셀 수 ×f
    near_size, wake_size = s.near_size / f, s.wake_size / f

    for el in geom.elements:
        xy = el.xy
        n_surf = max(4, round((s.surface_cells if el.name == "main" else s.flap_surface_cells) * f))
        sharp = el.sharp_te
        pts = xy[:-1] if sharp else xy
        tags = [geo.addPoint(x, y, 0, lc) for x, y in pts]
        if sharp:
            tags.append(tags[0])
        le = el.le_index
        upper = geo.addSpline(tags[: le + 1])
        lower = geo.addSpline(tags[le:])
        curves = [upper, lower]
        for c in (upper, lower):
            geo.mesh.setTransfiniteCurve(c, n_surf + 1, "Bump", s.surface_bump)
        if sharp:
            fan_points.append(tags[0])
        else:
            te = geo.addLine(tags[-1], tags[0])
            geo.mesh.setTransfiniteCurve(te, max(2, round(s.te_cells * f)) + 1)
            curves.append(te)
            fan_points += [tags[0], tags[-1]]
        te_points += [tags[0], tags[-1]]
        walls[el.name] = curves

    loops = [geo.addCurveLoop(c) for c in walls.values()]

    ground_y = geom.info.get("ground_y")
    if ground_y is None and s.farfield_shape == "box":
        # 자유류 직사각형 인클로저: 앞 = inlet(velocity-inlet), 위·아래 = top·bottom(wall,
        # Fluent 베이스 케이스에서 미끄럼 벽 = Specified Shear 0으로 설정), 뒤 = outlet(pressure-outlet)
        far_size = s.box_far_size / f
        grow = 0.5 * min(s.box_upstream, s.box_height)
        x0, x1 = -s.box_upstream, s.box_downstream
        y0, y1 = -s.box_height, s.box_height
        c = [geo.addPoint(x, y, 0, lc) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        bottom, right, top, left = (geo.addLine(c[i], c[(i + 1) % 4]) for i in range(4))
        outer_loop = geo.addCurveLoop([bottom, right, top, left])
        outer = {"inlet": ([left], "velocity-inlet"), "top": ([top], "wall"),
                 "bottom": ([bottom], "wall"), "outlet": ([right], "pressure-outlet")}
    elif ground_y is None:
        # 자유류: 원형 원거리 경계 하나 (pressure-far-field)
        R = s.farfield_radius
        far_size = s.farfield_size / f
        grow = 0.5 * R  # 이 거리에 걸쳐 셀이 far_size까지 커짐
        cx = 0.5
        center = geo.addPoint(cx, 0, 0, lc)
        ring = [geo.addPoint(cx + R * math.cos(a), R * math.sin(a), 0, lc)
                for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]
        arcs = [geo.addCircleArc(ring[i], center, ring[(i + 1) % 4]) for i in range(4)]
        outer_loop = geo.addCurveLoop(arcs)
        if s.farfield_split:
            # arcs: 0 = 뒤-위, 1 = 앞-위, 2 = 앞-아래, 3 = 뒤-아래 (반시계)
            outer = {"inlet": ([arcs[1], arcs[2]], "velocity-inlet"),
                     "outlet": ([arcs[3], arcs[0]], "pressure-outlet")}
        else:
            outer = {"farfield": (arcs, "pressure-far-field")}
    else:
        # 지면 효과: 직사각형 영역. 아래 = 지면(wall, Fluent에서 moving wall), 앞 = inlet, 뒤 = outlet, 위 = symmetry
        far_size = s.ground_far_size / f
        grow = 3.0
        x0, x1 = -s.ground_upstream, s.ground_downstream
        y0, y1 = ground_y, ground_y + s.ground_height
        c = [geo.addPoint(x, y, 0, lc) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        bottom, right, top, left = (geo.addLine(c[i], c[(i + 1) % 4]) for i in range(4))
        outer_loop = geo.addCurveLoop([bottom, right, top, left])
        outer = {"ground": ([bottom], "wall"), "outlet": ([right], "pressure-outlet"),
                 "top": ([top], "symmetry"), "inlet": ([left], "velocity-inlet")}
    surface = geo.addPlaneSurface([outer_loop, *loops])
    geo.synchronize()

    for name, curves in walls.items():
        gmsh.model.addPhysicalGroup(1, curves, name=name)
    for name, (curves, _) in outer.items():
        gmsh.model.addPhysicalGroup(1, curves, name=name)
    gmsh.model.addPhysicalGroup(2, [surface], name="fluid")

    fld = gmsh.model.mesh.field
    all_walls = [c for cs in walls.values() for c in cs]

    bl = fld.add("BoundaryLayer")
    fld.setNumbers(bl, "CurvesList", all_walls)
    fld.setNumber(bl, "Size", s.first_cell_height())
    fld.setNumber(bl, "Ratio", s.bl_ratio())
    fld.setNumber(bl, "Thickness", bl_thickness)
    fld.setNumber(bl, "Quads", 1)
    fld.setNumbers(bl, "FanPointsList", fan_points)
    fld.setAsBoundaryLayer(bl)

    dist = fld.add("Distance")
    fld.setNumbers(dist, "CurvesList", all_walls)
    fld.setNumber(dist, "Sampling", 400)
    near = fld.add("Threshold")
    fld.setNumber(near, "InField", dist)
    fld.setNumber(near, "SizeMin", near_size)
    fld.setNumber(near, "SizeMax", far_size)
    fld.setNumber(near, "DistMin", 0.05)
    fld.setNumber(near, "DistMax", grow)
    fld.setNumber(near, "Sigmoid", 0)

    # 후류: 각 물체 뒷전에서 여러 각도로 뻗는 선 주변을 세분화 (받음각이 바뀌어도 메쉬 공유)
    wake_pts = []
    for el in geom.elements:
        te = 0.5 * (el.te_upper + el.te_lower)
        # 다운포스(뒤집힌) 형상은 유입 각도가 반대라 후류 방향도 거울상
        for ang in ([-a for a in s.wake_angles] if geom.info.get("downforce") else s.wake_angles):
            d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
            for k in np.arange(0.02, s.wake_length, wake_size * 2):
                x, y = te + k * d
                if ground_y is not None and y < ground_y + 0.01:
                    break  # 지면 아래로 내려가는 후류선은 자름
                wake_pts.append(geo.addPoint(x, y, 0, lc))
    geo.synchronize()
    wake_dist = fld.add("Distance")
    fld.setNumbers(wake_dist, "PointsList", wake_pts)
    wake = fld.add("Threshold")
    fld.setNumber(wake, "InField", wake_dist)
    fld.setNumber(wake, "SizeMin", wake_size)
    fld.setNumber(wake, "SizeMax", far_size)
    fld.setNumber(wake, "DistMin", 0.02)
    fld.setNumber(wake, "DistMax", grow)
    fld.setNumber(wake, "Sigmoid", 0)

    # 뒷전: 경계층 부채꼴(fan) 바깥 삼각형이 찌그러지지 않도록 경계층 두께보다 잘게 세분화
    te_all = fld.add("Distance")
    fld.setNumbers(te_all, "PointsList", te_points)
    te_ref = fld.add("Threshold")
    fld.setNumber(te_ref, "InField", te_all)
    fld.setNumber(te_ref, "SizeMin", min(near_size, max(bl_thickness / 5, 1e-4) / f))
    fld.setNumber(te_ref, "SizeMax", far_size)
    fld.setNumber(te_ref, "DistMin", 3 * bl_thickness)
    fld.setNumber(te_ref, "DistMax", grow)

    size_fields = [near, wake, te_ref]
    h = (max(min(float(el.xy[:, 1].min()) for el in geom.elements) - ground_y, 1e-3)
         if ground_y is not None else None)
    if h is not None and h < 1.0:
        # 날개와 지면 사이 통로: 지상고의 1/8 크기로 세분화 (날개 아래 지면 구간).
        # 지상고가 메인 코드 이상이면 반경 1.2h 영역 전체가 벽 근처 크기로 채워져 셀 수가 폭증하므로 하지 않는다
        xs = np.concatenate([el.xy[:, 0] for el in geom.elements])
        gpts = [geo.addPoint(x, ground_y, 0, lc)
                for x in np.arange(xs.min() - 0.5, xs.max() + 1.5, min(near_size, h / 8 / f))]
        geo.synchronize()
        g_dist = fld.add("Distance")
        fld.setNumbers(g_dist, "PointsList", gpts)
        g_ref = fld.add("Threshold")
        fld.setNumber(g_ref, "InField", g_dist)
        fld.setNumber(g_ref, "SizeMin", min(near_size, h / 8 / f))
        fld.setNumber(g_ref, "SizeMax", far_size)
        fld.setNumber(g_ref, "DistMin", 1.2 * h)
        fld.setNumber(g_ref, "DistMax", 1.0)
        size_fields.append(g_ref)
    for i, flap in enumerate(geom.info.get("flaps", [])):
        # 슬롯 영역: 앞 요소 뒷전 주변을 그 슬롯의 최소 간격 기준으로 세분화
        gap = max(flap["clearance_c"], 1e-4)
        te_dist = fld.add("Distance")
        fld.setNumbers(te_dist, "PointsList", te_points[2 * i: 2 * i + 2])
        slot = fld.add("Threshold")
        fld.setNumber(slot, "InField", te_dist)
        fld.setNumber(slot, "SizeMin", min(near_size, gap / 6 / f))
        fld.setNumber(slot, "SizeMax", far_size)
        fld.setNumber(slot, "DistMin", 2 * gap + 0.01)
        fld.setNumber(slot, "DistMax", 0.3)
        size_fields.append(slot)

    bg = fld.add("Min")
    fld.setNumbers(bg, "FieldsList", size_fields)
    fld.setAsBackgroundMesh(bg)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    return walls, outer


def _extract(walls: dict, outer: dict) -> tuple[np.ndarray, list, list[Boundary], float]:
    import gmsh

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = coords.reshape(-1, 3)
    index = {int(t): i for i, t in enumerate(node_tags)}

    cells, q_min = [], 1.0
    etypes, etags, enodes = gmsh.model.mesh.getElements(2)
    for et, tags, nodes in zip(etypes, etags, enodes):
        # 사각형: 뒤틀림(scaled Jacobian). 경계층 사각형은 종횡비가 커서 SICN이 낮게 나오는 게 정상이다.
        # 삼각형은 국소 수정(repair_triangles) 뒤에 SICN으로 평가한다 (_triangle_sicn).
        if et not in (2, 3):
            raise ConfigError(f"지원하지 않는 2D 요소 타입: {et}")
        nodes = nodes.reshape(-1, 3 if et == 2 else 4)
        cells += [tuple(index[int(n)] for n in row) for row in nodes]
        if et == 3:
            q_min = min(q_min, float(np.min(gmsh.model.mesh.getElementQualities(tags, "minSJ"))))

    used = sorted({n for c in cells for n in c})
    remap = {old: new for new, old in enumerate(used)}
    nodes_xy = xyz[used, :2]
    cells = [tuple(remap[n] for n in c) for c in cells]

    boundaries = []
    named = [(n, c, "wall") for n, c in walls.items()] + [(n, c, bc) for n, (c, bc) in outer.items()]
    for name, curves, bc in named:
        edges = []
        for c in curves:
            _, _, enodes1 = gmsh.model.mesh.getElements(1, c)
            for row in enodes1[0].reshape(-1, 2):
                edges.append((remap[index[int(row[0])]], remap[index[int(row[1])]]))
        boundaries.append(Boundary(name, bc, edges))
    return nodes_xy, cells, boundaries, q_min


def _triangle_sicn(nodes: np.ndarray, cells: list) -> float:
    """삼각형 최소 SICN (gmsh minSICN과 같은 값: 4√3·면적 / 변 길이 제곱합)."""
    tri = np.array([c for c in cells if len(c) == 3], int).reshape(-1, 3)
    if not len(tri):
        return 1.0
    a, b, c = (nodes[tri[:, k]] for k in range(3))
    u, v = b - a, c - a
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    return float((4 * math.sqrt(3) * area / ((u**2).sum(1) + (v**2).sum(1) + ((c - b) ** 2).sum(1))).min())


def _worker_main(conn, func, args) -> None:
    """작업 프로세스 본체: func(*args) 결과나 오류를 파이프로 돌려준다."""
    try:
        try:
            msg = ("ok", func(*args))
        except ConfigError as exc:
            msg = ("config_error", str(exc))
        except Exception as exc:  # 예외 객체는 피클이 안 될 수 있어 글자로 보낸다
            msg = ("error", f"{type(exc).__name__}: {exc}")
        conn.send(msg)
    finally:
        conn.close()


class MeshWorkerError(RuntimeError):
    """작업 프로세스 안에서 난 예상 못 한 오류 (메시지 = "오류 종류: 내용")."""


class MeshWorker:
    """메쉬 생성을 별도 프로세스에서 실행한다 (gmsh가 멈추거나 죽는 형상이 있어도 그 형상만 실패).

    형상마다 새 프로세스에서 만든다: gmsh는 한 프로세스 안에서 앞서 만든 메쉬에 따라(메모리 배치 등)
    같은 설정이어도 셀이 조금씩 달라지는데, 새 프로세스의 첫 메쉬는 항상 같다. 그래서 만드는 순서·동시 개수·
    팀원 분담(--part)과 관계없이 같은 메쉬가 나온다.

    프로세스를 직접 띄우고 파이프로 결과를 받는다. multiprocessing.Pool은 작업 프로세스가 죽어도(gmsh
    세그폴트 등) 알려 주지 않아서 결과를 끝없이 기다리게 된다. 파이프는 상대가 죽으면 바로 닫히므로
    시간 제한을 기다리지 않고 그 형상만 실패 처리할 수 있다.
    """

    def __init__(self):
        self._proc = None

    def __enter__(self) -> "MeshWorker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self, kill: bool = False) -> None:
        """실행 중인 작업 프로세스를 정리한다. kill=True면 기다리지 않고 바로 끝낸다 (다른 스레드에서 불러도 됨)."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if kill and proc.is_alive():
            proc.kill()
        proc.join()

    def run(self, job: MeshJob, root: Path, plots: bool, stop=None) -> dict:
        """작업 프로세스에서 메쉬 생성. stop(threading.Event)이 켜지면 바로 프로세스를 끝내고 중단한다."""
        return self._call(_generate, (job, root, plots), job.name, job.settings.timeout, stop)

    def _call(self, func, args: tuple, name: str, timeout: float | None, stop=None):
        """새 프로세스에서 func(*args)를 실행하고 결과를 돌려준다. 시간 초과·중단·비정상 종료는 ConfigError."""
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        deadline = time.monotonic() + timeout if timeout and timeout > 0 else None
        recv, send = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_worker_main, args=(send, func, args), daemon=True)
        proc.start()
        send.close()  # 이쪽 복사본을 닫아야 작업 프로세스가 죽었을 때 recv가 EOF를 본다
        self._proc = proc
        try:
            while not recv.poll(0.5):
                if stop is not None and stop.is_set():
                    self.close(kill=True)
                    raise ConfigError(f"중단됨 ({name})")
                if deadline is not None and time.monotonic() >= deadline:
                    self.close(kill=True)
                    raise ConfigError(f"메쉬 생성 시간 초과 ({timeout:g}초, {name}). "
                                      "형상 좌표(뒷전이 겹치거나 꼬인 곳)를 확인하세요.")
            try:
                kind, payload = recv.recv()
            except (EOFError, OSError):
                # 결과를 보내기 전에 프로세스가 사라짐: gmsh 내부 충돌(세그폴트), 메모리 부족으로 강제 종료 등
                proc.join(5)
                raise ConfigError(f"메쉬 작업 프로세스가 비정상 종료했습니다 (종료 코드 {proc.exitcode}, {name}). "
                                  "gmsh 내부 충돌이나 메모리 부족일 수 있습니다. 형상 좌표를 확인하고, "
                                  "메모리가 부족하면 mesh -j 를 줄이세요.") from None
        finally:
            recv.close()
            self.close(kill=True)
        if kind == "ok":
            return payload
        if kind == "config_error":
            raise ConfigError(payload)
        raise MeshWorkerError(payload)


_BLAS_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def single_thread_blas():
    """이 안에서 새로 띄우는(spawn) 작업 프로세스는 행렬 계산(BLAS) 스레드를 1개만 쓴다.

    프로세스 여러 개가 각자 코어 수만큼 스레드를 띄우면 서로 경합해 수십 배 느려진다.
    spawn으로 띄운 프로세스는 numpy를 불러오기 전에 이 환경변수를 읽는다.
    """
    saved = {k: os.environ.get(k) for k in _BLAS_THREAD_VARS}
    os.environ.update({k: "1" for k in _BLAS_THREAD_VARS})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def generate_mesh(job: MeshJob, root: Path, plots: bool = True, worker: MeshWorker | None = None,
                  stop=None) -> dict:
    """메쉬 생성 → mesh.msh, mesh_info.json, 이미지 저장. 실패 시 ConfigError.

    worker를 주면 그 작업 프로세스에서 만든다(재사용). 없으면 settings.timeout > 0 일 때만 별도
    프로세스에서 시간 제한을 두고 실행한다. 예상 못 한 오류도 ConfigError로 바꿔 그 형상만 실패 처리한다.
    """
    job.dir.mkdir(parents=True, exist_ok=True)
    # 재생성이 실패했을 때 이전 설정의 메쉬가 쓰이지 않도록 먼저 지운다
    for name in (MESH_FILE, INFO_FILE, ERROR_FILE):
        (job.dir / name).unlink(missing_ok=True)
    try:
        if worker is not None:
            info = worker.run(job, root, plots, stop)
        elif not job.settings.timeout or job.settings.timeout <= 0:
            info = _generate(job, root, plots)
        else:
            with MeshWorker() as w:
                info = w.run(job, root, plots)
    except ConfigError as exc:
        # 검증에 실패한 메쉬 파일이 남으면 run 이 그 메쉬로 계산하므로 지운다
        (job.dir / MESH_FILE).unlink(missing_ok=True)
        (job.dir / ERROR_FILE).write_text(str(exc), encoding="utf-8")
        raise
    except Exception as exc:  # gmsh 밖(메쉬 파일 쓰기·검증 등)에서 난 오류도 그 형상만 실패
        (job.dir / MESH_FILE).unlink(missing_ok=True)
        detail = str(exc) if isinstance(exc, MeshWorkerError) else f"{type(exc).__name__}: {exc}"
        msg = f"메쉬 생성 오류 ({job.name}): {detail}"
        (job.dir / ERROR_FILE).write_text(msg, encoding="utf-8")
        raise ConfigError(msg) from exc
    return info


def _nearest_element(geom: Geometry, x: float, y: float) -> str:
    p = np.array([[x, y]])
    return min(geom.elements, key=lambda el: abs(signed_distance(p, el.xy)[0])).name


def _generate(job: MeshJob, root: Path, plots: bool) -> dict:
    import gmsh

    s = job.settings
    geom = build_geometry(job.geometry_params, root)

    max_bl = s.bl_thickness
    if len(geom.elements) > 1:
        max_bl = min(max_bl, s.gap_bl_fraction * geom.info["min_clearance"])
    if geom.info.get("ground_y") is not None:
        lowest = min(float(el.xy[:, 1].min()) for el in geom.elements)
        max_bl = min(max_bl, s.gap_bl_fraction * (lowest - geom.info["ground_y"]))

    errors = []
    for attempt, factor in enumerate(ATTEMPT_BL_FACTORS, start=1):
        bl_thickness = max_bl * factor
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(job.name)
            walls, outer = _build_gmsh_model(geom, s, bl_thickness)
            gmsh.model.mesh.generate(2)
            nodes, cells, boundaries, q_min = _extract(walls, outer)
            fixed = {n for b in boundaries for edge in b.edges for n in edge}
            nodes, cells, _ = repair_triangles(nodes, cells, fixed)
            q_min = min(q_min, _triangle_sicn(nodes, cells))
        except Exception as exc:  # gmsh 내부 오류
            errors.append(f"시도 {attempt}: {exc}")
            continue
        finally:
            gmsh.finalize()
        nodes = nodes * s.chord
        try:
            stats = write_msh(job.mesh_file, nodes, cells, boundaries)
            check = check_msh(job.mesh_file)
        except ValueError as exc:
            errors.append(f"시도 {attempt}: {exc}")
            continue
        if check["bad_cells"] or check["open_cells"]:
            errors.append(f"시도 {attempt}: 뒤집힌 셀 {check['bad_cells']}개, 닫히지 않은 셀 {check['open_cells']}개")
            continue
        for cell in check["worst_cells"]:
            cell["near"] = _nearest_element(geom, cell["x"] / s.chord, cell["y"] / s.chord)
        def positions(cells):
            return ", ".join(f"({c['x']:.5f}, {c['y']:.5f}) m {c['near']} 근처 {c['oq']:.3f}" for c in cells)

        if q_min < s.min_quality:
            errors.append(f"시도 {attempt}: 최소 셀 품질 {q_min:.3f} < {s.min_quality}, 직교 품질이 낮은 셀 "
                          + positions(check["worst_cells"]))
            continue
        if check["min_orthogonal_quality"] < s.min_orthogonal_quality:
            errors.append(f"시도 {attempt}: 최소 직교 품질 {check['min_orthogonal_quality']:.3f} < "
                          f"{s.min_orthogonal_quality:g} (0.1 미만 {check['cells_oq_below_0.1']}개), 불량 셀 "
                          + positions(c for c in check["worst_cells"] if c["oq"] < s.min_orthogonal_quality))
            continue
        break
    else:
        raise ConfigError(f"메쉬 생성 실패 ({job.name}): " + " / ".join(errors))

    h1 = s.first_cell_height()
    info = {
        "name": job.name,
        "fingerprint": job.fingerprint(),
        "geometry": job.geometry_params,
        "geometry_info": geom.info,
        "settings": asdict(s),
        "first_cell_height_c": h1,
        "first_cell_height_m": h1 * s.chord,
        "bl_thickness_c": bl_thickness,
        "bl_layers": int(math.log(1 + bl_thickness * (s.bl_ratio() - 1) / h1) / math.log(s.bl_ratio())),
        "min_quality": q_min,
        "min_orthogonal_quality": check["min_orthogonal_quality"],  # Fluent Mesh > Quality 와 같은 정의
        "cells_oq_below_0.1": check["cells_oq_below_0.1"],
        "oq_version": OQ_VERSION,
        "worst_cells": check["worst_cells"],
        "attempts": attempt,
        **stats,
    }
    (job.dir / INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    if plots:
        from .plots import plot_geometry, plot_mesh
        plot_geometry(geom, job.dir / "geometry.png", title=job.name)
        plot_mesh(nodes / s.chord, cells, geom, job.dir, title=job.name)
    return info
