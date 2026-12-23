"""분석 지표 계산: 표면·단면 데이터와 힘 이력 → 규칙이 쓰는 숫자.

값을 구할 수 없으면 None (규칙 엔진이 "판정 안 함"으로 표시). 박리가 없으면 sep_xc = 1 (뒷전까지 부착).
"""

from __future__ import annotations

import math

import numpy as np

from .casedata import CaseData
from .geometry import Element, Geometry

HISTORY_WINDOW = 500   # 힘 변화를 비교하는 평균 구간의 최대 길이
MIN_RUN = 3            # 전단응력 부호가 이 개수 이상 이어져야 박리·재부착으로 본다 (한두 셀의 잡음 제외)
STAGNATION_SKIP = 0.01 # 정체점에서 이 거리[코드] 안쪽의 부호 변화는 무시
TE_LIMIT = 0.985       # 이보다 뒤(x/c)는 뒷전 면의 영향이라 판정에 쓰지 않는다
MIN_REATTACH = 0.02    # 부착 구간이 이 거리[코드]보다 짧으면 재부착으로 보지 않는다 (박리를 놓치지 않게)
COEF_FLOOR = (0.1, 0.001)  # 힘 변화 비율의 분모 최솟값 (Cl, Cd). Cl이 0에 가까운 대칭 익형 대비
MIN_BUBBLE = 0.005     # 이보다 짧은 역류 구간[코드]은 버블로 보지 않는다

ELEMENT_KEYS = ("cp_min", "cp_min_xc", "recovery", "recovery_slope", "sep_xc", "bubble_start", "bubble_end",
                "bubble_length", "reversed_first", "reversed_count", "sep_xc_pressure", "yplus_max", "yplus_over", "load_N", "load_share",
                "load_ratio", "drag_p_N", "drag_v_N")
CASE_KEYS = ("orthogonal_quality", "force_change", "iters", "conv_state", "cl_amplitude", "snapshot_error", "mass_imbalance", "yplus_over_total",
             "has_ground", "ground_speed_error", "drag_pressure_share", "wake_loss_first",
             "wake_loss_last", "wake_growth", "wake_growth_x")


def surface_line(table: dict, el: Element, chord: float) -> dict[str, np.ndarray]:
    """표면 셀을 윤곽선 순서(윗면 뒷전 → 앞전 → 아랫면 뒷전)로 정렬하고 요소 코드 좌표 x/c를 붙인다."""
    contour = el.xy * chord
    p = np.column_stack([table["x"], table["y"]])
    a, b = contour[:-1], contour[1:]
    ab = b - a
    seg = np.linalg.norm(ab, axis=1)
    t = np.clip(((p[:, None] - a[None]) * ab[None]).sum(2) / np.maximum(seg**2, 1e-30)[None], 0, 1)
    d = np.linalg.norm(p[:, None] - (a[None] + t[..., None] * ab[None]), axis=2)
    k = d.argmin(1)
    s = np.concatenate([[0], np.cumsum(seg)])[k] + t[np.arange(len(p)), k] * seg[k]
    order = np.argsort(s, kind="stable")
    p, s, k = p[order], s[order], k[order]
    tangent = ab[k] / np.maximum(seg[k], 1e-30)[:, None]
    le = contour[el.le_index]
    axis = 0.5 * (contour[0] + contour[-1]) - le
    c = float(np.linalg.norm(axis))
    tau = np.column_stack([table["tau_x"], table["tau_y"]])[order]
    return {"s": s / c, "xc": (p - le) @ axis / c**2, "x": p[:, 0], "y": p[:, 1], "chord": c,
            "cp": table["cp"][order], "yplus": table["yplus"][order], "tau_s": (tau * tangent).sum(1),
            "weight": np.gradient(s) if len(s) > 1 else np.ones(1)}


def branches(line: dict, downforce: bool) -> dict[str, dict[str, np.ndarray]]:
    """정체점에서 뒷전으로 가는 두 갈래: suction(흡입면), pressure(압력면). tau는 뒷전 방향이 +."""
    front = np.flatnonzero(line["xc"] < 0.5)
    stag = int(front[np.argmax(line["cp"][front])])
    up, low = np.arange(stag, -1, -1), np.arange(stag, len(line["s"]))
    out = {}
    for name, idx, sign in (("pressure" if downforce else "suction", up, -1.0),
                            ("suction" if downforce else "pressure", low, 1.0)):
        out[name] = {"xc": line["xc"][idx], "cp": line["cp"][idx], "tau": sign * line["tau_s"][idx],
                     "dist": abs(line["s"][idx] - line["s"][stag])}
    return out


def reversed_zones(branch: dict) -> list[tuple[float, float | None]]:
    """역류 구간 [(시작 x/c, 재부착 x/c 또는 None)]. None = 뒷전까지 이어진 박리."""
    ok = (branch["dist"] > STAGNATION_SKIP) & (branch["xc"] < TE_LIMIT)
    xc, tau, dist = branch["xc"][ok], branch["tau"][ok], branch["dist"][ok]
    zones, start, i = [], None, 0
    while i < len(tau):
        run = 1
        while i + run < len(tau) and (tau[i + run] < 0) == (tau[i] < 0):
            run += 1
        reverse = tau[i] < 0
        long_enough = reverse or dist[min(i + run, len(tau) - 1)] - dist[i] >= MIN_REATTACH
        if run >= MIN_RUN and long_enough and reverse != (start is not None):
            if i == 0:
                x = float(xc[0])
            else:
                f = tau[i - 1] / (tau[i - 1] - tau[i]) if tau[i - 1] != tau[i] else 0.5
                x = float(xc[i - 1] + f * (xc[i] - xc[i - 1]))
            if reverse:
                start = x
            else:
                zones.append((start, x))
                start = None
        i += run
    if start is not None:
        zones.append((start, None))
    return zones


def _element_metrics(line: dict, downforce: bool, yplus_limit: float) -> dict:
    side = branches(line, downforce)
    suction = side["suction"]
    out: dict = {}
    k = int(np.argmin(suction["cp"]))
    cp_min, x_min = float(suction["cp"][k]), float(suction["xc"][k])
    rear = suction["xc"] < TE_LIMIT
    cp_te, x_te = float(suction["cp"][rear][-1]), float(suction["xc"][rear][-1])
    out.update(cp_min=cp_min, cp_min_xc=x_min)
    if x_te > x_min and cp_min < 1:
        out.update(recovery=(cp_te - cp_min) / (1 - cp_min), recovery_slope=(cp_te - cp_min) / (x_te - x_min))
    zones = reversed_zones(suction)
    out["sep_xc"] = next((a for a, b in zones if b is None), 1.0)
    bubbles = [(a, b) for a, b in zones if b is not None and abs(b - a) >= MIN_BUBBLE]
    real = [(a, b) for a, b in zones if b is None or abs(b - a) >= MIN_BUBBLE]
    out["reversed_count"], out["reversed_first"] = len(real), real[0][0] if real else 1.0
    longest = max(bubbles, key=lambda z: z[1] - z[0], default=None)
    out["bubble_length"] = longest[1] - longest[0] if longest else 0.0
    if longest:
        out["bubble_start"], out["bubble_end"] = longest
    out["sep_xc_pressure"] = next((a for a, b in reversed_zones(side["pressure"]) if b is None), 1.0)
    out["yplus_max"] = float(line["yplus"].max())
    out["yplus_over"] = float(line["weight"][line["yplus"] > yplus_limit].sum() / line["weight"].sum())
    return out


def _integrate(f: np.ndarray, x: np.ndarray) -> float:
    return float(0.5 * (f[1:] + f[:-1]) @ np.diff(x))


def _wake(data: CaseData, q: float, chord: float) -> dict:
    """후류 단면마다 전압 손실 ∫(q − p_t)dy / (q·c)와 이웃 단면 사이 최대 증가 비율."""
    # 기준은 자유류 전압(게이지 정압 0이므로 q). 단면 최댓값을 쓰면 한 점의 오버슈트가 폭 전체에 곱해진다
    loss = []
    for name in sorted(n for n in data.sections if n.startswith("wake-")):
        s = data.sections[name]
        order = np.argsort(s["y"])
        y, pt = s["y"][order], s["p_total"][order]
        loss.append((float(s["x"][0]), _integrate(q - pt, y) / (q * chord)))
    if not loss:
        return {}
    out = {"wake_loss_first": loss[0][1], "wake_loss_last": loss[-1][1]}
    steps = [(b[1] / a[1], b[0]) for a, b in zip(loss, loss[1:]) if a[1] > 0]
    if steps:
        out["wake_growth"], out["wake_growth_x"] = max(steps)
    return out


def force_change(history) -> float | None:
    """마지막 두 구간의 평균이 500회당 얼마나 변했는지 (Cl, Cd 중 큰 쪽의 비율). 1,000회 미만이면 None.

    구간은 500회, 2,000회보다 짧으면 이력의 1/4 (앞 절반은 초기화 직후의 흔들림이라 쓰지 않는다)."""
    if history is None or len(history[0]) < 2 * HISTORY_WINDOW:
        return None
    window = min(HISTORY_WINDOW, len(history[0]) // 4)
    changes = []
    for h, floor in zip(history, COEF_FLOOR):
        new, old = np.mean(h[-window:]), np.mean(h[-2 * window:-window])
        changes.append(abs(new - old) / max(abs(old), floor) * HISTORY_WINDOW / window)
    return float(max(changes))


def case_metrics(data: CaseData, row: dict, geom: Geometry, history=None, mesh_info: dict | None = None,
                 yplus_limit: float = 2.0) -> dict:
    """{"case": {CASE_KEYS}, "elements": {요소: {ELEMENT_KEYS}}, "lines": 그림용 표면 데이터}."""
    chord, v = float(row["chord"]), float(row["velocity"])
    q = 0.5 * float(row.get("density", 1.225)) * v**2
    downforce = bool(row.get("downforce"))
    case: dict = dict.fromkeys(CASE_KEYS)
    case.update(iters=len(history[0]) if history is not None else 0, conv_state=row.get("conv_state"),
                force_change=force_change(history), has_ground=geom.info.get("ground_y") is not None,
                orthogonal_quality=(mesh_info or {}).get("min_orthogonal_quality"))
    cl = row.get("cl")
    if isinstance(row.get("conv_cl_amp"), float) and cl:
        case["cl_amplitude"] = row["conv_cl_amp"] / abs(cl)
    if data.mass.get("inlet"):
        case["mass_imbalance"] = abs(data.mass["Net"] / data.mass["inlet"])
    if data.ground_u is not None:
        case["ground_speed_error"] = abs(data.ground_u - v) / v

    elements, lines = {}, {}
    total_chord = 0.0
    for el in geom.elements:
        m = elements[el.name] = dict.fromkeys(ELEMENT_KEYS)
        c = float(np.linalg.norm(0.5 * (el.xy[0] + el.xy[-1]) - el.xy[el.le_index])) * chord
        total_chord += c
        m["chord_m"] = c
        if el.name in data.surfaces:
            lines[el.name] = surface_line(data.surfaces[el.name], el, chord)
            m.update(_element_metrics(lines[el.name], downforce, yplus_limit))
    if len(lines) == len(elements):
        weight = {n: ln["weight"].sum() for n, ln in lines.items()}
        case["yplus_over_total"] = float(sum(elements[n]["yplus_over"] * w for n, w in weight.items())
                                         / sum(weight.values()))
    if all(n in data.forces for n in elements):
        a = math.radians(float(row.get("flow_angle", 0.0)))
        sign = -1.0 if downforce else 1.0
        for n, m in elements.items():
            f = data.forces[n]
            m["drag_p_N"] = f["px"] * math.cos(a) + f["py"] * math.sin(a)
            m["drag_v_N"] = f["vx"] * math.cos(a) + f["vy"] * math.sin(a)
            m["load_N"] = sign * ((f["py"] + f["vy"]) * math.cos(a) - (f["px"] + f["vx"]) * math.sin(a))
        load = sum(m["load_N"] for m in elements.values())
        if cl:  # 표면·단면 데이터는 마지막 반복의 순간값: 평균 힘과 얼마나 다른지
            case["snapshot_error"] = abs(load / (q * chord * cl) - 1)
        if all(isinstance(row.get(f"cl-{n}"), float) for n in elements):  # 있으면 평균 힘을 쓴다
            for n, m in elements.items():
                m["load_N"] = q * chord * row[f"cl-{n}"]
            load = sum(m["load_N"] for m in elements.values())
        for m in elements.values():
            if load:
                m["load_share"] = m["load_N"] / load
                m["load_ratio"] = m["load_share"] / (m["chord_m"] / total_chord)
        pressure = sum(m["drag_p_N"] for m in elements.values())
        drag = pressure + sum(m["drag_v_N"] for m in elements.values())
        if drag > 0:
            case["drag_pressure_share"] = pressure / drag
    case.update(_wake(data, q, chord))
    return {"case": case, "elements": elements, "lines": lines}
