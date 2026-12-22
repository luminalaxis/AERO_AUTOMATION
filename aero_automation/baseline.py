"""기준안과의 비교: 비교 자격 → 유의성 → 어느 요소와 위치에서 변했는지."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CONDITIONS = {"velocity": "속도", "density": "밀도", "aoa": "받음각", "flow_angle": "유동 각도", "ground_clearance": "지상고", "ground_ref": "지상고 기준",
              "downforce": "양력 방향", "turbulence_model": "난류 모델"}
# 형상·속도에 따라 자동으로 바뀌는 항목이라 메쉬 규칙 비교에서 뺀다
_MESH_IGNORED = ("chord", "reynolds", "timeout")
SAME, UNDECIDED, BETTER, WORSE = "차이 없음", "판정 불가", "개선", "악화"


@dataclass
class Comparison:
    blocked: list[str] = field(default_factory=list)
    quantities: list[dict] = field(default_factory=list)  # name, new, base, delta, limit, verdict, note
    elements: list[dict] = field(default_factory=list)    # element, delta_N, changed (|ΔN| 큰 순)
    modified: list[str] = field(default_factory=list)     # 바꾼 요소
    warning: str = ""
    location: str = ""


def load_gci(paths: list[Path]) -> dict[str, float]:
    """gci.csv에서 cl, cd의 보통 메쉬 GCI 최댓값(비율). 하나라도 수렴하지 않은 항목은 쓰지 않는다."""
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        return {}
    values: dict[str, list[float]] = {}
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("quantity") in ("cl", "cd"):
                try:
                    values.setdefault(r["quantity"], []).append(float(r.get("gci_medium") or "nan"))
                except ValueError:
                    values.setdefault(r["quantity"], []).append(math.nan)
    return {k: max(v) for k, v in values.items() if all(math.isfinite(x) for x in v)}


def _eligibility(new: dict, base: dict) -> list[str]:
    problems = []
    for key, label in CONDITIONS.items():
        a, b = new["row"].get(key), base["row"].get(key)
        if key == "turbulence_model" and (a is None or b is None):
            problems.append("난류 모델 기록 없음 ([constants] turbulence_model을 지정하세요)")
        elif isinstance(a, float) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-9):
            continue
        elif a != b:
            problems.append(f"{label}이(가) 다름: {a} / {b}")
    a, b = (dict((s["mesh_info"] or {}).get("settings", {})) for s in (new, base))
    if not a or not b:
        problems.append("메쉬 설정 기록 없음")
    elif diff := sorted(k for k in set(a) | set(b) if k not in _MESH_IGNORED and a.get(k) != b.get(k)):
        problems.append(f"메쉬 규칙이 다름: {', '.join(diff)}")
    if (new["row"].get("base_case") == base["row"].get("base_case") and new.get("base_hash") and base.get("base_hash")
            and new["base_hash"] != base["base_hash"]):
        problems.append("베이스 케이스 파일이 두 해석 사이에 바뀜")
    return problems


def judge(name: str, new: float, base: float, u_new: float | None, u_base: float | None,
          higher_is_better: bool) -> dict:
    """차이가 2√(u₁² + u₂²)보다 클 때만 개선/악화. u = 불확도 (같은 단위), None이면 격자 오차를 모름."""
    delta = new - base
    out = {"name": name, "new": new, "base": base, "delta": delta, "limit": None, "note": ""}
    if u_new is not None and u_base is not None:
        out["limit"] = 2 * math.hypot(u_new, u_base)
    if delta == 0:
        out["verdict"] = SAME
    elif out["limit"] is None:
        out.update(verdict=UNDECIDED, note="격자 오차 없음 (mesh_study.toml로 gci 실행 필요)")
    elif abs(delta) <= out["limit"]:
        out.update(verdict=UNDECIDED, note="차이가 불확도보다 작음")
    else:
        out["verdict"] = BETTER if (delta > 0) == higher_is_better else WORSE
    return out


def _uncertainty(row: dict, coef: str, gci: dict[str, float]) -> float | None:
    if coef not in gci or not isinstance(row.get(f"conv_{coef}_std"), float):
        return None
    q = 0.5 * row.get("density", 1.225) * row["velocity"] ** 2 * row["chord"]
    return q * math.hypot(row[f"conv_{coef}_std"], gci[coef] * abs(row[coef]))


def modified_elements(new: dict, base: dict, elements: list[str]) -> list[str]:
    return [e for e in elements
            if any(new.get(k) != base.get(k) for k in set(new) | set(base) if k.startswith(e + "_"))]


def _cumulative(lines: dict, q: float, downforce: bool, grid: np.ndarray) -> np.ndarray:
    """표면 압력이 만드는 (다운포스면 아래 방향) 힘을 전역 x로 누적 [N/m]."""
    x, f = [], []
    for ln in lines.values():
        dx = np.gradient(ln["x"])
        # 윤곽선은 반시계 방향(윗면 뒷전 → 앞전 → 아랫면): 바깥 법선의 y 성분 · ds = −dx
        x.append(ln["x"])
        f.append(q * ln["cp"] * dx * (-1.0 if downforce else 1.0))
    x, f = np.concatenate(x), np.concatenate(f)
    order = np.argsort(x)
    return np.interp(grid, x[order], np.cumsum(f[order]))


def compare_cases(new: dict, base: dict, gci: dict[str, float]) -> Comparison:
    """new, base: report.analyze()의 결과 (row, metrics, mesh_info, base_hash)."""
    out = Comparison(blocked=_eligibility(new, base))
    if out.blocked:
        return out
    r1, r0 = new["row"], base["row"]
    lift = "downforce_N_per_m" if r1.get("downforce") else "lift_N_per_m"
    for coef, key, name, better in (("cl", lift, "다운포스" if r1.get("downforce") else "양력", True),
                                    ("cd", "drag_N_per_m", "항력", False)):
        if isinstance(r1.get(key), float) and isinstance(r0.get(key), float):
            out.quantities.append(judge(name, r1[key], r0[key], _uncertainty(r1, coef, gci),
                                        _uncertainty(r0, coef, gci), better))
    m1, m0 = new["metrics"]["elements"], base["metrics"]["elements"]
    names = list(dict.fromkeys([*m1, *m0]))
    out.modified = modified_elements(r1, r0, names)
    for n in names:
        a, b = (m.get(n, {}).get("load_N") if n in m else 0.0 for m in (m1, m0))
        if a is not None and b is not None:
            out.elements.append({"element": n, "delta_N": a - b, "changed": n in out.modified})
    out.elements.sort(key=lambda e: -abs(e["delta_N"]))
    # 요소별 불확도는 따로 없으므로 전체 양력의 유의성 기준을 쓴다. 기준을 모르면 원인 위치도 말하지 않는다
    limit = next((q["limit"] for q in out.quantities if q["name"] != "항력"), None)
    if not out.elements or limit is None or abs(out.elements[0]["delta_N"]) <= limit:
        return out
    if out.modified and not out.elements[0]["changed"]:
        top = out.elements[0]["element"]
        downstream = names.index(top) > min(names.index(n) for n in out.modified)
        out.warning = (f"수정하지 않은 {top}에서 힘이 가장 크게 변함: "
                       + ("하류 간섭 의심" if downstream else "뒤 요소가 앞 요소에 주는 간섭 의심"))
    l1, l0 = new["metrics"]["lines"], base["metrics"]["lines"]
    if len(l1) == len(m1) and len(l0) == len(m0):
        xs = np.concatenate([ln["x"] for ln in (*l1.values(), *l0.values())])
        grid = np.linspace(xs.min(), xs.max(), 41)
        d = (0.5 * r1.get("density", 1.225) * r1["velocity"] ** 2)
        step = np.diff(_cumulative(l1, d, bool(r1.get("downforce")), grid)
                       - _cumulative(l0, d, bool(r1.get("downforce")), grid))
        k = int(np.argmax(abs(step)))
        out.location = f"힘 차이가 가장 큰 구간: x = {grid[k]:.3f} ~ {grid[k + 1]:.3f} m ({step[k]:+.1f} N/m, 마지막 반복의 표면 압력 기준)"
    return out
