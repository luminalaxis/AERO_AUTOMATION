"""품질이 낮은 삼각형만 국소적으로 고친다 (경계층 사각형과 벽면 절점은 건드리지 않음).

gmsh 메쉬에는 경계층 바깥에 납작한 삼각형이 몇 개씩 남는다. 메쉬 전체를 다시 만들면 형상마다 경계층
두께가 달라져 비교가 흐려지므로, 그 삼각형 주변만 (1) 이웃 삼각형과 변 교환 (2) 절점 이동으로 고친다.
"""

from __future__ import annotations

import math

import numpy as np

_IDEAL = 0.75 * math.sqrt(3)  # 외접원 반지름 R인 정삼각형의 면적 / R²


def triangle_quality(a, b, c) -> float:
    """1 − 등체적 왜도 (반시계 방향 삼각형, 0~1). 뒤집힌 삼각형은 음수."""
    area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    product = math.dist(a, b) * math.dist(b, c) * math.dist(c, a)
    if area <= 0 or product <= 0:
        return -1.0
    return area / (_IDEAL * (product / (4 * area)) ** 2)


def repair_triangles(nodes: np.ndarray, cells: list[tuple], fixed: set[int], target: float = 0.3,
                     passes: int = 8) -> tuple[np.ndarray, list[tuple], int]:
    """품질이 target보다 낮은 삼각형을 고친다. fixed = 움직이면 안 되는 절점(경계). 반환: (절점, 셀, 고친 횟수)."""
    pts = [tuple(p) for p in nodes.tolist()]
    cells = [_ccw(pts, c) if len(c) == 3 else c for c in cells]
    around: dict[int, set[int]] = {}
    for i, c in enumerate(cells):
        for n in c:
            around.setdefault(n, set()).add(i)
    fixed = set(fixed) | {n for c in cells if len(c) == 4 for n in c}

    def quality(i: int) -> float:
        return triangle_quality(*(pts[n] for n in cells[i]))

    bad = {i for i, c in enumerate(cells) if len(c) == 3 and quality(i) < target}
    count = 0
    for _ in range(passes):
        changed: set[int] = set()
        for i in sorted(bad, key=quality):
            if quality(i) < target:
                changed |= _swap(pts, cells, around, i, quality) or _move(pts, cells, around, i, fixed, quality)
        if not changed:
            break
        count += 1
        bad = {i for i in bad | changed if quality(i) < target}
    return np.array(pts), cells, count


def _ccw(pts, c):
    (x0, y0), (x1, y1), (x2, y2) = (pts[n] for n in c)
    return c if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) > 0 else (c[0], c[2], c[1])


def _swap(pts, cells, around, i, quality) -> set[int]:
    """이웃 삼각형과 공유하는 변을 다른 대각선으로 바꾼다. 두 셀의 최소 품질이 오를 때만."""
    best = None
    for k in range(3):
        a, b, c = cells[i][k], cells[i][(k + 1) % 3], cells[i][(k + 2) % 3]
        for j in (around[a] & around[b]) - {i}:
            if len(cells[j]) != 3:
                continue
            d = next(n for n in cells[j] if n not in (a, b))
            new = min(triangle_quality(pts[c], pts[a], pts[d]), triangle_quality(pts[c], pts[d], pts[b]))
            if new > min(quality(i), quality(j)) + 1e-6 and (best is None or new > best[0]):
                best = (new, j, a, b, c, d)
    if best is None:
        return set()
    _, j, a, b, c, d = best
    cells[i], cells[j] = (c, a, d), (c, d, b)
    around[b].discard(i)
    around[a].discard(j)
    around[d].add(i)
    around[c].add(j)
    return {i, j}


def _move(pts, cells, around, i, fixed, quality) -> set[int]:
    """세 절점 중 움직일 수 있는 것을 하나씩 옮겨 주변 삼각형의 최소 품질을 올린다 (격자 탐색, 보폭 반감)."""
    changed: set[int] = set()
    for n in cells[i]:
        if n in fixed:
            continue
        ring = around[n]
        start = best = min(quality(k) for k in ring)
        step = 0.3 * max(math.dist(pts[n], pts[m]) for k in ring for m in cells[k] if m != n)
        for _ in range(12):
            origin = here = pts[n]
            for t in range(8):
                pts[n] = (origin[0] + step * math.cos(t * math.pi / 4), origin[1] + step * math.sin(t * math.pi / 4))
                q = min(quality(k) for k in ring)
                if q > best:
                    best, here = q, pts[n]
            pts[n] = here
            if here == origin:
                step /= 2
        if best > start + 1e-6:
            changed |= ring
    return changed
