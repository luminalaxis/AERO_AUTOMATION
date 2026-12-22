"""2D 메쉬를 한 셀 두께 3D로 밀어내기 (Fluent GPU 솔버는 3D만 지원). 양 옆면은 symmetry."""

from __future__ import annotations

import gzip
import os
import threading
from pathlib import Path

from .fluent_msh import BC_TYPES, read_msh

MESH_3D = "mesh3d.msh.gz"
THICKNESS = 1.0  # [m]. 1이면 힘과 기준 면적이 2D(단위 폭)와 같아 저널과 후처리를 그대로 쓴다
_WEDGE, _HEX = 6, 4


def extrude(src: Path, dst: Path, thickness: float = THICKNESS, copies: int = 1) -> dict:
    """write_msh가 쓴 2D 메쉬를 z로 한 셀 밀어내 dst(.msh.gz)에 쓴다. Fluent 3D 규칙대로 면 법선(오른손)은 c0 안쪽을 향한다."""
    mesh = read_msh(src)
    xy, faces = mesh["nodes"], mesh["faces"]
    n, n_cells = len(xy), max(max(f[2], f[3]) for f in faces)
    follow: list[dict[int, int]] = [{} for _ in range(n_cells + 1)]  # 셀마다 반시계 방향 변 a → b
    for a, b, c0, c1, _ in faces:
        follow[c0][a] = b
        if c1:
            follow[c1][b] = a
    loops = []
    for nxt in follow[1:]:
        loop = [next(iter(nxt))]
        while nxt[loop[-1]] != loop[0]:
            loop.append(nxt[loop[-1]])
        loops.append(loop)

    zones = [(zid, *mesh["names"][zid], [faces[i] for i in idx]) for zid, idx in mesh["zones"].items()]
    side_a = max(mesh["names"]) + 1
    total = len(faces) + 2 * n_cells
    with gzip.open(dst, "wt", encoding="ascii", newline="\n", compresslevel=4) as f:
        def section(lines):
            f.write("\n".join(lines) + "\n))\n")

        f.write('(0 "AERO_AUTOMATION extruded 2D mesh")\n(2 3)\n'
                f"(10 (0 1 {2 * n * copies:x} 0 3))\n(12 (0 1 {n_cells * copies:x} 0))\n(13 (0 1 {total * copies:x} 0))\n")
        f.write(f"(10 (1 1 {2 * n * copies:x} 1 3)(\n")
        section(f"{x:.12e} {y:.12e} {(2 * k + top) * thickness:.12e}"
                for k in range(copies) for top in (0, 1) for x, y in xy)
        f.write(f"(12 (2 1 {n_cells * copies:x} 1 0)(\n")
        section(str(_WEDGE if len(loop) == 3 else _HEX) for _ in range(copies) for loop in loops)
        first = 1

        def face_zone(zid, bc, kind, count, lines):
            nonlocal first
            f.write(f"(13 ({zid:x} {first:x} {first + count - 1:x} {BC_TYPES[bc]:x} {kind})(\n")
            section(lines)
            first += count

        for zid, bc, _, zone in zones:
            face_zone(zid, bc, 4, len(zone) * copies,
                      (f"{b + s:x} {a + s:x} {a + s + n:x} {b + s + n:x} {c0 + c:x} {c1 + c if c1 else 0:x}"
                       for k in range(copies) for s, c in [(2 * n * k, n_cells * k)] for a, b, c0, c1, _ in zone))
        for zid, top in ((side_a, 0), (side_a + 1, 1)):
            face_zone(zid, "symmetry", 0, n_cells * copies,
                      (f"{len(loop):x} " + " ".join(f"{v + (2 * k + top) * n:x}" for v in (loop[::-1] if top else loop))
                       + f" {i + n_cells * k:x} 0"
                       for k in range(copies) for i, loop in enumerate(loops, start=1)))
        f.write("(45 (2 fluid fluid)())\n")
        f.writelines(f"(45 ({zid} {bc} {name})())\n" for zid, bc, name, _ in zones)
        f.write(f"(45 ({side_a} symmetry side-a)())\n(45 ({side_a + 1} symmetry side-b)())\n")
    return {"cells": n_cells * copies, "zones": [name for _, _, name, _ in zones]}


def ensure_extruded(mesh_file: Path) -> Path:
    """mesh.msh 옆에 3D 메쉬를 만든다 (있고 더 새것이면 그대로). 동시에 만들어도 깨진 파일이 보이지 않게 바꿔 끼운다."""
    dst = mesh_file.with_name(MESH_3D)
    if not dst.is_file() or dst.stat().st_mtime < mesh_file.stat().st_mtime:
        tmp = dst.with_name(f"{os.getpid()}_{threading.get_ident()}_{MESH_3D}")
        extrude(mesh_file, tmp)
        os.replace(tmp, dst)
    return dst
