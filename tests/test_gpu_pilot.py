"""tools/gpu_pilot.py: 2D 메쉬를 한 셀 두께 3D로 밀어내기."""

import gzip
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from aero_automation.fluent_msh import Boundary, write_msh

spec = importlib.util.spec_from_file_location("gpu_pilot", Path(__file__).parents[1] / "tools" / "gpu_pilot.py")
gpu_pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_pilot)


def read_3d(path):
    nodes, faces, names, types = [], [], {}, []
    lines = gzip.open(path, "rt").read().splitlines()
    i = 0
    while i < len(lines):
        head = lines[i]
        if head.endswith(")("):
            args = head[head.index("(", 1) + 1:-2].split()
            i += 1
            while lines[i] != "))":
                v = lines[i].split()
                if head.startswith("(10"):
                    nodes.append([float(x) for x in v])
                elif head.startswith("(12"):
                    types += [int(x) for x in v]
                else:
                    v = [int(x, 16) for x in v]
                    if args[4] == "0":
                        assert v[0] == len(v) - 3
                        v = v[1:]
                    faces.append((int(args[0], 16), v[:-2], v[-2], v[-1]))
                i += 1
        elif head.startswith("(45"):
            zid, _, name = head[5:].split(")")[0].split()
            names[int(zid)] = name
        i += 1
    return np.array(nodes), faces, names, types


@pytest.mark.parametrize("copies", [1, 3])
def test_extruded_cells_are_closed_with_area_times_thickness(tmp_path, copies):
    # 사각형(2x1) 하나와 오른쪽 삼각형(면적 0.5)
    nodes = np.array([[0, 0], [2, 0], [2, 1], [0, 1], [3, 0]])
    src = tmp_path / "mesh.msh"
    write_msh(src, nodes, [(0, 1, 2, 3), (1, 4, 2)],
              [Boundary("main", "wall", [(0, 1), (1, 4)]), Boundary("inlet", "velocity-inlet", [(3, 0)]),
               Boundary("outlet", "pressure-outlet", [(4, 2), (2, 3)])])
    out = tmp_path / "mesh3d.msh.gz"
    info = gpu_pilot.extrude(src, out, thickness=0.1, copies=copies)
    pts, faces, names, types = read_3d(out)
    assert info["cells"] == 2 * copies and len(pts) == 10 * copies
    assert types == [4, 6] * copies  # 육면체, 쐐기
    volume, closed = defaultdict(float), defaultdict(lambda: np.zeros(3))
    for _, face, c0, c1 in faces:  # Fluent 3D 규칙: 면 법선(오른손)은 c0 안쪽 → 발산 정리로 부피
        p = pts[np.array(face) - 1]
        area = sum(np.cross(p[k] - p[0], p[k + 1] - p[0]) / 2 for k in range(1, len(p) - 1))
        for cell, sign in ((c0, -1), (c1, 1)):
            if cell:
                volume[cell] += sign * area @ p.mean(0) / 3
                closed[cell] += sign * area
    assert [volume[c] for c in sorted(volume)] == pytest.approx([0.2, 0.05] * copies)
    assert all(np.allclose(v, 0) for v in closed.values())
    count = defaultdict(int)
    for zone, *_ in faces:
        count[names[zone]] += 1
    assert count == {"interior-fluid": copies, "main": 2 * copies, "inlet": copies, "outlet": 2 * copies,
                     "side-a": 2 * copies, "side-b": 2 * copies}


def test_script_stops_before_solving_when_mesh_check_fails():
    settings = gpu_pilot.base_settings(["main", "inlet", "outlet"], {"velocity": 20, "chord": 0.3, "turbulence_model": "kw-sst"})
    script = gpu_pilot.pilot_script(settings, "../mesh_x1.msh.gz")
    compile(script, "run.py", "exec")
    assert "yplus" not in script  # GPU 솔버에 없는 필드
    assert script.index("mesh.check()") < script.index("Mesh check failed") < script.index("hybrid_initialize")
