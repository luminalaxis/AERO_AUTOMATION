"""케이스 매트릭스 생성 및 분류."""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from .config import ConfigError, ProjectConfig, safe_name
from .expr import evaluate
from .meshing import MeshJob, make_job, mesh_name


@dataclass
class Case:
    name: str
    group: str
    params: dict
    dir: Path
    mesh: MeshJob | None = None


def _coerce(value: str):
    value = value.strip()
    if value in ("True", "False"):
        return value == "True"
    if len(value) > 1 and value[0] == "0" and value.isdigit():
        return value  # "0012" 같은 NACA 코드는 문자열 그대로
    for conv in (int, float):
        try:
            return conv(value)
        except ValueError:
            pass
    return value


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise ConfigError(f"케이스 CSV를 찾을 수 없습니다: {path}")
    # utf-8-sig: 엑셀에서 저장한 CSV의 BOM 처리
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [
            {k.strip(): _coerce(v) for k, v in row.items() if k and v is not None and v.strip()}
            for row in csv.DictReader(f)
        ]
    return [r for r in rows if r]


def _sweep_rows(sweep: dict[str, list]) -> list[dict]:
    if not sweep:
        return [{}]
    keys = list(sweep)
    return [dict(zip(keys, combo)) for combo in itertools.product(*sweep.values())]


FREE_STREAM = ("none", "free")  # ground_clearance 값: 지면 없음 (리어윙, 자유류)
GAP_REFINE_FILE = "gap_refine.json"


def _label(key: str, value):
    """이름 패턴용 값: 좌표 파일 경로는 파일 이름만, 지면 없음은 free."""
    if key.endswith("_airfoil") and isinstance(value, str) and ("/" in value or "\\" in value or value.endswith(".dat")):
        return Path(value).stem
    if key == "ground_clearance" and value in (None, ""):
        return "free"
    return value


def _format(pattern: str, params: dict, what: str) -> str:
    try:
        return pattern.format(**{k: _label(k, v) for k, v in params.items()})
    except KeyError as exc:
        raise ConfigError(f"{what} 패턴 {pattern!r}에 없는 변수 {exc}가 쓰였습니다.") from exc


def _expand(cfg: ProjectConfig):
    """(params, 이름 패턴, 그룹 패턴) 생성.

    [[cases.set]]가 있으면 세트마다 (공통 [cases.sweep] × 세트 sweep)을 펼쳐 합친다.
    값 우선순위: [constants] < CSV 행 < 공통 sweep < 세트 constants < 세트 sweep.
    세트가 constants나 sweep으로 정한 변수는 공통 sweep에서 빼고 펼친다: 세트에 에어포일·지상고 목록을 주면
    그 세트는 그 값만 쓴다 (공통 값과 곱해지지 않음).
    세트 label은 케이스 변수 case_set 으로 쓸 수 있다.
    """
    base_rows = _read_csv(cfg.cases_csv) if cfg.cases_csv else [{}]
    sets = cfg.case_sets or [{}]
    for s in sets:
        extra = {"case_set": s["label"]} if "label" in s else {}
        own_keys = set(s.get("constants", {})) | set(s.get("sweep", {}))
        common_sweep = {k: v for k, v in cfg.sweep.items() if k not in own_keys}
        for row, common, own in itertools.product(base_rows, _sweep_rows(common_sweep),
                                                  _sweep_rows(s.get("sweep", {}))):
            params = {**cfg.constants, **row, **common, **s.get("constants", {}), **extra, **own}
            yield _free_stream(params), s.get("name", cfg.case_name), s.get("group", cfg.group)
    # refine-gap 과 optimize 의 지역 탐색이 추가한 케이스
    path = cfg.output_dir / GAP_REFINE_FILE
    if path.is_file():
        by_label = {s.get("label"): s for s in sets}
        for params in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            s = by_label.get(params.get("case_set"), sets[0])
            # 베이스 케이스는 저장된 이름 대신 패턴에서 다시 만든다 (이 PC의 --device에 맞는 파일을 쓰도록)
            own = {**cfg.constants, **s.get("constants", {})}
            free = "ground_clearance" in params and params["ground_clearance"] in (None, "")
            if base := (own.get("base_case_free") if free else None) or own.get("base_case"):
                params = {**params, "base_case": base}
            yield dict(params), s.get("name", cfg.case_name), s.get("group", cfg.group)


def _free_stream(params: dict) -> dict:
    """ground_clearance = "none" (리어윙): 지면 없이 자유류로 풀고, 베이스 케이스는 base_case_free 를 쓴다."""
    if str(params.get("ground_clearance", "")).lower() in FREE_STREAM:
        params["ground_clearance"] = ""
        if params.get("base_case_free"):
            params["base_case"] = params["base_case_free"]
    return params


def build_cases(cfg: ProjectConfig) -> list[Case]:
    """CSV 행 × 스윕 조합(케이스 세트별)으로 케이스 목록을 만든다."""
    cases: list[Case] = []
    seen: dict[str, int] = {}

    for idx, (params, name_pattern, group_pattern) in enumerate(_expand(cfg), start=1):
        for key, expression in cfg.derived.items():
            params[key] = evaluate(expression, params)

        if params.get("base_case"):  # 예: "base_3el_{turbulence_model}.cas.h5" → 난류 모델마다 다른 베이스 케이스
            params["base_case"] = _format(str(params["base_case"]), params, "base_case")
            if cfg.solver.device == "gpu":  # 3D 메쉬용 베이스 케이스는 2D용과 따로 둔다
                params["base_case"] = params["base_case"].removesuffix(".cas.h5") + "_3d.cas.h5"

        name = params.pop("name", None)
        if name is None:
            name = _format(name_pattern, params, "케이스 이름") if name_pattern else f"case_{idx:03d}"
        name = safe_name(str(name))
        group = safe_name(_format(group_pattern, params, "그룹")) if group_pattern else ""

        if name in seen:
            raise ConfigError(
                f"케이스 이름 {name!r}이 중복됩니다 ({seen[name]}번째, {idx}번째). "
                "[cases] name 패턴에 구분 변수를 추가하세요."
            )
        seen[name] = idx

        case_dir = cfg.output_dir / group / name if group else cfg.output_dir / name
        cases.append(Case(name=name, group=group, params=params, dir=case_dir))

    check_shared_base_cases(cases)
    _set_rotation(cases, cfg)
    _set_flow_angle(cases, cfg.results.x_param)
    if cfg.mesh is not None:
        _attach_meshes(cases, cfg)
    return cases


def check_shared_base_cases(cases: list[Case]) -> None:
    """난류 설정은 베이스 케이스에 들어 있으므로, 설정이 다른 케이스가 같은 파일을 쓰면 한쪽은 엉뚱한 모델로 풀린다."""
    first: dict[str, Case] = {}
    for c in cases:
        name = c.params.get("base_case")
        other = first.setdefault(str(name), c) if name else c
        for key in ("turbulence_model", "turbulence_intensity"):
            if other.params.get(key) != c.params.get(key):
                raise ConfigError(f"베이스 케이스 {name}을 같이 쓰는 케이스들의 {key}가 다릅니다 ({other.params.get(key)} / "
                                  f'{c.params.get(key)}). 파일 이름을 나누세요 (예: base_case = "base_{{{key}}}.cas.h5").')


def _set_rotation(cases: list[Case], cfg: ProjectConfig) -> None:
    """직사각형 영역([mesh] farfield_shape = "box")이면 받음각을 날개 회전으로 넣는다 (rotate_aoa = true).

    box는 위·아래 경계가 벽이라 수직 유속이 0이어야 한다. inlet 유입을 받음각만큼 기울이면 날개에 닿기 전에
    대부분 수평으로 펴져서(±20c 높이, 앞 20c 기준 지정 각도의 약 1/4만 남음) 실제 받음각이 훨씬 작아진다.
    그래서 지면 모드처럼 유동은 수평으로 두고 날개를 돌린다. 케이스 변수 rotate_aoa를 직접 주면 그 값을 쓴다
    (원형 영역에서 켜거나, box에서 끄기).
    """
    if cfg.mesh is None:
        return
    for c in cases:
        p = c.params
        if "rotate_aoa" in p or "main_airfoil" not in p or p.get("ground_clearance") not in (None, ""):
            continue
        if p.get("farfield_shape", cfg.mesh.get("farfield_shape", "circle")) == "box" \
                and isinstance(p.get("aoa"), (int, float)):
            p["rotate_aoa"] = True


def _set_flow_angle(cases: list[Case], x_param: str) -> None:
    """Fluent 유입 각도 flow_angle [deg]. 다운포스(뒤집힌) 날개는 양의 받음각이 다운포스를
    키우는 방향이 되도록 flow_angle = -aoa 로 둔다. 저널은 ${flow_angle}을 쓴다.
    지면이 있거나 날개를 회전하는 방식(rotate_aoa)이면 받음각은 형상 회전으로 반영하고 유동은 수평이므로
    flow_angle = 0."""
    for c in cases:
        a = c.params.get(x_param)
        if isinstance(a, (int, float)) and "flow_angle" not in c.params:
            if c.params.get("ground_clearance") not in (None, "") or c.params.get("rotate_aoa"):
                c.params["flow_angle"] = 0.0
            else:
                c.params["flow_angle"] = -a if c.params.get("downforce") else a


def _attach_meshes(cases: list[Case], cfg: ProjectConfig) -> None:
    """형상이 같은 케이스는 메쉬 하나를 공유한다.

    케이스 변수 reynolds가 형상 안에서 다르면(예: 속도 스윕) 가장 큰 값으로 첫 셀 높이를 잡아
    모든 조건에서 y+ 가 목표 이하가 되게 한다.
    """
    meshes_dir = cfg.output_dir / "_meshes"
    max_re: dict[str, float] = {}
    for c in cases:
        if "reynolds" in c.params and "main_airfoil" in c.params:
            key = mesh_name(c.params)
            max_re[key] = max(max_re.get(key, 0.0), float(c.params["reynolds"]))
    first: dict[str, Case] = {}
    for c in cases:
        params = c.params
        if "reynolds" in params and "main_airfoil" in params:
            key = mesh_name(params)
            params = {**params, "reynolds": max_re[key]}
        c.mesh = make_job(params, cfg.mesh, meshes_dir)
        # 이름이 같은 메쉬는 한 번만 만들어 공유하므로, 이름이 같은데 형상이나 메쉬 설정이 다르면
        # 엉뚱한 메쉬로 계산된다 (예: 케이스 변수로 surface_cells 등을 바꾸면서 mesh_level을 안 준 경우)
        other = first.setdefault(c.mesh.name, c)
        if other is not c and (other.mesh.settings != c.mesh.settings
                               or other.mesh.geometry_params != c.mesh.geometry_params):
            raise ConfigError(
                f"메쉬 이름 {c.mesh.name}이 같은데 형상이나 메쉬 설정이 다른 케이스가 있습니다 "
                f"({other.name}, {c.name}). 케이스마다 [mesh] 항목(refine, surface_cells 등)을 바꾸려면 "
                "케이스 변수 mesh_level로 메쉬를 구분하세요.")


def filter_cases(cases: list[Case], patterns: list[str] | None) -> list[Case]:
    """--only 옵션: 케이스/그룹 이름에 대한 와일드카드 필터."""
    if not patterns:
        return cases
    from fnmatch import fnmatch

    return [
        c for c in cases
        if any(fnmatch(c.name, p) or fnmatch(c.group, p) for p in patterns)
    ]


def partition_cases(cases: list[Case], part: str | None) -> list[Case]:
    """--part K/N 옵션: 형상(메쉬, 없으면 그룹) 단위로 N등분해 K번째 몫만 남긴다.

    같은 형상의 받음각·Re 케이스는 같은 몫에 들어가서 메쉬를 한 사람만 만든다.
    형상 이름 순서대로 번갈아 배정하므로 팀원별 케이스 수가 거의 같다.
    """
    if not part:
        return cases
    try:
        k, n = (int(v) for v in part.split("/"))
    except ValueError:
        raise ConfigError(f"--part 형식은 K/N 입니다 (예: 1/4): {part!r}") from None
    if not 1 <= k <= n:
        raise ConfigError(f"--part K/N 에서 K는 1~N 이어야 합니다: {part!r}")

    def unit(c: Case) -> str:
        if c.mesh is None:
            return c.group or c.name
        if c.params.get("rotate_aoa") and c.params.get("ground_clearance") in (None, ""):
            # 받음각마다 메쉬가 따로여도 같은 형상의 받음각 스윕은 한 사람에게
            return mesh_name({k: v for k, v in c.params.items() if k != "aoa"})
        return c.mesh.name

    units = sorted({unit(c) for c in cases})
    mine = {u for i, u in enumerate(units) if i % n == k - 1}
    return [c for c in cases if unit(c) in mine]
