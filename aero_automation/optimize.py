"""처음부터 끝까지 도는 형상 최적화 (aero-auto optimize).

screen → base-case → check → 1단계 → narrow-aoa → run → 지역 탐색([refine]) → 검증([verify])

- 지역 탐색: 조건(split_by)마다 1위 형상에서 연속 변수를 하나씩 ±간격으로 바꿔 풀고, 좋아진 방향을 모두 합친 형상도 푼다
  (플랩1 갭과 플랩2 갭처럼 서로 얽힌 변수용). 좋아지지 않으면 간격을 반으로 줄이고, 최소 간격에서도 그대로면 끝낸다.
- 검증: 상위 형상을 다른 난류 모델·속도·지상고에서 다시 푼다. 날개는 받음각까지 고정해 달기 때문에 (형상, 받음각) 하나를
  모든 조건에서 비교한다. 별도 프로젝트 verify.toml + runs/verify/ 라서 status, report 등을 -c verify.toml 로 쓸 수 있다.
- 진행 상황은 runs/optimize.json 에 남아, 중단돼도 같은 명령으로 이어서 실행한다.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .cases import GAP_REFINE_FILE, Case, build_cases
from .config import ConfigError, ProjectConfig, load_config
from .results import _write_csv, case_score, collect, summarize_case
from .runner import log, read_status, run_all
from .screening import load_selection, prefilter, screen
from .staging import _add_to_selection, narrow_aoa, remember_per, stage1_cases

STATE_FILE = "optimize.json"
VERIFY_CONFIG = "verify.toml"
VERIFY_DIR = "verify"
OPTIMUM_FILE = "optimum.csv"


@dataclass
class RefineConfig:
    rounds: int = 6          # 지역 탐색 최대 횟수
    aoa_span: int = 1        # 최적 받음각 양옆으로 풀 칸 수
    steps: dict = field(default_factory=dict)   # 변수 = [첫 간격, 최소 간격]
    bounds: dict = field(default_factory=dict)  # 변수 = [최소, 최대]


@dataclass
class VerifyConfig:
    top: int = 3             # 검증할 형상 수
    aoa_span: int = 1
    sweep: dict = field(default_factory=dict)   # 난류 모델, 속도, 지상고 등 (모든 조합)


def _settings(cls, data: dict | None, name: str):
    data = data or {}
    if unknown := set(data) - {f.name for f in fields(cls)}:
        raise ConfigError(f"[{name}]에 알 수 없는 항목: {', '.join(sorted(unknown))}")
    return cls(**data)


def _skip(cfg: ProjectConfig) -> set[str]:
    """형상을 정하지 않는 변수: 받음각, 조건, 다른 변수에서 계산되는 값."""
    return set(cfg.derived) | {"flow_angle", "rotate_aoa", "base_case", cfg.results.x_param, *cfg.results.split_by}


def _pairs(cfg: ProjectConfig, name: str, table: dict) -> None:
    for key, value in table.items():
        if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value)):
            raise ConfigError(f"[refine.{name}] {key}는 숫자 두 개의 목록이어야 합니다: {value!r}")


def check_refine(cfg: ProjectConfig, cases: list[Case]) -> RefineConfig:
    """며칠 돌린 뒤에야 드러날 설정 오류를 시작 전에 잡는다."""
    rc = _settings(RefineConfig, cfg.refine, "refine")
    _pairs(cfg, "steps", rc.steps)
    _pairs(cfg, "bounds", rc.bounds)
    if rc.rounds < 0 or rc.aoa_span < 1:
        raise ConfigError("[refine] rounds는 0 이상, aoa_span은 1 이상이어야 합니다.")
    for key, (first, last) in rc.steps.items():
        if not 0 < last <= first:
            raise ConfigError(f"[refine.steps] {key} = [첫 간격, 최소 간격]은 0 < 최소 <= 첫 간격이어야 합니다.")
        if key in _skip(cfg):
            raise ConfigError(f"[refine.steps] {key}는 계산되는 값이거나 조건이라 탐색할 수 없습니다.")
        if not any(isinstance(c.params.get(key), (int, float)) for c in cases):
            raise ConfigError(f"[refine.steps] {key}: 이 변수를 숫자로 쓰는 케이스가 없습니다.")
    if missing := set(rc.bounds) - set(rc.steps):
        raise ConfigError(f"[refine.bounds]에만 있는 변수: {', '.join(sorted(missing))}")
    for s in cfg.case_sets or [{}]:
        pattern = s.get("name", cfg.case_name)
        known = {**cfg.constants, **cfg.sweep, **s.get("constants", {}), **s.get("sweep", {})}
        if lost := [k for k in rc.steps if k in known and "{" + k not in pattern]:
            raise ConfigError(f"케이스 이름 패턴에 탐색 변수가 없어 이름이 겹칩니다: {', '.join(lost)} (패턴 {pattern!r})")
    return rc


# ---------------------------------------------------------------- 결과 읽기

@dataclass
class Shape:
    params: dict          # 형상 변수 (조건, 받음각 제외)
    condition: tuple      # split_by 값
    scores: dict          # 받음각 → 점수 (제한을 넘거나 실패한 받음각은 None)

    @property
    def score(self) -> float:
        return max((v for v in self.scores.values() if v is not None), default=float("-inf"))

    @property
    def aoa(self) -> float:
        return max((a for a, v in self.scores.items() if v is not None), key=self.scores.get)


def _signature(params: dict) -> str:
    return repr(sorted((k, float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                       for k, v in params.items()))


def _shapes(cfg: ProjectConfig, cases: list[Case]) -> dict[tuple, dict[str, Shape]]:
    """시도한(끝났거나 실패한) 케이스를 조건 → 형상으로 묶는다."""
    skip, x = _skip(cfg), cfg.results.x_param
    out: dict[tuple, dict[str, Shape]] = {}
    for c in cases:
        state = read_status(c).get("state")
        if state not in ("done", "failed"):
            continue
        cond = tuple(c.params.get(k) for k in cfg.results.split_by)
        params = {k: v for k, v in c.params.items() if k not in skip}
        shape = out.setdefault(cond, {}).setdefault(_signature(params), Shape(params, cond, {}))
        shape.scores[float(c.params[x])] = case_score(cfg, summarize_case(cfg, c)) if state == "done" else None
    return out


def _aoa_grid(cfg: ProjectConfig, cases: list[Case]) -> list[float]:
    return sorted({float(c.params[cfg.results.x_param]) for c in cases})


def _window(grid: list[float], aoa: float, span: int) -> list[float]:
    i = grid.index(aoa)
    return grid[max(0, i - span):i + span + 1]


def _number(v: float):
    v = round(float(v), 6)
    return int(v) if v.is_integer() else v


# ---------------------------------------------------------------- 케이스 추가

def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _add_cases(cfg: ProjectConfig, new: list[dict]) -> list[Case]:
    """새 형상 변수 목록을 케이스로 추가한다. 만들 수 없는 형상과 제외 규칙에 걸리는 것은 뺀다."""
    if not new:
        return []
    path = cfg.output_dir / GAP_REFINE_FILE
    saved = json.loads(path.read_text(encoding="utf-8"))["cases"] if path.is_file() else []

    def store(rows: list[dict]) -> None:
        if rows:
            _write_json(path, {"cases": rows})
        else:
            path.unlink(missing_ok=True)

    store(saved + new)
    try:
        added = build_cases(cfg)[-len(new):]  # 추가 케이스는 항상 목록 끝에 온다
        _, bad = prefilter(cfg, added)
    except BaseException:
        store(saved)
        raise
    store(saved + [p for p, c in zip(new, added) if c.name not in bad])
    added = [c for c in added if c.name not in bad]
    if added:
        _add_to_selection(cfg, [])
    return added


def _solve(cfg: ProjectConfig, cases: list[Case], jobs: int | None, what: str) -> None:
    todo = [c for c in cases if read_status(c).get("state") != "done"]
    log(f"\n== {what}: 케이스 {len(cases)}개 (끝남 {len(cases) - len(todo)}개, 실행 {len(todo)}개)")
    if not todo:
        return
    run_all(cfg, todo, max_parallel=jobs)
    failed = [c for c in todo if read_status(c).get("state") != "done"]
    if len(failed) == len(todo):
        message = read_status(failed[0]).get("message", "")
        raise ConfigError(f"{what}: 실행한 케이스 {len(todo)}개가 모두 실패했습니다. 라이선스와 {failed[0].dir}를 확인하세요. "
                          f"(첫 오류: {message})")
    if failed:
        log(f"[경고] {what}: 실패한 케이스 {len(failed)}개는 빼고 계속합니다 (예: {failed[0].name}).")


# ---------------------------------------------------------------- 지역 탐색

def _move(cfg: ProjectConfig, rc: RefineConfig, center: Shape, changes: dict) -> dict | None:
    params = dict(center.params)
    for key, delta in changes.items():
        value = _number(params[key] + delta)
        lo, hi = rc.bounds.get(key, (float("-inf"), float("inf")))
        if not lo <= value <= hi or (key.endswith(("_chord", "_gap")) and value <= 0):
            return None
        params[key] = value
    return params


def _case_rows(cfg: ProjectConfig, params: dict, cond: tuple, aoas: list[float], tried: dict[str, Shape]) -> list[dict]:
    known = tried.get(_signature(params))
    return [{**params, **dict(zip(cfg.results.split_by, cond)), cfg.results.x_param: _number(a)}
            for a in aoas if known is None or a not in known.scores]


def local_search(cfg: ProjectConfig, rc: RefineConfig, state: dict, save, jobs: int | None) -> None:
    if not rc.steps or not rc.rounds:
        return
    _solve_pending(cfg, jobs)
    grid = _aoa_grid(cfg, build_cases(cfg))
    for cond in _shapes(cfg, build_cases(cfg)):
        label = ", ".join(f"{k}={v}" for k, v in zip(cfg.results.split_by, cond)) or "전체"
        st = state.setdefault("local", {}).setdefault(label, {
            "round": 0, "steps": {k: v[0] for k, v in rc.steps.items()}, "converged": False, "history": []})

        def tried() -> dict[str, Shape]:
            return _shapes(cfg, build_cases(cfg)).get(cond, {})

        def solve(moves: list[dict], aoa: float, what: str) -> None:
            shapes = tried()
            rows = [r for p in moves for r in _case_rows(cfg, p, cond, _window(grid, aoa, rc.aoa_span), shapes)]
            added = _add_cases(cfg, rows)
            if added:
                _solve(cfg, added, jobs, f"지역 탐색 [{label}] {st['round'] + 1}회차 {what}")

        while not st["converged"] and st["round"] < rc.rounds:
            center = max(tried().values(), key=lambda s: s.score)
            if center.score == float("-inf"):
                log(f"[경고] [{label}] 제한 조건을 만족하는 결과가 없어 지역 탐색을 건너뜁니다.")
                break
            solve([center.params], center.aoa, "받음각 확인")
            center = tried()[_signature(center.params)]
            moves = {}
            for key, step in st["steps"].items():
                if isinstance(center.params.get(key), (int, float)):
                    for sign in (1, -1):
                        if (p := _move(cfg, rc, center, {key: sign * step})) is not None:
                            moves[key, sign] = p
            solve(list(moves.values()), center.aoa, "변수별 ±간격")
            shapes = tried()
            better = {}  # 변수마다 좋아진 방향
            for (key, sign), p in moves.items():
                s = shapes.get(_signature(p))
                if s and s.score > max(center.score, better.get(key, (0, center.score))[1]):
                    better[key] = (sign * st["steps"][key], s.score)
            if len(better) > 1:
                p = _move(cfg, rc, center, {k: d for k, (d, _) in better.items()})
                solve([p] if p else [], center.aoa, "좋아진 방향 합치기")
            best = max(tried().values(), key=lambda s: s.score)
            if best.score <= center.score:
                if all(st["steps"][k] <= rc.steps[k][1] for k in st["steps"]):
                    st["converged"] = True
                st["steps"] = {k: max(v / 2, rc.steps[k][1]) for k, v in st["steps"].items()}
            st["round"] += 1
            st["history"].append({"round": st["round"], "score": best.score, "aoa": best.aoa,
                                  **{k: best.params.get(k) for k in rc.steps}})
            log(f"지역 탐색 [{label}] {st['round']}회차: {cfg.results.objective} {center.score:.5g} → {best.score:.5g}"
                + ("  (수렴)" if st["converged"] else ""))
            save()
        if not st["converged"]:
            log(f"[참고] [{label}] 최소 간격까지 수렴하지 않았습니다. [refine] rounds를 늘리고 다시 실행하면 이어서 탐색합니다.")


def _selected(cfg: ProjectConfig, cases: list[Case]) -> list[Case]:
    selection = load_selection(cfg)
    return [c for c in cases if c.name not in selection["pruned"]] if selection else cases


def _solve_pending(cfg: ProjectConfig, jobs: int | None) -> None:
    """지역 탐색 도중 중단됐으면 추가만 하고 못 푼 케이스부터 끝낸다."""
    pending = [c for c in _selected(cfg, build_cases(cfg)) if read_status(c).get("state") not in ("done", "failed")]
    if pending:
        _solve(cfg, pending, jobs, "중단된 케이스")


# ---------------------------------------------------------------- 검증

def top_shapes(cfg: ProjectConfig, top: int) -> list[dict]:
    """조건마다 좋은 순서로 번갈아 뽑은 서로 다른 형상. [{params, condition, aoa}]"""
    ranked = [sorted((s for s in shapes.values() if s.score > float("-inf")), key=lambda s: -s.score)
              for shapes in _shapes(cfg, build_cases(cfg)).values()]
    out, seen = [], set()
    for level in itertools.zip_longest(*ranked):
        for s in level:
            if s is not None and _signature(s.params) not in seen and len(out) < top:
                seen.add(_signature(s.params))
                out.append({"params": s.params, "condition": dict(zip(cfg.results.split_by, s.condition)), "aoa": s.aoa})
    return out


def write_verify_project(cfg: ProjectConfig, vc: VerifyConfig, shapes: list[dict]) -> Path:
    """상위 형상 × 받음각 × [verify.sweep] 조합을 푸는 프로젝트 파일(verify.toml)을 만든다."""
    from .gui import dump_toml

    grid, x = _aoa_grid(cfg, build_cases(cfg)), cfg.results.x_param
    sets = {s.get("label"): s for s in cfg.case_sets}
    rows = []
    for i, shape in enumerate(shapes, start=1):
        own = sets.get(shape["params"].get("case_set"), {}).get("constants", {})
        for combo in itertools.product(*vc.sweep.values()):
            params = {**shape["params"], **shape["condition"], **dict(zip(vc.sweep, combo))}
            if params.get("ground_clearance") in (None, "") and "ground_clearance" in params:
                params["ground_clearance"] = "none"
            for key in ("base_case", "base_case_free"):
                if value := own.get(key, cfg.constants.get(key)):
                    params[key] = value
            for a in _window(grid, shape["aoa"], vc.aoa_span):
                # 이름은 짧게: 케이스 폴더와 파일 이름에 두 번 들어가 Windows 경로 한도(260자)에 걸리기 쉽다
                name = "_".join([f"s{i}", f"a{_number(a)}", *map(str, combo)])
                rows.append({"name": name, "shape": i, **params, x: _number(a)})
    out = cfg.output_dir / VERIFY_DIR
    _write_csv(out / "cases.csv", rows)

    def relative(path: Path) -> str:
        return path.relative_to(cfg.root).as_posix() if path.is_relative_to(cfg.root) else path.as_posix()

    with cfg.path.open("rb") as f:
        data = tomllib.load(f)
    data["project"]["output_dir"] = relative(out)
    data["cases"] = {"csv": relative(out / "cases.csv"), "group": "shape{shape}"}
    data["results"] = {**data.get("results", {}), "split_by": list(vc.sweep)}
    for key in ("screening", "refine", "verify"):
        data.pop(key, None)
    path = cfg.root / VERIFY_CONFIG
    path.write_text("# aero-auto optimize가 만든 검증용 프로젝트 (다시 실행하면 덮어씀)\n" + dump_toml(data), encoding="utf-8")
    return path


def robust_ranking(cfg: ProjectConfig, vc: VerifyConfig, cases: list[Case]) -> list[dict]:
    """(형상, 받음각)마다 모든 조건의 평균 상대 점수 (조건별 1위 = 1).

    한 조건이라도 실패했거나 제한을 넘으면 eligible = False로 뒤에 둔다. 난류 모델은 섞지 않고 모델마다 점수를 내며,
    순위는 천이를 푸는 transition-sst(없으면 목록의 마지막 모델)로 정한다.
    """
    x = cfg.results.x_param
    models = vc.sweep.get("turbulence_model") or [None]
    cond_keys = [k for k in vc.sweep if k != "turbulence_model"]
    scores: dict = {}
    for c in cases:
        p = c.params
        cond = tuple(p.get(k) for k in cond_keys)
        model = p.get("turbulence_model") if models != [None] else None
        value = case_score(cfg, summarize_case(cfg, c)) if read_status(c).get("state") == "done" else None
        scores.setdefault((model, cond), {})[p["shape"], p[x]] = value
    by_key = {(c.params["shape"], c.params[x]): c.params for c in cases}
    rows = []
    for (shape, aoa), params in by_key.items():
        row = {"shape": shape, x: aoa}
        for model in models:
            relative = []
            for (m, _), values in scores.items():
                if m == model:
                    best = max((v for v in values.values() if v is not None), default=0.0)
                    v = values.get((shape, aoa))
                    relative.append(v / best if v is not None and best > 0 else None)
            row[f"score_{model or 'all'}"] = None if None in relative else sum(relative) / len(relative)
        rows.append(row | {k: v for k, v in params.items() if k not in _skip(cfg) | set(vc.sweep) | {"shape"}})
    for model in models:
        key = f"score_{model or 'all'}"
        for rank, row in enumerate(sorted((r for r in rows if r[key] is not None), key=lambda r: -r[key]), start=1):
            row[f"rank_{model or 'all'}"] = rank
    final = "transition-sst" if "transition-sst" in models else models[-1]
    key = f"score_{final or 'all'}"
    for row in rows:
        row["eligible"] = row[key] is not None
    rows.sort(key=lambda r: (not r["eligible"], -(r[key] or 0.0)))
    first = ["shape", x, "eligible", *(k for m in models for k in (f"score_{m or 'all'}", f"rank_{m or 'all'}"))]
    return [{k: r.get(k) for k in first} | r for r in rows]


def verify(cfg: ProjectConfig, vc: VerifyConfig, state: dict, save, jobs: int | None) -> list[dict]:
    from .base_case import base_targets, create_base_case
    from .report import create_report
    from .rules import load_rules

    if not vc.sweep or vc.top < 1:
        return []
    if "verify_shapes" not in state:  # 중단 뒤에도 형상 번호가 바뀌지 않게 한 번만 고른다
        state["verify_shapes"] = top_shapes(cfg, vc.top)
        save()
    if not state["verify_shapes"]:
        raise ConfigError("제한 조건을 만족하는 형상이 없어 검증할 수 없습니다. [results] max_cda_per_m, min_ld를 확인하세요.")
    vcfg = load_config(write_verify_project(cfg, vc, state["verify_shapes"]))
    vcfg.solver.device = cfg.solver.device
    if vcfg.solver.device == "gpu" and "transition-sst" in vc.sweep.get("turbulence_model", []):
        log("[참고] GPU 솔버는 transition-sst를 지원하지 않아 검증은 CPU로 풉니다.")
        vcfg.solver.device = "cpu"
    cases = build_cases(vcfg)
    if vcfg.solver.kind == "fluent":
        for target, case in base_targets(vcfg, cases).items():
            create_base_case(vcfg, case, target)
    _solve(vcfg, cases, jobs, f"검증 (상위 {len(state['verify_shapes'])}개 형상)")
    collect(vcfg, cases, plots=False)
    ranking = robust_ranking(vcfg, vc, cases)
    _write_csv(cfg.output_dir / OPTIMUM_FILE, ranking)
    if ranking and ranking[0]["eligible"] and vcfg.mesh is not None and vcfg.solver.kind == "fluent":
        best = ranking[0]
        for c in cases:
            if (c.params["shape"], c.params[cfg.results.x_param]) == (best["shape"], best[cfg.results.x_param]) \
                    and read_status(c).get("state") == "done":
                try:
                    create_report(vcfg, c, load_rules(None), None, False)
                except (ConfigError, OSError) as exc:
                    log(f"[경고] {c.name}: 보고서 실패 - {exc}")
    return ranking


# ---------------------------------------------------------------- 전체 순서

def _config_hash(cfg: ProjectConfig) -> str:
    """결과의 뜻을 바꾸는 설정만. 동시 실행 수, 지역 탐색 횟수, 검증 조건은 도중에 바꿔도 된다."""
    parts = [cfg.sweep, cfg.case_sets, cfg.constants, cfg.derived, cfg.mesh, cfg.screening,
             vars(cfg.results), cfg.convergence, cfg.cases_csv.read_text(encoding="utf-8-sig") if cfg.cases_csv else ""]
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def optimize(cfg: ProjectConfig, jobs: int | None = None, restart: bool = False) -> dict:
    from .base_case import base_targets, create_base_case
    from .preflight import ERROR, format_items, run_checks

    path = cfg.output_dir / STATE_FILE
    if restart:
        extra = cfg.output_dir / GAP_REFINE_FILE
        if extra.is_file():
            os.replace(extra, extra.with_suffix(".bak.json"))
        path.unlink(missing_ok=True)
    state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"config": _config_hash(cfg), "done": []}
    if state["config"] != _config_hash(cfg):
        raise ConfigError("최적화를 시작한 뒤 project.toml의 케이스·메쉬·순위 설정이 바뀌었습니다. 되돌리거나 "
                          "optimize --restart 로 처음부터 다시 고르세요 (이름이 같은 끝난 케이스 결과는 다시 씁니다).")

    def save() -> None:
        _write_json(path, state)

    def stage(name: str, func) -> None:
        if name not in state["done"]:
            func()
            state["done"].append(name)
            save()

    cases = build_cases(cfg)
    if any(not isinstance(c.params.get(cfg.results.x_param), (int, float)) for c in cases):
        raise ConfigError(f"optimize에는 모든 케이스에 숫자 받음각 변수 '{cfg.results.x_param}'가 필요합니다.")
    rc = check_refine(cfg, cases)
    vc = _settings(VerifyConfig, cfg.verify, "verify")
    if any(not isinstance(v, list) or not v for v in vc.sweep.values()) or vc.aoa_span < 0:
        raise ConfigError("[verify.sweep]의 값은 비어 있지 않은 목록, aoa_span은 0 이상이어야 합니다.")
    save()

    def do_screen() -> None:
        selection = load_selection(cfg)
        if not restart and selection and {c.name for c in cases} <= set(selection["all_cases"]):
            log("== 스크리닝: 있는 결과를 씁니다")
            return
        log(f"== 스크리닝: 케이스 {len(cases)}개")
        r = screen(cfg, cases, log=log)
        log(f"스크리닝: {len(cases)}개 → {len(r['kept'])}개")

    def do_prepare() -> None:
        kept = _selected(cfg, build_cases(cfg))
        if cfg.solver.kind == "fluent":
            for target, case in base_targets(cfg, kept).items():
                create_base_case(cfg, case, target)
        items = run_checks(cfg, kept, parallel=jobs)
        print(format_items(items))
        if any(it.level == ERROR for it in items):
            raise ConfigError("실행 전 점검에서 오류가 나왔습니다. 위 [오류] 항목을 고친 뒤 다시 실행하세요.")

    def do_stage1() -> None:
        remember_per(cfg, [])
        _solve(cfg, stage1_cases(cfg, _selected(cfg, build_cases(cfg)), []), jobs, "1단계 (대표 형상)")

    def do_narrow() -> None:
        r = narrow_aoa(cfg, build_cases(cfg))
        log(f"== 받음각 줄이기: {r['kept_before']}개 → {r['kept_after']}개")

    if cfg.screening is not None:
        stage("screen", do_screen)
    stage("prepare", do_prepare)
    if cfg.screening is not None:
        stage("stage1", do_stage1)
        stage("narrow", do_narrow)
    stage("run", lambda: _solve(cfg, _selected(cfg, build_cases(cfg)), jobs, "본 해석"))
    before = json.dumps(state.get("local"))
    local_search(cfg, rc, state, save, jobs)
    if json.dumps(state.get("local")) != before:
        state.pop("verify_shapes", None)  # 형상이 더 좋아졌으면 검증 대상도 다시 고른다
        save()
    result = collect(cfg, build_cases(cfg))
    return {"collect": result, "optimum": verify(cfg, vc, state, save, jobs), "file": cfg.output_dir / OPTIMUM_FILE,
            "local": state.get("local", {})}
