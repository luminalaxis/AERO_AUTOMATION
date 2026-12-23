"""CFD 전 스크리닝: 저충실도 해석으로 민감도를 보고 가망 없는 케이스를 미리 제외한다.

1. 형상별로 패널법 + 적분 경계층(panel.py)으로 Cl, Cd, 박리를 받음각에 따라 추정
2. 형상 지표: 추정 실속각, 최대 Cl, 최대 L/D
3. 계열 선별: `protect` 변수(기본 gap, overlap)를 뺀 나머지가 같은 형상을 한 계열로 묶고,
   계열 안 최고 점수로 비교해 하위 계열을 제외. 슬롯 변수(갭/오버랩)는 저충실도로 예측이 어렵고
   (합류 경계층 미고려), 메인 코드는 길수록 Re가 커져 항상 유리하므로 그 값만으로는 제외하지 않는다.
4. 받음각 선별: 추정 실속각 + 여유각을 넘는 받음각은 제외 (넘는 첫 받음각 1개는 유지)
5. 스팟 체크: 제외된 계열 중 점수가 가장 높은 계열의 최고 형상을 받음각 1~2개만 CFD로 확인.
   collect 단계에서 이 형상이 CFD에서 남긴 형상보다 좋으면 경고 → 스크리닝 기준 완화 필요
6. 결과: runs/screening/ 에 CSV, 민감도 그래프, selection.json → run 이 자동으로 반영
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import ast
from fnmatch import fnmatch
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from .cases import Case
from .config import OBJECTIVES, ConfigError, ProjectConfig, ResultsConfig, safe_name
from .geometry import build_geometry
from .geometry import geometry_params
from .meshing import mesh_name, single_thread_blas
from .panel import analyze, solve_inviscid

SCREEN_DIR = "screening"
SELECTION_FILE = "selection.json"


@dataclass
class ScreeningConfig:
    reynolds: float | None = None   # 비우면 케이스 변수 reynolds → [mesh] reynolds → 3e6
    mach: float | None = None       # 비우면 케이스 변수 mach → 0
    transition: str = "turbulent"   # turbulent (Fluent SST 완전난류와 유사) / free
    metric: str | None = None       # max_ld / max_cl / max_force. 비우면 [results] objective
    protect: list = field(default_factory=lambda: ["*gap", "*overlap", "main_chord", "chord", "ground_clearance"])
    keep_top: int = 3               # 점수 상위 N개 계열은 항상 유지
    keep_within: float = 0.05       # 최고 계열 대비 이 비율 이내면 유지
    spot_check: int = 1             # 제외된 계열 중 상위 N개는 대표 케이스만 CFD로 검증
    spot_check_values: bool = True  # 남은 계열에 없는 변수 값(예: 플랩 각도 20°)마다 그 값의 최고 계열도 대표 케이스만 검증
    flap_sep_warn: float = 0.3      # 남은 형상의 추정 플랩 박리 비율 중앙값이 이보다 크면 경고
    prune_aoa: bool = True
    sep_limit: float = 0.10         # 메인익 윗면 박리 구간 비율이 이 값을 넘으면 실속으로 판정
    aoa_margin: float = 2.0         # 추정 실속각 + 이 값까지는 해석
    aoa_step: float = 1.0           # 실속각 탐색 간격 [deg] (사이 값은 보간)
    n_side: int = 80                # 물체당 윗면/아랫면 패널 수
    workers: int = 0                # 병렬 프로세스 수 (0 = CPU 코어 수)
    exclude: list = field(default_factory=list)  # 해석 전 제외 규칙 (케이스 변수 식, 참이면 제외)
    min_clearance: float = 0.0      # 요소 간 최소 간격 [입력 길이 단위]. 이보다 좁으면 해석 전 제외

    @classmethod
    def from_dict(cls, data: dict | None) -> "ScreeningConfig":
        data = data or {}
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"[screening]에 알 수 없는 항목: {', '.join(sorted(unknown))}")
        return cls(**data)


def prefilter(cfg: ProjectConfig, cases: list[Case]) -> tuple[list[Case], dict[str, str]]:
    """해석 전에 처음부터 안 되는 조합을 뺀다. (남은 케이스, {제외 케이스: 이유}).

    1) [screening] exclude 규칙 (예: "flap2_deflection <= flap1_deflection")
    2) 형상을 실제로 만들어 봄 (패널 해석 없음): 갭/오버랩으로 플랩 위치 불가, 요소 겹침, 그 받음각에서 지면과 겹침
    3) 요소 간 최소 간격 < [screening] min_clearance
    """
    from .airfoil_db import coordinate_files
    from .expr import ExpressionError, evaluate

    missing = sorted(spec for spec, path in coordinate_files(cfg, cases).items() if not path.is_file())
    if missing:
        raise ConfigError(f"좌표 파일이 없습니다: {', '.join(missing)}. aero-auto fetch-airfoils 로 받으세요.")
    sc = ScreeningConfig.from_dict(cfg.screening)
    kept, pruned, built, used = [], {}, {}, set()
    for c in cases:
        reason = ""
        for rule in sc.exclude:
            try:
                hit = evaluate(rule, c.params)
            except ExpressionError as exc:
                if "정의되지 않은 변수" in str(exc):
                    continue  # 이 케이스에는 없는 변수 (예: 2el 케이스에 flap2 규칙) → 해당 없음
                raise ConfigError(f"[screening] exclude 규칙 오류: {exc}") from exc
            used.add(rule)
            if hit:
                reason = f"규칙: {rule}"
                break
        if not reason and "main_airfoil" in c.params:
            gp = geometry_params(c.params)
            if gp.get("ground_clearance") in (None, ""):
                gp = {k: v for k, v in gp.items() if k not in ("aoa", "rotate_aoa")}  # 회전해도 간격은 같음: 형상당 한 번만
            key = repr(sorted(gp.items()))
            if key not in built:
                try:
                    geom = build_geometry(gp, cfg.root)
                    gap = min((f["clearance"] for f in geom.info["flaps"]), default=None)
                    built[key] = (f"최소 간격 {gap:.3g} < {sc.min_clearance:g}"
                                  if gap is not None and gap < sc.min_clearance else "")
                except ConfigError as exc:
                    built[key] = f"형상 불가: {exc}"
            reason = built[key]
        if reason:
            pruned[c.name] = reason
        else:
            kept.append(c)
    # --only 등으로 일부 세트만 고르면 그 세트에 없는 변수 규칙은 적용되지 않는 게 정상 → 설정 어디에도 없는 변수만 오류
    known = set(cfg.constants) | set(cfg.sweep) | set(cfg.derived) | {k for c in cases for k in c.params}
    for s in cfg.case_sets:
        known |= set(s.get("constants", {})) | set(s.get("sweep", {}))
    unused = [r for r in sc.exclude if r not in used
              and {n.id for n in ast.walk(ast.parse(r, mode="eval")) if isinstance(n, ast.Name)} - known]
    if unused:
        raise ConfigError(f"[screening] exclude 규칙이 어떤 케이스에도 적용되지 않습니다 (변수 이름 확인): {', '.join(unused)}")
    return kept, pruned


def _geometry_params(case: Case) -> dict:
    """스크리닝 형상 단위: 받음각은 빼고 묶는다 (지면 모드에서는 받음각도 형상 변수지만 스윕 축으로 쓴다)."""
    return {k: v for k, v in geometry_params(case.params).items() if k != "aoa"}


def _flow(case: Case, cfg: ProjectConfig, sc: ScreeningConfig) -> tuple[float, float]:
    re = sc.reynolds or case.params.get("reynolds") or (cfg.mesh or {}).get("reynolds") or 3e6
    mach = sc.mach if sc.mach is not None else case.params.get("mach", 0.0)
    return float(re), float(mach)


def _stall_alpha(alphas: np.ndarray, sep: np.ndarray, limit: float) -> float | None:
    above = np.nonzero(sep > limit)[0]
    if not above.size:
        return None
    i = above[0]
    if i == 0:
        return float(alphas[0])
    a0, a1, s0, s1 = alphas[i - 1], alphas[i], sep[i - 1], sep[i]
    return float(a0 + (limit - s0) / (s1 - s0) * (a1 - a0)) if s1 != s0 else float(a1)


def evaluate_geometry(params: dict, root: Path, case_alphas: list[float], re: float, mach: float,
                      sc: ScreeningConfig, x_param: str, cache: dict | None = None,
                      limits: ResultsConfig | None = None) -> dict:
    """한 형상의 받음각 스윕 저충실도 해석. 실패(형상 불가)면 ConfigError.

    비점성 해는 Re/Mach와 무관하므로 cache에 형상별로 저장해 조건(속도)마다 재사용한다.

    제한 조건([results] max_cda_per_m, min_ld)이 있으면 추정값이 제한 안에 드는 받음각에서만 최대값을 고른다.
    저충실도 항력은 부정확하므로 드는 받음각이 없어도 형상을 불가로 처리하지 않는다: 제한에 가장 가까운 받음각의 값에
    (제한 대비 비율 < 1)을 곱해 *_max_est 점수만 낮추고 limits_est = False 로 표시한다 (상위 계열·스팟 체크로는 남을 수 있음).
    """
    cache = {} if cache is None else cache
    ground = params.get("ground_clearance") not in (None, "")
    lo, hi = min(case_alphas), max(case_alphas) + sc.aoa_margin + (2 if ground else 4)
    grid = np.unique(np.round(np.concatenate([np.arange(lo, hi + 1e-9, sc.aoa_step), case_alphas]), 6))

    if not ground:
        # 자유류에서는 뒤집힌(다운포스) 날개가 똑바른 날개의 정확한 거울상이므로, 똑바른 형상을
        # 같은 받음각으로 풀면 양력 = 다운포스 크기, 항력·박리는 동일하다.
        params = {k: v for k, v in params.items() if k != "downforce"}
        key = repr(sorted(params.items()))  # 같은 형상은 조건(속도)이 달라도 비점성 해 재사용
        if key not in cache:
            geom = build_geometry(params, root)
            cache[key] = (geom, solve_inviscid(geom, sc.n_side))
        geom, sol = cache[key]
        pts = [analyze(sol, a, re, mach, sc.transition) for a in grid]
    else:
        # 지면 효과: 받음각마다 날개를 메인 앞전 기준으로 회전해 지면 거울상과 함께 푼다 (유동은 수평).
        downforce = bool(params.get("downforce"))
        sign = -1.0 if downforce else 1.0
        pts = []
        for a in grid:
            key = (repr(sorted(params.items())), float(a))
            if key not in cache:
                try:
                    g = build_geometry({**params, "aoa": float(a)}, root)
                except ConfigError:
                    cache[key] = None  # 이 받음각에서는 지면과 겹침
                else:
                    cache[key] = (g, solve_inviscid(g, sc.n_side, ground_y=g.info["ground_y"]))
            if cache[key] is None:
                continue
            geom, sol = cache[key]
            p = analyze(sol, 0.0, re, mach, sc.transition, suction_lower=downforce)
            pts.append(replace(p, alpha=float(a), cl=sign * p.cl, cl_elements=[sign * c for c in p.cl_elements]))
        if not pts:
            raise ConfigError("모든 받음각에서 날개가 지면과 겹칩니다.")
        grid = np.array([p.alpha for p in pts])

    sep = np.array([p.sep_upper[0] for p in pts])
    a_stall = _stall_alpha(grid, sep, sc.sep_limit)
    valid = [p for p in pts if a_stall is None or p.alpha <= a_stall]
    valid = valid or pts[:1]
    limits = limits or ResultsConfig()
    ratios = [limits.limit_ratio(p.cd, p.ld, params.get("chord")) for p in valid]
    ratio = max(ratios)
    valid = [p for p, r in zip(valid, ratios) if r == ratio]
    best_cl = max(valid, key=lambda p: p.cl)
    best_ld = max(valid, key=lambda p: p.ld)
    by_alpha = {round(p.alpha, 6): p for p in pts}
    return {
        "alpha_stall_est": a_stall,
        "cl_max_est": best_cl.cl * ratio,
        f"{x_param}@cl_max_est": best_cl.alpha,
        "ld_max_est": best_ld.ld * ratio,
        f"{x_param}@ld_max_est": best_ld.alpha,
        "flap_sep_est": max(max(p.sep_upper[1:]) for p in valid) if len(geom.elements) > 1 else 0.0,
        "min_clearance": min((f["clearance"] for f in geom.info["flaps"]), default=""),
        **({"limits_est": bool(ratio >= 1)} if limits.has_limits else {}),
        "_polar": pts,
        "_by_alpha": by_alpha,
    }


def _evaluate_task(gp: dict, root: Path, items: list, sc: ScreeningConfig, x_param: str,
                   limits: ResultsConfig) -> dict:
    """한 형상의 모든 조건 평가 (병렬 작업 단위). 반환: {그룹 키: 결과 dict 또는 오류 메시지}."""
    cache: dict = {}
    out = {}
    for key, alphas in items:
        _, _, re, mach = key
        try:
            out[key] = evaluate_geometry(gp, root, alphas, re, mach, sc, x_param, cache, limits)
        except ConfigError as exc:
            out[key] = str(exc)
    return out


def condition_label(cond: tuple) -> str:
    return ", ".join(f"{k}={v}" for k, v in cond) or "all"


def screen(cfg: ProjectConfig, cases: list[Case], log=print) -> dict:
    sc = ScreeningConfig.from_dict(cfg.screening)
    all_cases = cases
    cases, pre_pruned = prefilter(cfg, cases)
    if not cases:
        raise ConfigError("해석 전 제외 단계에서 모든 케이스가 빠졌습니다: " + next(iter(pre_pruned.values())))
    metric = sc.metric or cfg.results.objective
    if metric not in OBJECTIVES:
        raise ConfigError(f"[screening] metric은 {', '.join(OBJECTIVES)} 중 하나여야 합니다: {metric!r}")
    score_key = OBJECTIVES[metric] + "_est"
    if metric == "max_force" and any(not isinstance(c.params.get("chord"), (int, float)) for c in cases):
        raise ConfigError("objective = \"max_force\"에는 케이스 변수 chord [m]가 필요합니다 ([derived] 참고).")
    if cfg.results.max_cda_per_m is not None and any(not isinstance(c.params.get("chord"), (int, float)) for c in cases):
        raise ConfigError("[results] max_cda_per_m에는 케이스 변수 chord [m]가 필요합니다 ([derived] 참고).")
    x_param = cfg.results.x_param
    split_by = cfg.results.split_by
    if any("main_airfoil" not in c.params for c in cases):
        raise ConfigError("스크리닝에는 형상 변수(main_airfoil 등)가 필요합니다.")
    if any(x_param not in c.params for c in cases):
        raise ConfigError(f"스크리닝에는 받음각 변수 '{x_param}'가 필요합니다 ([results] x_param).")
    missing = [k for k in split_by if any(k not in c.params for c in cases)]
    if missing:
        raise ConfigError(f"[results] split_by 변수가 케이스에 없습니다: {', '.join(missing)}")

    # 형상 × 운용 조건(split_by, 예: 속도)별로 케이스 묶기.
    # 케이스 세트(예: 2단/3단)도 조건처럼 따로 선별한다: 구성이 다르면 L/D만으로 비교하기 어렵고
    # (3단은 양력이 크지만 항력도 커서 L/D로는 항상 불리) 구성 간 비교는 CFD 결과로 해야 하기 때문.
    cond_keys = (["case_set"] if any("case_set" in c.params for c in cases) else []) + list(split_by)
    # 같은 세트에 지면 케이스와 자유류(리어윙) 케이스가 섞이면 따로 선별 (지면 효과로 점수 크기가 전혀 다름)
    free = {c.params.get("ground_clearance") in (None, "") for c in cases}
    groups: dict[tuple, list[Case]] = {}
    for c in cases:
        cond = tuple((k, c.params.get(k)) for k in cond_keys)
        if len(free) > 1:
            cond += (("free_stream", c.params.get("ground_clearance") in (None, "")),)
        groups.setdefault((mesh_name(_geometry_params(c)), cond, *_flow(c, cfg, sc)), []).append(c)

    all_keys = list(dict.fromkeys(k for c in cases for k in _geometry_params(c)))
    varying = [k for k in all_keys if len({repr(_geometry_params(c).get(k)) for c in cases}) > 1]
    family_keys = [k for k in varying if not any(fnmatch(k, pat) for pat in sc.protect)]

    # 형상별로 모든 조건(속도)을 한 작업으로 묶어 병렬 실행 (같은 형상의 비점성 해는 작업 안에서 재사용)
    tasks: dict[str, list] = {}
    for (gname, cond, re, mach), gcases in groups.items():
        alphas = sorted({float(c.params[x_param]) for c in gcases})
        tasks.setdefault(gname, []).append(((gname, cond, re, mach), alphas))
    results: dict[tuple, dict | str] = {}
    workers = sc.workers or os.cpu_count() or 1
    args = [(_geometry_params(groups[items[0][0]][0]), cfg.root, items, sc, x_param, cfg.results) for items in tasks.values()]
    done = 0
    if workers > 1 and len(args) > 1:
        # 작업 프로세스마다 행렬 계산(BLAS) 스레드를 1개로 제한: 그대로 두면 프로세스 수 × 코어 수만큼
        # 스레드가 경합해 수십 배 느려진다. spawn으로 새로 띄워야 환경변수가 numpy 로드 전에 적용된다.
        with single_thread_blas(), ProcessPoolExecutor(max_workers=workers,
                                                       mp_context=mp.get_context("spawn")) as pool:
            for fut in as_completed([pool.submit(_evaluate_task, *a) for a in args]):
                results.update(fut.result())
                done += 1
                if done % 25 == 0 or done == len(args):
                    log(f"  저충실도 해석 {done}/{len(args)} 형상 ({workers}개 프로세스)")
    else:
        for a in args:
            results.update(_evaluate_task(*a))
            done += 1
            if done % 25 == 0 or done == len(args):
                log(f"  저충실도 해석 {done}/{len(args)} 형상")

    geoms: list[dict] = []
    for (gname, cond, re, mach), gcases in groups.items():
        gp = _geometry_params(gcases[0])
        row = {"geometry": gname, "condition": condition_label(cond), **dict(cond),
               **{k: gp.get(k, "") for k in varying}, "reynolds": re, "mach": mach,
               "family": ", ".join(f"{k}={gp.get(k)}" for k in family_keys) or "all",
               "n_cases": len(gcases)}
        res = results[(gname, cond, re, mach)]
        if isinstance(res, str):
            row.update(feasible=False, reason=f"형상 불가: {res}")
        else:
            row.update(res)
            row["feasible"] = True
            if metric == "max_force":  # Cl × 메인 코드 [m]: 같은 속도에서 단위 폭당 힘에 비례
                row["force_max_est"] = row["cl_max_est"] * gcases[0].params["chord"]
        row["_cases"] = gcases
        row["_cond"] = cond
        geoms.append(row)

    # 조건(속도 등)마다 따로 계열 선별: 특정 조건에서만 좋은 계열도 그 조건에서는 유지
    conditions = list(dict.fromkeys(g["_cond"] for g in geoms))
    summary, spot = [], []
    for cond in conditions:
        cg = [g for g in geoms if g["_cond"] == cond]
        families: dict[str, float] = {}
        for g in cg:
            if g["feasible"]:
                families[g["family"]] = max(families.get(g["family"], -math.inf), g[score_key])
        ranked = sorted(families.items(), key=lambda kv: kv[1], reverse=True)
        best = ranked[0][1] if ranked else 0.0
        threshold = best - abs(best) * sc.keep_within
        keep_family = {f for r, (f, s) in enumerate(ranked, start=1) if r <= sc.keep_top or s >= threshold}
        family_rank = {f: r for r, (f, _) in enumerate(ranked, start=1)}
        for g in cg:
            if not g["feasible"]:
                g["keep"] = False
                continue
            g["family_rank"] = family_rank[g["family"]]
            g["family_score"] = families[g["family"]]
            g["keep"] = g["family"] in keep_family
            if not g["keep"]:
                g["reason"] = (f"[{condition_label(cond)}] 계열 {score_key} {families[g['family']]:.3g} "
                               f"< 기준 {threshold:.3g} (상위 {sc.keep_top}개 밖)")
        # 스팟 체크: 제외된 계열 중 상위 계열의 최고 형상, 추정 최적 받음각 근처 케이스만 유지
        spot_fams = [f for f, _ in ranked if f not in keep_family][: sc.spot_check]
        if sc.spot_check_values:
            # 저충실도 점수가 한쪽 끝 값(예: 가장 큰 플랩 각도)에만 몰리면 반대쪽 값은 CFD로 한 번도 확인하지
            # 못한다. 남은 계열에 없는 변수 값마다 그 값을 가진 최고 계열을 스팟 체크에 넣는다.
            fam_values = {}
            for g in cg:
                if g["feasible"]:
                    fam_values.setdefault(g["family"], {(k, repr(g.get(k))) for k in family_keys})
            covered = set().union(*(fam_values[f] for f in keep_family | set(spot_fams) if f in fam_values))
            for fam, _ in ranked:
                if fam not in keep_family and fam not in spot_fams and fam_values[fam] - covered:
                    spot_fams.append(fam)
                    covered |= fam_values[fam]
        for fam in spot_fams:
            g = max((g for g in cg if g["feasible"] and g["family"] == fam), key=lambda g: g[score_key])
            alphas = sorted({float(c.params[x_param]) for c in g["_cases"]})
            targets = {g[f"{x_param}@ld_max_est"], g[f"{x_param}@cl_max_est"]}
            picks = {min(alphas, key=lambda a: abs(a - t)) for t in targets}
            g["spot_check"] = True
            spot.append({"geometry": g["geometry"], "condition": dict(cond),
                         "cases": [c.name for c in g["_cases"] if float(c.params[x_param]) in picks]})
        summary.append({"condition": condition_label(cond), "families": len(families),
                        "families_kept": len(keep_family),
                        "best": [g for g in sorted((g for g in cg if g["feasible"]),
                                                   key=lambda g: -g[score_key])][:3]})
    spot_cases = {n for s in spot for n in s["cases"]}

    case_rows, kept, pruned = [], [], {}
    for g in geoms:
        a_cut = None
        if g["keep"] and sc.prune_aoa and g.get("alpha_stall_est") is not None:
            a_cut = g["alpha_stall_est"] + sc.aoa_margin
            beyond = sorted(float(c.params[x_param]) for c in g["_cases"] if float(c.params[x_param]) > a_cut)
            if beyond:
                a_cut = beyond[0]  # 실속 이후 거동 확인용으로 넘는 첫 받음각 1개는 유지
        g["aoa_cut"] = a_cut
        for c in sorted(g["_cases"], key=lambda c: float(c.params[x_param])):
            a = float(c.params[x_param])
            est = g.get("_by_alpha", {}).get(round(a, 6))
            reason = g.get("reason", "") if not g["keep"] else ""
            if g["keep"] and a_cut is not None and a > a_cut:
                reason = f"추정 실속각 {g['alpha_stall_est']:.1f}° + {sc.aoa_margin:g}° 초과"
            if c.name in spot_cases:
                reason = ""
            keep = not reason
            case_rows.append({"case": c.name, "geometry": g["geometry"], "condition": g["condition"],
                              x_param: a, "reynolds": g["reynolds"], "mach": g["mach"],
                              "cl_est": est.cl if est else "", "cd_est": est.cd if est else "",
                              "ld_est": est.ld if est else "",
                              "cl_main_est": est.cl_elements[0] if est else "",
                              "sep_main_est": est.sep_upper[0] if est else "",
                              "keep": keep, "reason": reason, "spot_check": c.name in spot_cases})
            if keep:
                kept.append(c.name)
            else:
                pruned[c.name] = reason

    case_rows += [{"case": n, "keep": False, "reason": r} for n, r in pre_pruned.items()]
    warnings = _flap_separation_warnings(geoms, conditions, sc)

    out = cfg.output_dir / SCREEN_DIR
    if out.is_dir():
        shutil.rmtree(out)  # 이전 스크리닝의 조건별 그래프 폴더가 섞이지 않도록
    out.mkdir(parents=True)
    public = [{k: v for k, v in g.items() if not k.startswith("_")} for g in geoms]
    public.sort(key=lambda g: (g["condition"], not g["feasible"], -(g.get(score_key) or -math.inf)))
    _write_csv(out / "geometries.csv", public)
    _write_csv(out / "cases.csv", case_rows)
    # 실행 우선순위 (run --priority): 스팟 체크 → 계열 순위 → 형상 점수 → 받음각. 배치를 중간에 멈춰도
    # 스크리닝 검증 결과와 유망한 형상의 받음각 스윕이 먼저 남는다.
    order: dict[str, tuple] = {}
    for g in geoms:
        for c in g["_cases"]:
            order[c.name] = (0 if c.name in spot_cases else 1, g.get("family_rank", 10**6),
                             -(g.get(score_key) or 0.0), float(c.params[x_param]))
    priority = sorted(kept, key=lambda n: order.get(n, (2,)))
    pruned.update(pre_pruned)
    selection = {"all_cases": [c.name for c in all_cases], "prefiltered": len(pre_pruned), "kept": kept, "pruned": pruned,
                 "spot_check": spot, "priority": priority, "metric": score_key, "split_by": split_by,
                 "settings": asdict(sc)}
    (out / SELECTION_FILE).write_text(json.dumps(selection, ensure_ascii=False, indent=1), encoding="utf-8")

    from .plots import plot_screening
    plots = []
    for cond in conditions:
        sub = out if len(conditions) == 1 else out / safe_name("_".join(f"{k}={v}" for k, v in cond))
        plots += plot_screening([g for g in geoms if g["_cond"] == cond], varying, score_key, x_param,
                                sc.protect, sub, title=condition_label(cond) if cond else "")
    return {"dir": out, "geometries": public, "kept": kept, "pruned": pruned, "plots": plots,
            "score_key": score_key, "conditions": summary, "spot_check": spot, "warnings": warnings,
            "prefiltered": len(pre_pruned)}


def _flap_separation_warnings(geoms: list[dict], conditions: list, sc: ScreeningConfig) -> list[str]:
    """남은 형상의 플랩 흡입면 박리 추정이 크면 경고 (조건별 값을 한 메시지로). 선별 점수(비점성 Cl)는
    박리로 인한 양력 손실을 반영하지 않아서, 박리가 큰 형상(큰 플랩 각도 등)이 실제보다 좋게 평가된다."""
    parts = []
    for cond in conditions:
        cg = [g for g in geoms if g["_cond"] == cond and g["feasible"] and g.get("flap_sep_est")]
        kept = [g["flap_sep_est"] for g in cg if g["keep"]]
        other = [g["flap_sep_est"] for g in cg if not g["keep"]]
        if kept and float(np.median(kept)) > sc.flap_sep_warn:
            parts.append(f"[{condition_label(cond)}] {np.median(kept):.0%}"
                         + (f" (제외 {np.median(other):.0%})" if other else ""))
    if not parts:
        return []
    return [f"남은 형상의 플랩 박리 추정 중앙값이 {sc.flap_sep_warn:.0%}를 넘습니다: " + ", ".join(parts)
            + ". 선별 점수(비점성 Cl)는 박리로 인한 양력 손실을 반영하지 않아 플랩 각도가 큰 형상이 유리하게 나옵니다. "
            "run --priority 로 스팟 체크 케이스를 먼저 CFD로 돌려 collect 경고를 확인하고, 필요하면 [screening] protect에 "
            "\"*deflection\"을 넣어 각도를 CFD로 비교하세요."]


def check_spot(selection: dict, ranking: list[dict]) -> list[str]:
    """스팟 체크 형상의 CFD 결과가 같은 조건에서 유지된 형상보다 좋으면 경고 메시지를 만든다."""
    key = str(selection.get("metric", "cl_max_est")).removesuffix("_est")

    def in_condition(r: dict, cond: dict) -> bool:
        # 값이 하나뿐인 조건 변수(예: 속도 하나, 세트 하나)는 형상 구분 변수가 아니라서 순위 행에 열이 없다.
        # 그런 변수는 모든 행이 같은 값이므로 맞는 것으로 본다 (없는 열을 다르다고 보면 경고가 아예 안 나온다)
        return all(k not in r or r[k] == v for k, v in cond.items())

    spot_geoms = {(s["geometry"], tuple(sorted(s["condition"].items()))) for s in selection.get("spot_check") or []}
    warnings = []
    for s in selection.get("spot_check") or []:
        same = [r for r in ranking if r.get("geometry") and r.get(key) is not None
                and in_condition(r, s["condition"])]
        mine = [r for r in same if r["geometry"] == s["geometry"] and r.get("feasible", True)]
        kept = [r for r in same if (r["geometry"], tuple(sorted(s["condition"].items()))) not in spot_geoms]
        others = [r[key] for r in kept if r.get("feasible", True)]
        if mine and kept and not others:
            warnings.append(f"[{condition_label(tuple(s['condition'].items()))}] 유지된 형상은 모두 제한 조건을 넘는데 스팟 체크 형상 "
                            f"{s['geometry']}는 만족합니다. [screening] keep_within 을 늘려 다시 screen 하세요.")
        if mine and others and mine[0][key] > min(others):
            cond = condition_label(tuple(s["condition"].items()))
            warnings.append(
                f"[{cond}] 스팟 체크 형상 {s['geometry']}의 CFD {key} {mine[0][key]:.3g}가 유지된 형상의 "
                f"최저값 {min(others):.3g}보다 높습니다. 스크리닝이 좋은 형상을 놓쳤을 수 있으니 "
                "[screening] keep_within 을 늘려 다시 screen 하는 것을 권장합니다."
            )
    return warnings


def _write_csv(path: Path, rows: list[dict]) -> None:
    columns: list[str] = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def load_selection(cfg: ProjectConfig) -> dict | None:
    path = cfg.output_dir / SCREEN_DIR / SELECTION_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
