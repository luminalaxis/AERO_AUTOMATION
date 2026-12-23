"""Fluent 리포트 파일(.out) 파싱 및 결과 요약 CSV 생성."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

from .cases import Case
from .config import OBJECTIVES, ProjectConfig, safe_name
from .convergence import DIVERGED, OSCILLATING, ConvergenceConfig, classify, coefficient_history, solver_log_info
from .meshing import mesh_name
from .runner import LOG_NAME, TRANSCRIPT_NAME, read_status

_QUOTED = re.compile(r'"([^"]*)"')
_INDEX_COLUMNS = {"iteration", "time step", "flow-time", "flow time"}


def parse_report_file(path: Path) -> tuple[list[str], list[list[float]]]:
    """Fluent report-file 형식을 읽는다.

    예::

        "cl-rfile"
        "Iteration" "cl" "cd"
        ("Iteration" "cl" "cd")
        1 0.123 0.0456
    """
    headers: list[str] = []
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            values = [float(tok) for tok in line.split()]
        except ValueError:
            names = _QUOTED.findall(line)
            if len(names) > 1:
                headers = names
            continue
        if headers and len(values) == len(headers):
            rows.append(values)
    return headers, rows


def summarize_report(path: Path, average_last: int = 1) -> dict[str, float]:
    return summarize_rows(*parse_report_file(path), average_last)


def summarize_rows(headers: list[str], rows: list[list[float]], average_last: int = 1) -> dict[str, float]:
    if not rows:
        return {}
    tail = rows[-max(1, average_last):]
    summary = {}
    for col, name in enumerate(headers):
        if name.lower() in _INDEX_COLUMNS:
            continue
        summary[name] = sum(r[col] for r in tail) / len(tail)
    summary["iter_done"] = rows[-1][0]
    return summary


def _wind_axes(row: dict, aoa_key: str) -> None:
    """물체축 힘계수(cx, cy)를 받음각으로 회전해 양력/항력계수(cl, cd)를 만든다.

    리포트 이름이 cx/cy 로 시작하면 같은 접미사끼리 짝을 짓는다 (예: cx-flap, cy-flap → cl-flap, cd-flap).
    받음각이 바뀌어도 Fluent 쪽 force vector를 매번 바꿀 필요가 없다.
    """
    # 실제 유입 각도 (다운포스 날개는 flow_angle = -aoa). 다운포스면 cl 부호를 바꿔 아래 방향을 +로.
    angle = row.get("flow_angle", row.get(aoa_key))
    if not isinstance(angle, (int, float)):
        return
    a = math.radians(angle)
    sign = -1.0 if row.get("downforce") else 1.0
    for key in [k for k in row if k.lower().startswith("cx")]:
        suffix = key[2:]
        ky = next((k for k in row if k.lower() == "cy" + suffix.lower()), None)
        cx, cy = row[key], row.get(ky)
        if ky is None or not isinstance(cx, float) or not isinstance(cy, float):
            continue
        row["cl" + suffix] = sign * (cy * math.cos(a) - cx * math.sin(a))
        row["cd" + suffix] = cx * math.cos(a) + cy * math.sin(a)


def summarize_case(cfg: ProjectConfig, case: Case) -> dict:
    status = read_status(case)
    row = {"case": case.name, "group": case.group, **case.params}
    if case.mesh is not None:
        row["mesh"] = case.mesh.name
    if "main_airfoil" in case.params:
        # 형상 이름 (받음각 제외): 지면 모드에서는 메쉬가 받음각마다 다르므로 순위·비교는 이 이름으로.
        # [mesh]가 없는 프로젝트에서도 스크리닝 스팟 체크(check_spot)가 이 이름으로 형상을 찾는다
        row["geometry"] = mesh_name({k: v for k, v in case.params.items() if k != cfg.results.x_param})
    row["state"] = status.get("state", "pending")
    row["elapsed_min"] = round(status["elapsed_sec"] / 60, 2) if status.get("elapsed_sec") else ""
    files = sorted({p for pattern in cfg.results.report_files for p in case.dir.glob(pattern)})
    reports = [(path, *parse_report_file(path)) for path in files]
    angle = row.get("flow_angle", row.get(cfg.results.x_param))
    history = next((h for h in (coefficient_history(headers, data, angle, bool(row.get("downforce")))
                                for _, headers, data in reports) if h is not None), None)
    conv: dict = {}
    if row["state"] not in ("pending", "screened"):
        log_info = solver_log_info(case.dir / LOG_NAME, case.dir / TRANSCRIPT_NAME)
        conv = classify(history, ConvergenceConfig.from_dict(cfg.convergence), status, log_info)
        conv.update({k: v for k, v in log_info.items() if k.startswith("res_")})
    # 결과값 = 마지막 N 반복 평균. 진동 케이스는 average_last_oscillating(예: 500)으로 더 길게 평균
    window = cfg.results.average_last
    if conv.get("conv_state") == OSCILLATING and cfg.results.average_last_oscillating:
        window = cfg.results.average_last_oscillating
    for path, headers, data in reports:
        for key, value in summarize_rows(headers, data, window).items():
            if key == "iter_done":
                row["iter_done"] = max(row.get("iter_done", 0), int(value))
                continue
            column = key if key not in row else f"{path.stem}.{key}"
            row[column] = value
        if data:
            row["avg_iters"] = max(row.get("avg_iters", 0), min(max(1, window), len(data)))
    row.update(conv)
    if cfg.results.wind_axes:
        _wind_axes(row, cfg.results.x_param)
    if isinstance(row.get("cl"), float) and isinstance(row.get("cd"), float) and row["cd"]:
        row["l/d"] = row["cl"] / row["cd"]
    _forces_per_span(row)
    return row


def _forces_per_span(row: dict) -> None:
    """케이스 변수 velocity[m/s], chord[m]가 있으면 단위 폭(1 m)당 양력/항력 [N/m]도 계산.

    코드 길이가 다른 형상끼리 실제 힘을 비교할 때 사용 (계수는 각자의 코드로 무차원화돼 있음).
    """
    v, c = row.get("velocity"), row.get("chord")
    if not isinstance(v, (int, float)) or not isinstance(c, (int, float)):
        return
    rho = row.get("density", 1.225)
    q = 0.5 * rho * v**2
    lift_name = "downforce_N_per_m" if row.get("downforce") else "lift_N_per_m"
    for coef, name in (("cl", lift_name), ("cd", "drag_N_per_m")):
        if isinstance(row.get(coef), float):
            row[name] = q * c * row[coef]


def _write_csv(path: Path, rows: list[dict]) -> Path:
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 엑셀에서 바로 열어도 한글이 깨지지 않도록
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def geometry_keys(cfg: ProjectConfig, cases: list[Case]) -> list[str]:
    """형상을 구분하는 변수: 케이스마다 값이 다른 변수 중 받음각/파생 변수를 뺀 것.

    flow_angle(받음각에서 자동으로 정해지는 유입 각도)도 뺀다. 넣으면 자유류 프로젝트에서 받음각마다
    다른 형상으로 취급돼 순위가 (형상, 받음각)마다 한 줄씩 나온다.
    """
    keys = []
    # 모든 케이스의 변수를 본다: 세트마다 변수가 다르면(예: 3단에만 있는 flap2_*) 첫 케이스에 없는 변수도
    # 형상을 구분해야 한다. 빠뜨리면 그 변수만 다른 형상들이 순위·그래프에서 하나로 합쳐진다
    for k in dict.fromkeys(k for c in cases for k in c.params):
        if k in (cfg.results.x_param, "flow_angle") or k in cfg.derived:
            continue
        if len({repr(c.params.get(k)) for c in cases}) > 1:
            keys.append(k)
    return keys


def has_result(row: dict) -> bool:
    """순위·그래프에 쓸 수 있는 결과인지: 실행이 끝났고, cl이 유한한 값이고, 발산 판정이 아님.

    Fluent가 발산 메시지 없이 끝나도 계수가 비정상적으로 크면 conv_state가 diverged가 된다. 그런 값이
    최대 Cl로 뽑히면 그 형상이 순위 1위가 되므로 뺀다.
    """
    cl = row.get("cl")
    return (row.get("state") == "done" and isinstance(cl, float) and math.isfinite(cl)
            and row.get("conv_state") != DIVERGED)


def _force(row: dict) -> float | None:
    return row.get("downforce_N_per_m", row.get("lift_N_per_m"))


def within_limits(cfg: ProjectConfig, row: dict) -> bool:
    """[results] max_cda_per_m, min_ld 제한을 만족하는지 (제한이 없으면 항상 True)."""
    return cfg.results.limit_ratio(row.get("cd"), row.get("l/d"), row.get("chord")) >= 1


def case_score(cfg: ProjectConfig, row: dict) -> float | None:
    """[results] objective 값. 결과 없음·발산·제한 초과면 None. 모든 최적화 단계가 이 값으로 비교한다."""
    if not has_result(row) or not within_limits(cfg, row):
        return None
    value = {"max_ld": row.get("l/d"), "max_cl": row["cl"], "max_force": _force(row)}[cfg.results.objective]
    return value if isinstance(value, float) and math.isfinite(value) else None


def rank_geometries(rows: list[dict], keys: list[str], x_param: str, objective: str,
                    split_by: list[str] = (), allowed=None) -> list[dict]:
    """형상별 최대 Cl/L/D. split_by가 있으면 그 조건(예: 속도)마다 따로 순위를 매긴다.
    발산 판정(conv_state = diverged) 케이스는 쓰지 않는다.
    allowed(row) → bool 을 주면 만족하는 케이스 안에서만 최적값을 고르고, 하나도 없는 형상은 feasible=False로 맨 뒤에 둔다."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if has_result(r):
            groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    ranking = []
    for values, done in groups.items():
        inside = [r for r in done if allowed(r)] if allowed else done
        rs = inside or done
        best_cl = max(rs, key=lambda r: r["cl"])
        entry = {**dict(zip(keys, values)), "n_aoa": len(done),
                 "cl_max": best_cl["cl"], f"{x_param}@cl_max": best_cl.get(x_param)}
        with_ld = [r for r in rs if isinstance(r.get("l/d"), float) and math.isfinite(r["l/d"])]
        if with_ld:
            best_ld = max(with_ld, key=lambda r: r["l/d"])
            entry.update({"ld_max": best_ld["l/d"], f"{x_param}@ld_max": best_ld.get(x_param),
                          "cl@ld_max": best_ld["cl"], "cd@ld_max": best_ld.get("cd")})
        with_n = [r for r in rs if isinstance(_force(r), float)]
        if with_n:
            best_n = max(with_n, key=_force)
            entry.update({"force_max": _force(best_n), f"{x_param}@force_max": best_n.get(x_param)})
        best = {"max_ld": best_ld if with_ld else None, "max_force": best_n if with_n else None}.get(objective, best_cl)
        entry["conv_state"] = best.get("conv_state") if best else None  # 1위가 진동 케이스의 평균값인지 보이게
        if "geometry" in rs[0]:
            entry["geometry"] = rs[0]["geometry"]
        if allowed:
            entry["feasible"] = bool(inside)
        ranking.append(entry)
    sort_key = OBJECTIVES[objective]
    ranking.sort(key=lambda e: (tuple(e.get(k) for k in split_by), not e.get("feasible", True), -e.get(sort_key, float("-inf"))))
    counter: dict[tuple, int] = {}
    for e in ranking:
        cond = tuple(e.get(k) for k in split_by)
        counter[cond] = counter.get(cond, 0) + 1
        e["rank"] = counter[cond]
    return ranking


def collect(cfg: ProjectConfig, cases: list[Case], plots: bool = True) -> dict:
    """summary.csv, ranking.csv, 케이스별 수렴 그래프, 요약 그래프 생성."""
    rows = [summarize_case(cfg, c) for c in cases]
    out_dir = cfg.output_dir
    result = {"summary": _write_csv(out_dir / cfg.results.summary_file, rows), "ranking": None,
              "top": [], "plots": []}

    keys = geometry_keys(cfg, cases)
    split_by = [k for k in cfg.results.split_by if k in keys]
    if len({r.get("turbulence_model") for r in rows}) > 1 and "turbulence_model" not in split_by:
        split_by.append("turbulence_model")  # 같은 형상도 모델에 따라 Cd가 20% 넘게 달라 한 순위로 섞지 않는다
    keys = [k for k in keys if k not in split_by] + split_by
    ranking = rank_geometries(rows, keys, cfg.results.x_param, cfg.results.objective, split_by,
                              (lambda r: within_limits(cfg, r)) if cfg.results.has_limits else None)
    feasible = [e for e in ranking if e.get("feasible", True)]
    if ranking:
        result["ranking"] = _write_csv(out_dir / "ranking.csv", ranking)
        result["top"] = [e for e in feasible if e["rank"] <= 3] if split_by else feasible[:5]
    from .screening import check_spot, load_selection
    selection = load_selection(cfg)
    result["warnings"] = check_spot(selection, ranking) if selection else []
    if n_over := len(ranking) - len(feasible):
        result["warnings"].append(f"제한 조건([results] max_cda_per_m, min_ld)을 만족하는 받음각이 없는 형상 {n_over}/{len(ranking)}개는 "
                                  "ranking.csv 맨 뒤에 feasible=False로 두었습니다.")
    n_diverged = sum(1 for r in rows if r.get("state") == "done" and r.get("conv_state") == DIVERGED)
    if n_diverged:
        result["warnings"].append(f"발산 판정(conv_state = diverged) 케이스 {n_diverged}개는 순위와 그래프에서 뺐습니다 "
                                  f"({cfg.results.summary_file}의 conv_reason 확인).")
    template = cfg.template.read_text(encoding="utf-8") if cfg.template.is_file() else ""
    if any("write-case-data" in ln and not ln.lstrip().startswith(";") for ln in template.splitlines()):
        no_data = [r["case"] for r, c in zip(rows, cases) if r.get("state") == "done"
                   and not (any(c.dir.glob("*.cas.h5")) and any(c.dir.glob("*.dat.h5")))]
        if no_data:
            result["warnings"].append(f"끝난 케이스 {len(no_data)}개에 .cas.h5/.dat.h5 결과 파일이 없습니다 "
                                      f"(예: {no_data[0]}). transcript.txt에서 write-case-data 오류를 확인하세요.")

    if plots:
        from .plots import plot_convergence, plot_summary
        states = {r["case"]: r.get("conv_state") for r in rows}
        for case in cases:
            files = sorted({p for pat in cfg.results.report_files for p in case.dir.glob(pat)})
            if files:
                state = states.get(case.name)
                title = f"{case.name} [{state}]" if state else case.name
                plot_convergence(files, case.dir / "convergence.png", title=title)
        geo_keys = [k for k in keys if k not in split_by]
        cl_label = "Cl (downforce +)" if any(r.get("downforce") for r in rows) else "Cl"
        if split_by:
            # 조건(속도 등)별 폴더에 그래프를 따로 저장
            conds = sorted({tuple(r.get(k) for k in split_by) for r in rows})
            for cond in conds:
                sub = [r for r in rows if tuple(r.get(k) for k in split_by) == cond]
                label = safe_name(", ".join(f"{k}={v}" for k, v in zip(split_by, cond)))
                result["plots"] += plot_summary(sub, out_dir / "plots" / label, cfg.results.x_param, geo_keys, cl_label)
            if len(split_by) == 1 and ranking:
                from .plots import plot_condition_trend
                path = plot_condition_trend(feasible, split_by[0], geo_keys, cfg.results.objective,
                                            out_dir / "plots" / f"by_{split_by[0]}.png")
                if path:
                    result["plots"].append(path)
        else:
            result["plots"] = plot_summary(rows, out_dir / "plots", cfg.results.x_param, geo_keys, cl_label)
        result["plots"] += _screening_comparison(rows, out_dir)
    return result


def _screening_comparison(rows: list[dict], out_dir: Path) -> list[Path]:
    """스크리닝 추정값과 CFD 결과 비교 그래프 (스크리닝을 얼마나 믿을지 판단용)."""
    from .plots import plot_screening_vs_cfd
    from .screening import SCREEN_DIR

    est_file = out_dir / SCREEN_DIR / "cases.csv"
    if not est_file.is_file():
        return []
    with est_file.open(encoding="utf-8-sig") as f:
        est = {r["case"]: r for r in csv.DictReader(f)}
    saved = []
    for key, label in (("cl", "Cl"), ("l/d", "L/D")):
        est_key = "cl_est" if key == "cl" else "ld_est"
        pairs = [(float(est[r["case"]][est_key]), r[key], r["case"]) for r in rows
                 if has_result(r) and isinstance(r.get(key), float) and math.isfinite(r[key])
                 and est.get(r["case"], {}).get(est_key) not in (None, "")]
        name = "screening_vs_cfd_cl.png" if key == "cl" else "screening_vs_cfd_ld.png"
        path = plot_screening_vs_cfd(pairs, out_dir / "plots" / name, label)
        if path:
            saved.append(path)
    return saved
