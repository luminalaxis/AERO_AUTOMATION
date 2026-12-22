"""규칙 기반 해석 보고서 (aero-auto report): 끝난 케이스 하나 → report.html (+ report.pdf).

AI를 쓰지 않는다. 지표(metrics.py) → 규칙(rules.py) → 정해진 문장. 결론은 담당자가 review.toml에 쓴다.
"""

from __future__ import annotations

import base64
import html
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

from .baseline import Comparison, compare_cases, load_gci
from .casedata import load_case_data
from .cases import Case
from .config import ConfigError, ProjectConfig
from .convergence import coefficient_history
from .geometry import build_geometry
from .meshing import INFO_FILE, OQ_VERSION
from .metrics import case_metrics
from .results import parse_report_file, summarize_case
from .rules import CLEAR, FOUND, NOT_APPLICABLE, UNKNOWN, Finding, apply_rules, check_reliability
from .runner import IS_WINDOWS, PARAMS_NAME, read_status

REPORT_HTML, REPORT_PDF, REVIEW_FILE = "report.html", "report.pdf", "review.toml"
MAX_HIGHLIGHTS = 5
PDF_WAIT_SECONDS = 60
FLUENT_IMAGES = (("img_pressure.png", "압력계수 (Fluent)"), ("img_velocity.png", "속도 (Fluent)"),
                 ("img_slot_velocity.png", "갭 속도 (Fluent)"))
_REVIEW_TEMPLATE = '''# 담당자가 쓰는 파일입니다. 보고서를 다시 만들어도 바뀌지 않습니다.
conclusion = """
"""

# 자동 판정이 맞았는지 기록하면 임계값을 조정할 때 근거가 됩니다. 예: SEP_01_flap1 = "맞음"
[verdicts]
'''


def solved_mesh_info(case: Case) -> dict | None:
    """이 해석에 쓴 메쉬의 기록. 예전 정의로 잰 직교 품질은 실제보다 높으므로 뺀다."""
    path = case.dir / INFO_FILE
    if not path.is_file():
        return None
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("oq_version") != OQ_VERSION:
        info.pop("min_orthogonal_quality", None)
    return info


def analyze(cfg: ProjectConfig, case: Case, rules: dict) -> dict:
    """보고서와 비교에 필요한 모든 값을 모은다. 끝나지 않은 케이스는 ConfigError."""
    if read_status(case).get("state") != "done":
        raise ConfigError(f"{case.name}: 해석이 끝나지 않아 보고서를 만들 수 없습니다 (상태 {read_status(case).get('state')}).")
    if case.mesh is None:
        raise ConfigError("보고서에는 [mesh] 설정이 필요합니다 (날개 형상으로 x/c를 계산).")
    row = summarize_case(cfg, case)
    for key in ("chord", "velocity"):
        if not isinstance(row.get(key), (int, float)) or row[key] <= 0:
            raise ConfigError(f"{case.name}: 케이스 변수 {key}가 필요합니다 ([derived] 참고).")
    geom = build_geometry(case.mesh.geometry_params, cfg.root)
    mesh_info = solved_mesh_info(case)
    history = None
    for path in sorted({p for pattern in cfg.results.report_files for p in case.dir.glob(pattern)}):
        history = history or coefficient_history(*parse_report_file(path), row.get("flow_angle", row.get(cfg.results.x_param)),
                                                 bool(row.get("downforce")))
    data = load_case_data(case.dir, [el.name for el in geom.elements], geom.info.get("ground_y") is not None)
    metrics = case_metrics(data, row, geom, history, mesh_info, rules["limits"]["yplus_max"])
    reliability = check_reliability(metrics, rules)
    blocked = [f for f in reliability if f.blocks]
    params = case.dir / PARAMS_NAME
    saved = json.loads(params.read_text(encoding="utf-8")) if params.is_file() else {}
    return {"case": case, "row": row, "geom": geom, "mesh_info": mesh_info, "history": history, "data": data,
            "metrics": metrics, "reliability": reliability, "blocked": blocked,
            "flow": [] if blocked else apply_rules(metrics, rules), "base_hash": saved.get("base_case_sha1")}


def grade(result: dict) -> str:
    if result["blocked"]:
        return "사용 불가"
    if any(f.status in (FOUND, UNKNOWN) for f in result["reliability"]):
        return "주의"
    return "양호"


# ---------------------------------------------------------------- HTML

_CSS = """
body{font:15px/1.6 'Malgun Gothic','Apple SD Gothic Neo',sans-serif;color:#1c2430;max-width:980px;margin:24px auto;padding:0 20px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px;border-bottom:2px solid #1c2430;padding-bottom:4px}
h3{font-size:15px;margin:18px 0 6px}table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13.5px}
th,td{border-bottom:1px solid #d5dae1;padding:5px 8px;text-align:left;vertical-align:top}th{background:#f2f4f7}
.st{white-space:nowrap}th.n,td.n{text-align:right;font-variant-numeric:tabular-nums}.muted{color:#5c6675}.bad{color:#a61b1b;font-weight:700}
.warn{color:#8a5200;font-weight:700}.good{color:#176639;font-weight:700}.box{border:1px solid #d5dae1;padding:10px 14px;margin:8px 0}
img{max-width:100%}figure{margin:12px 0}figcaption{font-size:13px;color:#5c6675}.write{min-height:110px;white-space:pre-wrap}
@media print{body{margin:0;max-width:none;font-size:12px}h2{break-after:avoid}figure,.box,tr{break-inside:avoid}}
"""
_LEVEL_CLASS = {"실패": "bad", "연장 필요": "bad", "주의": "warn", "정보": "", "사용 불가": "bad", "양호": "good",
                "개선": "good", "악화": "bad"}


def _e(v) -> str:
    return html.escape(str(v))


def _num(v, spec: str = ".4g") -> str:
    if v is None or v == "" or isinstance(v, float) and not math.isfinite(v):
        return "없음"
    return format(v, spec) if isinstance(v, (int, float)) and not isinstance(v, bool) else _e(v)


def _tag(text: str) -> str:
    return f'<span class="st {_LEVEL_CLASS.get(text, "")}">{_e(text)}</span>'


def _table(head: list[str], rows: list[list[str]]) -> str:
    """칸은 이미 이스케이프된 HTML. 숫자 칸은 ("n", 값) 튜플로 준다."""
    def cell(c):
        return f'<td class="n">{c[1]}</td>' if isinstance(c, tuple) else f"<td>{c}</td>"
    return ("<table><tr>" + "".join(
        f'<th class="n">{_e(h)}</th>' if rows and isinstance(rows[0][i], tuple) else f"<th>{_e(h)}</th>" for i, h in enumerate(head)) + "</tr>"
            + "".join("<tr>" + "".join(cell(c) for c in r) + "</tr>" for r in rows) + "</table>")


def _figure(path: Path | None, caption: str) -> str:
    if path is None or not path.is_file():
        return f'<p class="muted">{_e(caption)}: 그림 없음</p>'
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img alt="{_e(caption)}" src="data:image/png;base64,{data}">'
            f"<figcaption>{_e(caption)}</figcaption></figure>")


def _status(f: Finding) -> str:
    return _tag(f.level) if f.status == FOUND else f'<span class="muted st">{_e(f.status)}</span>'


def _finding_box(f: Finding, verdicts: dict) -> str:
    extra = " <span class=muted>(임시값 기준)</span>" if f.provisional else ""
    verdict = f"<br>담당자 판정: {_e(verdicts[f.key])}" if f.key in verdicts else ""
    return (f'<div class="box">{_tag(f.level)} <b>{_e(f.title)}</b>{extra} <span class="muted">{_e(f.key)}</span>'
            f"<br>사실: {_e(f.text)}<br>의심 원인(후보): {_e(', '.join(f.candidates) or '없음')}"
            f"<br>확인할 그림: {_e(', '.join(f.check) or '없음')}{verdict}</div>")


def highlights(result: dict, comparison: Comparison | None) -> list[str]:
    """요약에 올릴 중요 발견 (최대 5개): 신뢰성 → 비교 → 유동 순."""
    out = [f"{f.title}: {f.text}" for f in result["reliability"] if f.status == FOUND]
    if comparison and not comparison.blocked:
        out += [f"기준안 대비 {q['name']} {q['delta']:+.1f} N/m ({q['verdict']})" for q in comparison.quantities]
        out += [comparison.warning] if comparison.warning else []
    out += [f.text for f in result["flow"] if f.status == FOUND]
    return out[:MAX_HIGHLIGHTS]


def _comparison_html(comparison: Comparison | None, baseline: str | None) -> str:
    if comparison is None:
        return '<p class="muted">비교하지 않음 (--baseline으로 기준 케이스 지정)</p>'
    head = f"<p>기준안: {_e(baseline)}</p>"
    if comparison.blocked:
        return head + '<p class="bad">비교 불가</p><ul>' + "".join(f"<li>{_e(b)}</li>" for b in comparison.blocked) + "</ul>"
    out = head + _table(["항목", "이번", "기준안", "차이 [N/m]", "유의성 기준", "판정"], [
        [_e(q["name"]), ("n", _num(q["new"], ".2f")), ("n", _num(q["base"], ".2f")), ("n", _num(q["delta"], "+.2f")),
         ("n", _num(q["limit"], ".2f")), _tag(q["verdict"]) + (f"<br><span class=muted>{_e(q['note'])}</span>" if q["note"] else "")]
        for q in comparison.quantities])
    out += _table(["요소", "힘 변화 [N/m]", "수정 여부"], [
        [_e(e["element"]), ("n", _num(e["delta_N"], "+.2f")), "수정함" if e["changed"] else "그대로"] for e in comparison.elements])
    for text in (comparison.warning, comparison.location):
        out += f"<p>{_e(text)}</p>" if text else ""
    return out


def _review(path: Path) -> dict:
    """담당자 파일. 없으면 빈 양식을 만들고, 있으면 절대 고치지 않는다."""
    if not path.exists():
        path.write_text(_REVIEW_TEMPLATE, encoding="utf-8")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: UTF-8로 저장해야 합니다") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: 형식 오류로 담당자 결론을 읽을 수 없습니다 ({exc})") from exc
    return {"conclusion": str(data.get("conclusion", "")).strip(), "verdicts": dict(data.get("verdicts", {}))}


def render_html(cfg: ProjectConfig, result: dict, rules: dict, figures: dict[str, Path], review: dict,
                comparison: Comparison | None = None, baseline: str | None = None) -> str:
    case, row, m = result["case"], result["row"], result["metrics"]
    info = result["mesh_info"] or {}
    lift = "다운포스" if row.get("downforce") else "양력"
    lift_n = row.get("downforce_N_per_m", row.get("lift_N_per_m"))
    notes = highlights(result, comparison)
    ground = f"{_num(row.get('ground_clearance'))} mm" if m["case"]["has_ground"] else "없음 (자유류)"
    p: list[str] = [f"<h1>{_e(cfg.name)}: {_e(case.name)}</h1>",
                    f'<p class="muted">형상 {_e(case.mesh.name)}. 자동 판정이며 AI를 쓰지 않습니다.</p>']

    p.append("<h2>1. 요약</h2>")
    p.append(f"<p>신뢰성: {_tag(grade(result))}</p>")
    p.append(_table(["속도 [m/s]", "받음각 [°]", "지상고", f"{lift} [N/m]", "항력 [N/m]", "Cl", "Cd", "L/D"], [[
        ("n", _num(row.get("velocity"))), ("n", _num(row.get(cfg.results.x_param))), _e(ground), ("n", _num(lift_n, ".2f")),
        ("n", _num(row.get("drag_N_per_m"), ".2f")), ("n", _num(row.get("cl"))), ("n", _num(row.get("cd"))),
        ("n", _num(row.get("l/d")))]]))
    p.append("<h3>중요 발견</h3>" + ("<ul>" + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul>" if notes
                                 else "<p>규칙에 걸린 항목 없음</p>"))

    p.append("<h2>2. 해석 설정</h2>")
    p.append(_table(["항목", "값"], [[_e(k), _e(v)] for k, v in (
        ("난류 모델", row.get("turbulence_model", "기록 없음")), ("베이스 케이스", row.get("base_case", "기록 없음")),
        ("베이스 케이스 해시", result["base_hash"] or "기록 없음"), ("레이놀즈수", _num(row.get("reynolds"), ",.0f")),
        ("기준 길이 [m]", _num(row.get("chord"))), ("해석 영역 경계", ", ".join(info.get("zones", {})) or "기록 없음"))]))

    p.append("<h2>3. 메쉬</h2>")
    oq = info.get("min_orthogonal_quality")
    p.append(_table(["셀 수", "최소 직교 품질", "0.1 기준", "첫 셀 높이 [m]", "메쉬 시도"], [[
        ("n", _num(info.get("cells"), ",")), ("n", _num(oq, ".3f")), "기록 없음" if oq is None else "통과" if oq >= 0.1 else _tag("실패"),
        ("n", _num(info.get("first_cell_height_m"))), ("n", _num(info.get("attempts")))]]))
    if info.get("worst_cells"):
        p.append("<h3>품질이 가장 낮은 셀</h3>" + _table(["x [m]", "y [m]", "직교 품질", "가까운 요소"], [
            [("n", _num(c["x"], ".5f")), ("n", _num(c["y"], ".5f")), ("n", _num(c["oq"], ".3f")), _e(c.get("near", ""))]
            for c in info["worst_cells"]]))
    p.append(_figure(figures.get("cells"), "품질이 가장 낮은 셀의 위치"))
    p.append(_figure(figures.get("yplus"), "표면 y+ 분포"))

    p.append("<h2>4. 수렴과 신뢰성</h2>")
    p.append(_table(["검사", "결과", "내용"], [[_e(f.title), _status(f), _e(f.text)] for f in result["reliability"]]))
    p.append(_table(["반복", "수렴 상태", "평균 구간", "Cl 표준편차", "Cd 표준편차", "연속식 잔차"], [[
        ("n", _num(m["case"]["iters"])), _e(row.get("conv_state", "")), ("n", _num(row.get("avg_iters"))),
        ("n", _num(row.get("conv_cl_std"), ".2e")), ("n", _num(row.get("conv_cd_std"), ".2e")),
        ("n", _num(row.get("res_continuity"), ".2e"))]]))
    p.append(_figure(figures.get("history"), "힘 이력"))

    p.append("<h2>5. 힘</h2>")
    p.append(_table(["요소", f"{lift} [N/m]", "비율", "압력항력 [N/m]", "마찰항력 [N/m]"], [
        [_e(n), ("n", _num(e["load_N"], ".2f")), ("n", _num(e["load_share"], ".0%")), ("n", _num(e["drag_p_N"], ".2f")),
         ("n", _num(e["drag_v_N"], ".2f"))] for n, e in m["elements"].items()]))
    p.append('<p class="muted">폭 1 m당 값. 요소별 힘은 평균 구간의 값(기록이 없으면 마지막 반복), 항력 구성은 마지막 반복의 값입니다. 압력항력이 음수면 앞으로 당기는 힘(앞전 흡입)입니다.</p>')

    p.append("<h2>6. 유동 분석</h2>")
    if result["blocked"]:
        p.append('<p class="bad">신뢰성 검사를 통과하지 못해 유동 분석과 기준안 비교를 하지 않았습니다.</p><ul>'
                 + "".join(f"<li>{_e(f.title)} ({_e(f.level)}): {_e(f.text)}</li>" for f in result["blocked"]) + "</ul>")
    else:
        found = [f for f in result["flow"] if f.status == FOUND]
        p += [_finding_box(f, review["verdicts"]) for f in found] or ["<p>규칙에 걸린 현상 없음</p>"]
        unknown = [f for f in result["flow"] if f.status == UNKNOWN]
        if unknown:
            p.append("<h3>판정하지 못한 항목</h3><ul>" + "".join(
                f"<li>{_e(f.title)}{_e(' (' + f.element + ')' if f.element else '')}: {_e(f.text)}</li>" for f in unknown) + "</ul>")
        p.append(_figure(figures.get("surface"), "요소별 Cp와 벽면 전단응력 (음수 = 역류)"))
        p.append(_figure(figures.get("sections"), "후류 전압과 갭 속도 단면"))
    p += [_figure(case.dir / name, caption) for name, caption in FLUENT_IMAGES]

    p.append("<h2>7. 기준안 비교</h2>")
    p.append('<p class="bad">신뢰성 검사 때문에 비교하지 않음</p>' if result["blocked"] else _comparison_html(comparison, baseline))

    p.append("<h2>8. 한계와 담당자 결론</h2>")
    limits = ["의심 원인은 후보일 뿐이며 자동으로 확정하지 않습니다.", "'임시값' 규칙의 임계값은 아직 해석 결과로 조정하지 않았습니다."]
    if row.get("turbulence_model") == "kw-sst":
        limits.append("완전 난류로 계산해 층류 박리 버블은 결과에 나타나지 않습니다.")
    limits += [f"내보낸 데이터 문제: {x}" for x in result["data"].problems]
    p.append("<ul>" + "".join(f"<li>{_e(x)}</li>" for x in limits) + "</ul>")
    p.append(f'<h3>담당자 결론</h3><div class="box write">{_e(review["conclusion"]) or f"<span class=muted>{REVIEW_FILE}의 conclusion에 작성</span>"}</div>')

    p.append("<h2>9. 부록</h2><h3>적용한 규칙과 임계값</h3>")
    status = {}
    for f in [*result["reliability"], *result["flow"]]:
        status.setdefault(f.rule, []).append(f"{f.element + ': ' if f.element else ''}{f.status}")
    p.append(_table(["규칙", "조건", "수준", "결과"], [
        [_e(r["id"]) + ("<br><span class=muted>임시값</span>" if r.get("provisional") else ""), f"<code>{_e(r['when'])}</code>",
         _e(r["level"]), _e(", ".join(status.get(r["id"], ["실행 안 함"])))] for r in [*rules["reliability"], *rules["flow"]]]))
    p.append(f"<p>y+ 상한: {_num(rules['limits']['yplus_max'])}</p><h3>케이스 변수</h3>")
    p.append(_table(["변수", "값"], [[_e(k), _e(v)] for k, v in sorted(case.params.items())]))
    p.append(f"<h3>파일</h3><p>케이스: {_e(case.dir)}<br>메쉬: {_e(case.mesh.dir)}</p>")
    return (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{_e(case.name)} 해석 보고서</title>'
            f"<style>{_CSS}</style></head><body>" + "\n".join(p) + "</body></html>")


# ---------------------------------------------------------------- PDF

def find_browser() -> str | None:
    """PDF 인쇄에 쓸 브라우저 (Edge 또는 Chrome)."""
    for root in filter(None, (os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"))):
        for sub in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            if (path := Path(root, sub)).is_file():
                return str(path)
    return next((p for n in ("msedge", "microsoft-edge", "google-chrome", "chromium") if (p := shutil.which(n))), None)


def _pdf_complete(path: Path) -> bool:
    try:
        return b"%%EOF" in path.read_bytes()[-64:]
    except OSError:  # 아직 없거나 쓰는 중
        return False


def write_pdf(html_path: Path, pdf_path: Path) -> str | None:
    """HTML을 PDF로 인쇄한다. 실패하면 이유를 돌려준다 (HTML은 그대로 남음)."""
    browser = find_browser()
    if browser is None:
        return "Edge나 Chrome을 찾지 못했습니다. report.html을 열어 직접 PDF로 인쇄하세요."
    # 쓰고 있는 브라우저 창과 섞이지 않도록 임시 프로필을 쓴다
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        try:
            subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                            f"--print-to-pdf={pdf_path}", html_path.as_uri()], capture_output=True, timeout=90,
                           creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0)
            # Windows의 Edge는 실행 파일이 바로 끝나고 뒤에서 인쇄하므로, 파일이 완성될 때까지 기다린다
            deadline = time.monotonic() + PDF_WAIT_SECONDS
            while time.monotonic() < deadline and not _pdf_complete(pdf_path):
                time.sleep(0.3)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"PDF 인쇄 실패 ({type(exc).__name__}). report.html을 열어 직접 인쇄하세요."
    return None if _pdf_complete(pdf_path) else "PDF가 만들어지지 않았습니다. report.html을 열어 직접 인쇄하세요."


def create_report(cfg: ProjectConfig, case: Case, rules: dict, baseline: dict | None = None, pdf: bool = False) -> dict:
    """보고서 하나. baseline은 기준 케이스의 analyze() 결과. 반환: html, pdf, result, comparison, pdf_error."""
    from .plots import plot_report

    result = analyze(cfg, case, rules)
    comparison = None
    if baseline is not None and not result["blocked"]:
        if baseline["blocked"]:
            comparison = Comparison(blocked=[f"기준안의 신뢰성 검사 미통과: {f.title}" for f in baseline["blocked"]])
        else:
            gci = load_gci([d / "mesh_study" / "gci.csv" for d in (cfg.output_dir, cfg.root / "runs_mesh")])
            comparison = compare_cases(result, baseline, gci)
    review = _review(case.dir / REVIEW_FILE)
    figures = plot_report(result, case.dir / "report_figures", rules["limits"]["yplus_max"])
    path = case.dir / REPORT_HTML
    (case.dir / REPORT_PDF).unlink(missing_ok=True)  # 새 HTML 옆에 예전 PDF가 남지 않게
    path.write_text(render_html(cfg, result, rules, figures, review, comparison,
                                baseline["case"].name if baseline else None), encoding="utf-8")
    error = write_pdf(path, case.dir / REPORT_PDF) if pdf else None
    return {"html": path, "pdf": case.dir / REPORT_PDF if pdf and error is None else None, "pdf_error": error,
            "result": result, "comparison": comparison}
