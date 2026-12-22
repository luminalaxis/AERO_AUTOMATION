"""끝난 케이스를 저장된 .cas.h5/.dat.h5에서 이어서 처리: 계산 연장(extend), 분석 데이터만 다시 내보내기(export).

케이스 폴더 안의 _resume/ 에서 실행하고 성공했을 때만 결과를 옮기므로, 실패해도 원래 결과는 그대로다.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from .casedata import EXPORT_FILES, EXPORT_JOURNAL
from .cases import Case
from .config import ConfigError, ProjectConfig
from .meshing import MIN_OQ
from .report import solved_mesh_info
from .results import parse_report_file
from .runner import (IS_WINDOWS, JOURNAL_NAME, LOG_NAME, TRANSCRIPT_NAME, _kill_tree, _posix, _scan_errors,
                     _write_status, build_command, read_status, write_export_journal)

WORK_DIR = "_resume"


def _saved_case(case: Case) -> Path:
    for path in sorted(case.dir.glob("*.cas.h5")):
        if path.with_name(path.name.replace(".cas.h5", ".dat.h5")).is_file():
            return path
    raise ConfigError(f"{case.name}: 이어서 처리할 .cas.h5/.dat.h5가 없습니다 (저널의 write-case-data 확인).")


def resume_journal(saved: Path, original: str, iterations: int) -> str:
    """원래 저널(run.jou)의 리포트 파일 설정과 저장 이후 부분(내보내기, 이미지)을 그대로 쓴다."""
    lines = original.splitlines()
    out = [f'/file/start-transcript "{TRANSCRIPT_NAME}"', "/file/set-batch-options no yes yes no",
           f'/file/read-case-data "{_posix(saved)}"']
    if iterations:
        save = next((i for i, ln in enumerate(lines) if ln.startswith("/file/write-case-data")), None)
        if save is None:
            raise ConfigError("원래 저널에 /file/write-case-data가 없어 계산을 연장할 수 없습니다.")
        out += [ln for ln in lines if ln.startswith("/solve/report-files/")]
        out += [f"/solve/iterate {iterations}", *lines[save:]]
        if not any(EXPORT_JOURNAL in ln for ln in lines):
            stop = next((i for i, ln in enumerate(out) if ln.startswith(("/file/stop-transcript", "/exit"))), len(out))
            out.insert(stop, f'/file/read-journal "{EXPORT_JOURNAL}"')
    else:
        out += [f'/file/read-journal "{EXPORT_JOURNAL}"', "/file/stop-transcript", "/exit yes"]
    return "\n".join(out) + "\n"


def merge_history(old: Path, new: Path, target: Path) -> None:
    """이전 힘 이력 뒤에 새 이력을 붙인다. 새 반복 번호가 1부터 다시 시작하면 이어지게 고친다."""
    headers, rows = parse_report_file(old)
    new_headers, new_rows = parse_report_file(new)
    if new_headers != headers or not new_rows:
        raise ConfigError(f"{new.name}: 연장한 힘 이력이 비었거나 열이 이전과 다릅니다.")
    offset = max(0.0, rows[-1][0] + 1 - new_rows[0][0]) if rows else 0.0
    text = old.read_text(encoding="utf-8", errors="replace").rstrip("\n")
    lines = [" ".join([f"{r[0] + offset:.0f}", *(repr(v) for v in r[1:])]) for r in new_rows]
    target.write_text("\n".join([text, *lines]) + "\n", encoding="utf-8")


def resume_case(cfg: ProjectConfig, case: Case, iterations: int = 0) -> None:
    """iterations > 0이면 그만큼 더 계산하고, 0이면 분석 데이터만 다시 내보낸다. 실패하면 ConfigError."""
    status = read_status(case)
    if status.get("state") != "done":
        raise ConfigError(f"{case.name}: 끝난 케이스만 이어서 처리할 수 있습니다 (상태 {status.get('state')}).")
    if case.mesh is None:
        raise ConfigError("분석 데이터 내보내기에는 [mesh] 설정이 필요합니다.")
    if iterations:
        oq = (solved_mesh_info(case) or {}).get("min_orthogonal_quality")
        if oq is None or oq < MIN_OQ:
            raise ConfigError(f"{case.name}: 해석에 쓴 메쉬의 직교 품질이 {'기록에 없어' if oq is None else f'{oq:.3f}이라'} "
                              f"연장하지 않습니다 (기준 {MIN_OQ}). run --force로 다시 해석하세요.")
    saved = _saved_case(case)
    work = case.dir / WORK_DIR
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    original = (case.dir / JOURNAL_NAME).read_text(encoding="utf-8")
    (work / JOURNAL_NAME).write_text(resume_journal(saved, original, iterations), encoding="utf-8")
    os.replace(write_export_journal(cfg, case), work / EXPORT_JOURNAL)
    start = time.monotonic()
    with (work / LOG_NAME).open("w", encoding="utf-8", errors="replace") as f:
        proc = subprocess.Popen(build_command(cfg, case), cwd=work, stdout=f, stderr=subprocess.STDOUT,
                                **({} if IS_WINDOWS else {"start_new_session": True}))
        try:
            code = proc.wait(cfg.solver.timeout_minutes * 60 if cfg.solver.timeout_minutes else None)
        except subprocess.TimeoutExpired:
            raise ConfigError(f"{case.name}: 시간 초과 ({cfg.solver.timeout_minutes}분). 원래 결과는 그대로입니다.") from None
        finally:
            if proc.poll() is None:
                _kill_tree(proc)
    error = f"종료 코드 {code}" if code else _scan_errors([work / LOG_NAME, work / TRANSCRIPT_NAME], cfg.results.error_patterns)
    exported = [p for pattern in EXPORT_FILES for p in work.glob(pattern)]
    if error or not exported:
        raise ConfigError(f"{case.name}: 이어서 처리하지 못했습니다 ({error or '내보낸 파일 없음'}). "
                          f"원래 결과는 그대로이고 기록은 {work}에 있습니다.")
    moved = exported + [work / EXPORT_JOURNAL]
    if iterations:
        new_files = list(work.glob("*.cas.h5")) + list(work.glob("*.dat.h5"))
        reports = [p for pattern in cfg.results.report_files for p in work.glob(pattern)]
        if len(new_files) < 2 or not reports:
            raise ConfigError(f"{case.name}: 연장한 결과 파일이나 힘 이력이 없습니다. 원래 결과는 그대로입니다 ({work}).")
        for new in reports:
            if (case.dir / new.name).is_file():
                merge_history(case.dir / new.name, new, new)
        moved += [*new_files, *reports, *work.glob("*.png"), work / TRANSCRIPT_NAME]
    for path in moved:
        if path.is_file():
            os.replace(path, case.dir / path.name)
    if iterations:
        status["elapsed_sec"] = round((status.get("elapsed_sec") or 0) + time.monotonic() - start, 1)
        status["extended_iterations"] = status.get("extended_iterations", 0) + iterations
        _write_status(case, **status)
    shutil.rmtree(work, ignore_errors=True)
