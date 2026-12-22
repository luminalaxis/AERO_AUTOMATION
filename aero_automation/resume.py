"""끝난 케이스를 저장된 .cas.h5/.dat.h5에서 이어서 처리: 계산 연장(extend), 분석 데이터만 다시 내보내기(export).

케이스 폴더 안의 _resume/ 에서 실행하고 성공했을 때만 결과를 옮기므로, 실패해도 원래 결과는 그대로다.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from .casedata import EXPORT_JOURNAL
from .cases import Case
from .config import ConfigError, ProjectConfig
from .meshing import MIN_OQ
from .report import REPORT_HTML, REPORT_PDF, solved_mesh_info
from .results import parse_report_file
from .runner import (IS_WINDOWS, JOURNAL_NAME, LOG_NAME, PARAMS_NAME, STATUS_NAME, TRANSCRIPT_NAME, _kill_tree, _posix, _scan_errors,
                     build_command, read_status, write_export_journal)

WORK_DIR = "_resume"
BACKUP_DIR = "_resume_backup"
LOCK_NAME = "_resume.lock"
READ_EXPORT = f'/file/read-journal "{EXPORT_JOURNAL}"'  # 뒤에 빈 줄 필요: Fluent은 빈 줄까지 파일 이름으로 읽는다


def saved_device(case: Case) -> str:
    """이 케이스를 푼 장치. gpu면 저장된 결과가 3D라 3D로 열어야 한다 (예전 기록에는 없음 = cpu)."""
    path = case.dir / PARAMS_NAME
    return json.loads(path.read_text(encoding="utf-8")).get("device", "cpu") if path.is_file() else "cpu"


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
        kept = [ln for ln in lines if ln.startswith("/solve/report-files/")]
        if any(p in ln for p in (_posix(saved.parent), str(saved.parent)) for ln in [*kept, *lines[save:]] if ln[:1] != ";"):
            raise ConfigError("저널이 결과를 ${case_dir} 절대 경로로 저장해 원래 결과를 덮어쓸 수 있습니다. "
                              "파일 이름만 쓰도록 저널을 고치고 다시 해석하세요.")
        out += [*kept, f"/solve/iterate {iterations}", *lines[save:]]
        if not any(EXPORT_JOURNAL in ln for ln in lines):
            stop = next((i for i, ln in enumerate(out) if ln.startswith(("/file/stop-transcript", "/exit"))), len(out))
            out[stop:stop] = [READ_EXPORT, ""]
    else:
        out += [READ_EXPORT, "", "/file/stop-transcript", "/exit yes"]
    return "\n".join(out) + "\n"


def merge_history(old: Path, new: Path, target: Path) -> None:
    """이전 힘 이력 뒤에 새 이력을 붙인다. 새 반복 번호가 1부터 다시 시작하면 이어지게 고친다."""
    headers, rows = parse_report_file(old)
    new_headers, new_rows = parse_report_file(new)
    if new_headers != headers or len(new_rows) < 2:
        raise ConfigError(f"{new.name}: 연장한 힘 이력이 비었거나 열이 이전과 다릅니다.")
    if rows and new_rows[0] == rows[-1]:  # Fluent은 이어서 계산할 때 마지막 반복을 한 번 더 적는다
        new_rows = new_rows[1:]
    offset = max(0.0, rows[-1][0] + 1 - new_rows[0][0]) if rows else 0.0
    text = old.read_text(encoding="utf-8", errors="replace").rstrip("\n")
    lines = [" ".join([f"{r[0] + offset:.0f}", *(repr(v) for v in r[1:])]) for r in new_rows]
    target.write_text("\n".join([text, *lines]) + "\n", encoding="utf-8")


@contextmanager
def _case_lock(case: Case):
    """같은 케이스를 두 프로세스가 동시에 이어서 처리하지 못하게 한다 (프로세스가 죽으면 OS가 자동으로 푼다)."""
    with (case.dir / LOCK_NAME).open("a+") as f:
        try:
            if IS_WINDOWS:
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ConfigError(f"{case.name}: 이미 다른 extend/export가 처리하고 있습니다.") from None
        yield


def _restore(case: Case) -> None:
    """백업해 둔 원래 파일을 되돌린다 (옮기는 중 실패했거나 PC가 꺼진 경우)."""
    backup = case.dir / BACKUP_DIR
    if backup.is_dir():
        for path in backup.iterdir():
            os.replace(path, case.dir / path.name)
        backup.rmdir()


def _swap_in(case: Case, new_files: list[Path], obsolete: list[Path]) -> None:
    """새 파일을 케이스 폴더로 옮긴다. 도중에 실패하거나 중단되면 전부 원래대로 되돌린다."""
    backup = case.dir / BACKUP_DIR
    backup.mkdir()
    added = []
    try:
        for path in [*(case.dir / p.name for p in new_files), *obsolete]:
            if path.is_file():
                os.replace(path, backup / path.name)
        for path in new_files:
            os.replace(path, case.dir / path.name)
            added.append(case.dir / path.name)
        os.replace(backup, case.dir / f"{BACKUP_DIR}_done")  # 여기서 확정: 이후에는 되돌리지 않는다
    except BaseException as exc:
        for path in added:
            path.unlink(missing_ok=True)
        _restore(case)
        if isinstance(exc, OSError):
            raise ConfigError(f"{case.name}: 결과 파일을 바꾸지 못해 원래 결과로 되돌렸습니다 ({exc}). "
                              "파일을 연 프로그램을 닫고 다시 하세요.") from exc
        raise
    shutil.rmtree(case.dir / f"{BACKUP_DIR}_done", ignore_errors=True)


def resume_case(cfg: ProjectConfig, case: Case, iterations: int = 0) -> None:
    """iterations > 0이면 그만큼 더 계산하고, 0이면 분석 데이터만 다시 내보낸다. 실패하면 ConfigError."""
    if read_status(case).get("state") != "done":
        raise ConfigError(f"{case.name}: 끝난 케이스만 이어서 처리할 수 있습니다 (상태 {read_status(case).get('state')}).")
    if case.mesh is None:
        raise ConfigError("분석 데이터 내보내기에는 [mesh] 설정이 필요합니다.")
    with _case_lock(case):
        _restore(case)
        _resume(cfg, case, iterations)


def _resume(cfg: ProjectConfig, case: Case, iterations: int) -> None:
    status = read_status(case)
    extruded = saved_device(case) == "gpu"
    if cfg.solver.device == "gpu" and not extruded:
        raise ConfigError(f"{case.name}: CPU(2D)로 푼 케이스라 GPU로 이어서 처리할 수 없습니다. --device cpu 를 쓰세요.")
    if iterations:
        oq = (solved_mesh_info(case) or {}).get("min_orthogonal_quality")
        if oq is None or oq < MIN_OQ:
            raise ConfigError(f"{case.name}: 해석에 쓴 메쉬의 직교 품질이 {'기록에 없어' if oq is None else f'{oq:.3f}이라'} "
                              f"연장하지 않습니다 (기준 {MIN_OQ}). run --force로 다시 해석하세요.")
    saved = _saved_case(case)
    journal = resume_journal(saved, (case.dir / JOURNAL_NAME).read_text(encoding="utf-8"), iterations)
    work = case.dir / WORK_DIR
    for old in (work, case.dir / f"{BACKUP_DIR}_done"):
        shutil.rmtree(old, ignore_errors=True)
    work.mkdir(exist_ok=True)
    (work / JOURNAL_NAME).write_text(journal, encoding="utf-8")
    export = write_export_journal(cfg, case, work, extruded)
    start = time.monotonic()
    with (work / LOG_NAME).open("w", encoding="utf-8", errors="replace") as f:
        proc = subprocess.Popen(build_command(cfg, case, extruded), cwd=work, stdout=f, stderr=subprocess.STDOUT,
                                **({} if IS_WINDOWS else {"start_new_session": True}))
        try:
            code = proc.wait(cfg.solver.timeout_minutes * 60 if cfg.solver.timeout_minutes else None)
        except subprocess.TimeoutExpired:
            raise ConfigError(f"{case.name}: 시간 초과 ({cfg.solver.timeout_minutes}분). 원래 결과는 그대로입니다.") from None
        finally:
            if proc.poll() is None:
                _kill_tree(proc)
    names = re.findall(r'"([^"/]+\.(?:csv|txt))"', export.read_text(encoding="utf-8"))
    missing = [n for n in names if not (work / n).is_file()]
    error = f"종료 코드 {code}" if code else _scan_errors([work / LOG_NAME, work / TRANSCRIPT_NAME], cfg.results.error_patterns)
    if error or missing:
        raise ConfigError(f"{case.name}: 이어서 처리하지 못했습니다 ({error or '내보내지 못한 파일: ' + ', '.join(missing)}). "
                          f"원래 결과는 그대로이고 기록은 {work}에 있습니다.")
    moved = [export, *(work / n for n in names)]
    if iterations:
        new_files = [*work.glob("*.cas.h5"), *work.glob("*.dat.h5")]
        reports = sorted({p for pattern in cfg.results.report_files for p in work.glob(pattern)})
        old_reports = {p.name for pattern in cfg.results.report_files for p in case.dir.glob(pattern)}
        if len(new_files) < 2 or not reports or {p.name for p in reports} != old_reports:
            raise ConfigError(f"{case.name}: 연장한 결과 파일이나 힘 이력이 없습니다. 원래 결과는 그대로입니다 ({work}).")
        for new in reports:
            merge_history(case.dir / new.name, new, new)
        status["elapsed_sec"] = round((status.get("elapsed_sec") or 0) + time.monotonic() - start, 1)
        status["extended_iterations"] = status.get("extended_iterations", 0) + iterations
        (work / STATUS_NAME).write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        moved += [*new_files, *reports, *work.glob("*.png"), work / STATUS_NAME]
        moved += [p for p in [work / TRANSCRIPT_NAME] if p.is_file()]
    # 이전 데이터로 만든 보고서는 새 데이터와 맞지 않으므로 함께 치운다 (담당자의 review.toml은 그대로)
    _swap_in(case, moved, [case.dir / REPORT_HTML, case.dir / REPORT_PDF])
    shutil.rmtree(work, ignore_errors=True)
