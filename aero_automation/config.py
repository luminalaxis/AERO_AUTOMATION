"""프로젝트 설정(project.toml) 로딩."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ERROR_PATTERNS = [
    "Error:",
    "Divergence detected",
    "floating point exception",
]


class ConfigError(ValueError):
    pass


_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\s]+')


def safe_name(text: str) -> str:
    """파일/폴더 이름으로 쓸 수 없는 문자를 _로 바꾼다."""
    return _UNSAFE_CHARS.sub("_", text).strip("._") or "case"


def sweep_range(spec: dict, what: str) -> list:
    """범위 표기 {start, stop, step}을 값 목록으로 (stop 포함). 예: aoa = {start = 0, stop = 20, step = 1}"""
    try:
        start, stop, step = (spec[k] for k in ("start", "stop", "step"))
    except KeyError as exc:
        raise ConfigError(f"{what}: 범위 표기에는 start, stop, step이 모두 필요합니다.") from exc
    if not step > 0 or stop < start or set(spec) - {"start", "stop", "step"}:
        raise ConfigError(f"{what}: 범위 표기가 잘못됐습니다 ({spec}). step > 0, stop >= start.")
    n = int(round((stop - start) / step + 1e-9)) + 1
    values = [round(start + i * step, 9) for i in range(n)]
    return [int(v) if float(v).is_integer() and all(isinstance(x, int) for x in (start, step)) else v
            for v in values]


@dataclass
class SolverConfig:
    kind: str = "fluent"  # "fluent" 또는 "custom"
    executable: str | None = None  # 비우면 AWP_ROOTxxx 환경변수로 자동 탐색
    mode: str = "3ddp"  # Fluent: 2d, 2ddp, 3d, 3ddp
    device: str = "cpu"  # "cpu" 또는 "gpu" (명령의 --device가 우선). gpu는 2D 단면을 한 셀 두께 3D로 바꿔 푼다
    gpu_mode: str = "3ddp"  # device = "gpu"일 때: 3ddp(배정밀도) 또는 3d(단정밀도, 메모리를 덜 씀)
    processes: int = 4
    gui: bool = False
    graphics: bool = False  # Fluent 이미지 저장 시 true (Windows: -hidden, Linux: -gu -driver null)
    extra_args: list[str] = field(default_factory=list)
    command: list[str] | None = None  # kind="custom"일 때 명령어 템플릿
    timeout_minutes: float | None = None


@dataclass
class ResultsConfig:
    report_files: list[str] = field(default_factory=lambda: ["*.out"])
    average_last: int = 1  # 마지막 N개 반복의 평균을 결과값으로 사용
    average_last_oscillating: int | None = None  # 진동(oscillating) 판정 케이스만 마지막 N개 평균 (비우면 average_last)
    error_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_ERROR_PATTERNS))
    summary_file: str = "summary.csv"
    x_param: str = "aoa"  # 그래프 x축 / 받음각 변수 이름
    wind_axes: bool = True  # cx, cy 리포트를 받음각으로 회전해 cl, cd 계산
    # 형상 순위 기준: max_ld (최대 양항비), max_cl (최대 양력계수), max_force (최대 양력·다운포스 [N/m]).
    # 메인 코드가 형상마다 다르면 Cl은 짧은 코드가 유리하므로 max_force를 쓴다
    objective: str = "max_ld"
    split_by: list[str] = field(default_factory=list)  # 조건별로 나눠 순위/그래프/선별 (예: ["speed_kmh"])
    # 제한 조건: 넘는 케이스(받음각)는 최적값 후보에서 뺀다. max_cda_per_m = cd × chord [m] 상한 (속도와 무관, 변수 chord 필요)
    max_cda_per_m: float | None = None
    min_ld: float | None = None

    @property
    def has_limits(self) -> bool:
        return self.max_cda_per_m is not None or self.min_ld is not None

    def limit_ratio(self, cd, ld, chord) -> float:
        """1 = 제한 만족, 1 미만 = 벗어난 정도 (제한값 대비 비율, 값이 없거나 비정상이면 0)."""
        def finite(v):
            return isinstance(v, (int, float)) and math.isfinite(v)

        ratio = 1.0
        if self.max_cda_per_m is not None:
            if not finite(chord):
                raise ConfigError("[results] max_cda_per_m에는 케이스 변수 chord [m]가 필요합니다 ([derived] 참고).")
            if not finite(cd):
                return 0.0
            if cd * chord > self.max_cda_per_m:
                ratio = self.max_cda_per_m / (cd * chord)
        if self.min_ld is not None:
            ratio = min(ratio, max(ld, 0.0) / self.min_ld if finite(ld) else 0.0)
        return ratio


OBJECTIVES = {"max_ld": "ld_max", "max_cl": "cl_max", "max_force": "force_max"}  # 기준 → 순위표의 열


@dataclass
class ProjectConfig:
    path: Path
    name: str
    template: Path
    output_dir: Path
    case_name: str
    group: str | None
    cases_csv: Path | None
    sweep: dict[str, list]
    case_sets: list[dict]  # [[cases.set]]: 세트별 label/constants/sweep/name/group (없으면 단일 세트)
    constants: dict
    derived: dict[str, str]
    max_parallel: int
    mesh: dict | None
    screening: dict | None
    solver: SolverConfig
    results: ResultsConfig
    convergence: dict | None = None  # [convergence] 수렴 판정 기준 (convergence.py)
    ml: dict | None = None           # [ml] 데이터셋 분할·학습 설정 (dataset.py, learn.py)
    refine: dict | None = None       # [refine] 지역 탐색 설정
    verify: dict | None = None       # [verify] 상위 형상 검증 설정

    @property
    def root(self) -> Path:
        return self.path.parent


def load_config(path: str | Path) -> ProjectConfig:
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"설정 파일을 찾을 수 없습니다: {path}")
    with path.open("rb") as f:
        data = tomllib.load(f)

    root = path.parent
    project = data.get("project", {})
    cases = data.get("cases", {})

    if "template" not in project:
        raise ConfigError("[project] template (저널 템플릿 경로)을 지정해야 합니다.")

    solver = SolverConfig(**data.get("solver", {}))
    if solver.kind not in ("fluent", "custom"):
        raise ConfigError(f"[solver] kind는 'fluent' 또는 'custom'이어야 합니다: {solver.kind!r}")
    if solver.device not in ("cpu", "gpu"):
        raise ConfigError(f"[solver] device는 'cpu' 또는 'gpu'여야 합니다: {solver.device!r}")
    if solver.kind == "custom" and not solver.command:
        raise ConfigError("[solver] kind='custom'이면 command를 지정해야 합니다.")

    results = ResultsConfig(**data.get("results", {}))
    if results.objective not in OBJECTIVES:
        raise ConfigError(f"[results] objective는 {', '.join(OBJECTIVES)} 중 하나여야 합니다: {results.objective!r}")

    for key in ("max_cda_per_m", "min_ld"):
        v = getattr(results, key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < math.inf):
            raise ConfigError(f"[results] {key}는 0보다 큰 숫자여야 합니다: {v!r}")

    cases_csv = cases.get("csv")
    sweep = cases.get("sweep", {})
    case_sets = cases.get("set", [])
    if not cases_csv and not sweep and not case_sets:
        raise ConfigError("[cases] csv, [cases.sweep], [[cases.set]] 중 하나는 지정해야 합니다.")
    for where, sw in [("[cases.sweep]", sweep)] + [
        (f"[[cases.set]] {s.get('label', i + 1)}", s.get("sweep", {})) for i, s in enumerate(case_sets)
    ]:
        for key, values in sw.items():
            if isinstance(values, dict):
                values = sw[key] = sweep_range(values, f"{where} sweep의 {key}")
            if not isinstance(values, list) or not values:
                raise ConfigError(f"{where} sweep의 {key}는 값 목록이어야 합니다.")
    for i, s in enumerate(case_sets):
        unknown = set(s) - {"label", "constants", "sweep", "name", "group"}
        if unknown:
            raise ConfigError(f"[[cases.set]] {i + 1}번째에 알 수 없는 항목: {', '.join(sorted(unknown))}")

    return ProjectConfig(
        path=path,
        name=project.get("name", root.name),
        template=(root / project["template"]).resolve(),
        output_dir=(root / project.get("output_dir", "runs")).resolve(),
        case_name=cases.get("name", ""),
        group=cases.get("group"),
        cases_csv=(root / cases_csv).resolve() if cases_csv else None,
        sweep=sweep,
        case_sets=case_sets,
        constants=data.get("constants", {}),
        derived=data.get("derived", {}),
        max_parallel=int(project.get("max_parallel", 1)),
        mesh=data.get("mesh"),
        screening=data.get("screening"),
        solver=solver,
        results=results,
        convergence=data.get("convergence"),
        ml=data.get("ml"),
        refine=data.get("refine"),
        verify=data.get("verify"),
    )
