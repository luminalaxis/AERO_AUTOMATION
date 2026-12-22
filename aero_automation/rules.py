"""규칙 엔진: 지표 → 판정과 정해진 문장. 같은 입력이면 항상 같은 결과가 나온다.

값이 없거나 NaN이면 "이상 없음"으로 넘기지 않고 "판정 안 함"으로 남긴다.
"""

from __future__ import annotations

import ast
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .config import ConfigError
from .expr import ExpressionError, evaluate
from .metrics import CASE_KEYS, ELEMENT_KEYS

DEFAULT_RULES = Path(__file__).with_name("rules_2d.toml")
FOUND, CLEAR, UNKNOWN, NOT_APPLICABLE = "발견", "이상 없음", "판정 안 함", "해당 없음"
BLOCKING = ("실패", "연장 필요")
LEVELS = (*BLOCKING, "주의", "정보")
_RULE_KEYS = {"id", "title", "scope", "applies", "when", "level", "fact", "candidates", "check", "missing", "provisional"}


@dataclass
class Finding:
    rule: str
    title: str
    status: str                 # FOUND / CLEAR / UNKNOWN / NOT_APPLICABLE
    level: str
    text: str = ""
    element: str | None = None
    candidates: list[str] = field(default_factory=list)
    check: list[str] = field(default_factory=list)
    provisional: bool = False

    @property
    def key(self) -> str:
        return f"{self.rule}_{self.element}" if self.element else self.rule

    @property
    def blocks(self) -> bool:
        return self.status == FOUND and self.level in BLOCKING


def _names(expression: str) -> set[str]:
    return {n.id for n in ast.walk(ast.parse(expression, mode="eval")) if isinstance(n, ast.Name)}


def load_rules(path: Path | None = None) -> dict:
    """규칙 파일을 읽고 모든 규칙을 미리 검사한다 (변수 이름 오타를 "판정 안 함"으로 숨기지 않게)."""
    path = path or DEFAULT_RULES
    try:
        rules = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"규칙 파일을 읽을 수 없습니다 ({path}): {exc}") from exc
    seen = set()
    for section in ("reliability", "flow"):
        for r in rules.setdefault(section, []):
            where = f"규칙 {r.get('id', '?')}"
            if missing := {"id", "title", "when", "level", "fact"} - set(r):
                raise ConfigError(f"{where}: 빠진 항목 {', '.join(sorted(missing))}")
            if unknown := set(r) - _RULE_KEYS:
                raise ConfigError(f"{where}: 알 수 없는 항목 {', '.join(sorted(unknown))}")
            if r["id"] in seen or r["level"] not in LEVELS:
                raise ConfigError(f"{where}: id가 겹치거나 level이 {', '.join(LEVELS)} 중 하나가 아닙니다.")
            seen.add(r["id"])
            element = r.get("scope") == "element"
            allowed = set(CASE_KEYS) | (set(ELEMENT_KEYS) | {"element"} if element else set())
            sample = {k: "x" if k in ("conv_state", "element", "drag_main_part") else 1.0 for k in allowed}
            try:
                for expression in (r["when"], r.get("applies", "1")):
                    if bad := _names(expression) - allowed:
                        raise ConfigError(f"{where}: 없는 변수 {', '.join(sorted(bad))}")
                    evaluate(expression, sample)
                for text in (r["fact"], r.get("missing", "")):
                    text.format(**sample)
            except (SyntaxError, KeyError, ValueError, TypeError, ExpressionError) as exc:
                raise exc if isinstance(exc, ConfigError) else ConfigError(f"{where}: 조건이나 문장이 잘못됨 ({exc})")
    rules.setdefault("limits", {}).setdefault("yplus_max", 2.0)
    return rules


def _absent(v) -> bool:
    return v is None or isinstance(v, float) and not math.isfinite(v)


def _apply(rule: dict, values: dict, element: str | None) -> Finding:
    out = Finding(rule["id"], rule["title"], CLEAR, rule["level"], element=element,
                  provisional=bool(rule.get("provisional")))
    if "applies" in rule and not evaluate(rule["applies"], values):
        out.status = NOT_APPLICABLE
        return out
    needed = sorted(k for k in _names(rule["when"]) if _absent(values.get(k)))
    if needed:
        out.status = UNKNOWN
        out.text = rule["missing"].format(**values) if "missing" in rule else f"데이터 없음 ({', '.join(needed)})"
        return out
    if evaluate(rule["when"], values):
        out.status = FOUND
        shown = {k: math.nan if v is None else v for k, v in values.items()}
        out.text = rule["fact"].format(**shown)
        out.candidates, out.check = list(rule.get("candidates", [])), list(rule.get("check", []))
    return out


def check_reliability(metrics: dict, rules: dict) -> list[Finding]:
    return [_apply(r, metrics["case"], None) for r in rules["reliability"]]


def apply_rules(metrics: dict, rules: dict) -> list[Finding]:
    """유동 규칙. 걸린 것 먼저, 그 안에서는 심각도 순 (같으면 규칙 파일 순서)."""
    out = []
    for r in rules["flow"]:
        if r.get("scope") == "element":
            out += [_apply(r, {**metrics["case"], **m, "element": n}, n) for n, m in metrics["elements"].items()]
        else:
            out.append(_apply(r, metrics["case"], None))
    return sorted(out, key=lambda f: (f.status != FOUND, LEVELS.index(f.level)))
