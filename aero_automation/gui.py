"""설정 편집·실행 GUI (aero-auto gui). tkinter(표준 라이브러리)만 사용.

조합(2el/3el 세트, 요소별 에어포일·코드·각도·갭·오버랩), 조건(지상고/리어윙, 받음각 범위, 속도),
해석 전 제외 규칙을 편집해 project.toml에 저장하고, CLI 명령(plan, screen, mesh, check, run, refine-gap,
collect)을 하위 프로세스로 실행해 출력을 보여준다. 계산 로직은 CLI와 같은 코드를 쓴다.
저장할 때 project.toml의 주석은 사라지므로 덮어쓰기 전에 project.toml.bak으로 백업한다.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path

ELEMENTS = {"main": ("airfoil", "chord"), "flap1": ("airfoil", "chord", "deflection", "gap", "overlap"),
            "flap2": ("airfoil", "chord", "deflection", "gap", "overlap")}
FIELD_LABELS = {"airfoil": "에어포일", "chord": "코드 [mm]", "deflection": "각도 [deg]",
                "gap": "갭 [mm]", "overlap": "오버랩 [mm]"}
NAME_PREFIX = {"main_airfoil": "", "main_chord": "c", "airfoil": "f", "chord": "c", "deflection": "d",
               "gap": "g", "overlap": "o", "ground_clearance": "h", "speed_kmh": "v", "aoa": "a"}
COMMANDS = ["plan --dry-run", "optimize", "fetch-airfoils", "screen", "mesh", "check", "run --stage1 --priority",
            "narrow-aoa --keep 5", "run --priority", "collect", "refine-gap --dry-run", "refine-gap", "status"]


# ---------------------------------------------------------------- TOML 쓰기 / 값 변환 (GUI 없이도 쓰는 부분)

def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)  # JSON 문자열 이스케이프는 TOML 기본 문자열과 호환
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"TOML로 쓸 수 없는 값: {v!r}")


def _key(k: str) -> str:
    return k if k.replace("_", "").replace("-", "").isalnum() and k.isascii() else json.dumps(k)


def dump_toml(data: dict) -> str:
    """tomllib가 읽은 dict를 다시 TOML로 (주석은 없어짐). 표 안의 표는 [a.b], 표 배열은 [[a.b]]로 쓴다."""
    out: list[str] = []

    def table(d: dict, path: list[str]) -> None:
        scalars = {k: v for k, v in d.items() if not _is_table(v) and not _is_table_array(v)}
        if path and (scalars or not d):
            out.append(f"\n[{'.'.join(map(_key, path))}]")
        for k, v in scalars.items():
            out.append(f"{_key(k)} = {_toml_value(v)}")
        for k, v in d.items():
            if _is_table(v):
                table(v, path + [k])
            elif _is_table_array(v):
                for item in v:
                    out.append(f"\n[[{'.'.join(map(_key, path + [k]))}]]")
                    for ik, iv in item.items():
                        if not _is_table(iv):
                            out.append(f"{_key(ik)} = {_toml_value(iv)}")
                    for ik, iv in item.items():
                        if _is_table(iv):
                            out.append(f"\n[{'.'.join(map(_key, path + [k, ik]))}]")
                            for sk, sv in iv.items():
                                out.append(f"{_key(sk)} = {_toml_value(sv)}")

    table(data, [])
    return "\n".join(out).lstrip() + "\n"


def _is_table(v) -> bool:
    # sweep 범위 표기({start, stop, step})는 인라인 표로 쓴다
    return isinstance(v, dict) and set(v) != {"start", "stop", "step"}


def _is_table_array(v) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(x, dict) for x in v)


def parse_values(text: str) -> list:
    """'30, 40, 50' → [30, 40, 50]. 숫자가 아니면 문자열 ("4412"처럼 0으로 시작하는 NACA 코드 포함)."""
    from .cases import _coerce

    return [_coerce(t) for t in text.replace(";", ",").split(",") if t.strip()]


def format_values(v) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):  # 범위 표기
        return f"{v['start']}:{v['stop']}:{v['step']}"
    return ", ".join(str(x) for x in (v if isinstance(v, list) else [v]))


def set_value(s: dict, key: str, values: list) -> None:
    """세트에 값 넣기: 1개면 constants, 여러 개면 sweep, 없으면 둘 다에서 뺌."""
    s.setdefault("constants", {}).pop(key, None)
    s.setdefault("sweep", {}).pop(key, None)
    if len(values) == 1:
        s["constants"][key] = values[0]
    elif values:
        s["sweep"][key] = values


def lookup(data: dict, s: dict, key: str):
    """세트에서 보이는 값: 세트 sweep > 세트 constants > 공통 sweep > [constants]."""
    cases = data.get("cases", {})
    for src in (s.get("sweep", {}), s.get("constants", {}), cases.get("sweep", {}), data.get("constants", {})):
        if key in src:
            return src[key]
    return None


def name_pattern(data: dict, s: dict) -> str:
    """세트 이름 패턴: 값이 여러 개인 변수를 모두 넣어 케이스 이름이 겹치지 않게 한다."""
    parts = [s.get("label", "set")]
    for k in swept_keys(data, s):
        prefix = NAME_PREFIX.get(k, NAME_PREFIX.get(k.split("_", 1)[-1], k[:1]))
        parts.append(f"{prefix}{{{k}}}")
    return "_".join(parts)


def swept_keys(data: dict, s: dict) -> list[str]:
    own = set(s.get("sweep", {})) | set(s.get("constants", {}))
    return list(dict.fromkeys([k for k in data.get("cases", {}).get("sweep", {}) if k not in own]
                              + list(s.get("sweep", {}))))


def keeps_names(data: dict, s: dict) -> bool:
    """세트의 기존 이름 패턴에 값이 여러 개인 변수가 모두 들어 있으면 그대로 쓴다."""
    return bool(s.get("name")) and all(f"{{{k}}}" in s["name"] for k in swept_keys(data, s))


def new_set(n_flaps: int) -> dict:
    label = f"{n_flaps + 1}el"
    s = {"label": label, "constants": {"base_case": f"base_{label}.cas.h5",
                                       "base_case_free": f"base_{label}_free.cas.h5"}, "sweep": {}}
    defaults = {"airfoil": "4412", "chord": [80, 150], "deflection": [20, 30], "gap": [4, 8, 12], "overlap": 5}
    for i in range(1, n_flaps + 1):
        for f, v in defaults.items():
            set_value(s, f"flap{i}_{f}", v if isinstance(v, list) else [v])
    return s


# ---------------------------------------------------------------- GUI

def main(config: str = "project.toml") -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("AERO_AUTOMATION")
    root.geometry("1100x760")
    state = {"path": Path(config).resolve(), "data": {}, "set": None, "proc": None}
    log_q: queue.Queue = queue.Queue()

    # ---- 위쪽: 파일
    top = ttk.Frame(root, padding=6)
    top.pack(fill="x")
    path_var = tk.StringVar(value=str(state["path"]))
    ttk.Label(top, text="설정 파일").pack(side="left")
    ttk.Entry(top, textvariable=path_var, width=90).pack(side="left", padx=4, fill="x", expand=True)
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=6, pady=4)

    # ---- 탭 1: 조합
    t1 = ttk.Frame(nb, padding=8)
    nb.add(t1, text="조합 (세트·에어포일)")
    left = ttk.Frame(t1)
    left.pack(side="left", fill="y")
    set_list = tk.Listbox(left, width=14, height=10, exportselection=False)
    set_list.pack()
    ttk.Button(left, text="+ 2엘리먼트", command=lambda: add_set(1)).pack(fill="x", pady=2)
    ttk.Button(left, text="+ 3엘리먼트", command=lambda: add_set(2)).pack(fill="x", pady=2)
    ttk.Button(left, text="세트 삭제", command=lambda: del_set()).pack(fill="x", pady=2)
    ttk.Button(left, text="형상 미리보기", command=lambda: preview_geometry()).pack(fill="x", pady=(16, 2))
    form = ttk.Frame(t1, padding=(12, 0))
    form.pack(side="left", fill="both", expand=True)
    set_vars: dict[str, tk.StringVar] = {}
    hint = ("값은 쉼표로 구분 (여러 개면 스윕, 1개면 고정). 에어포일: NACA 4자리(예: 4412) 또는 좌표 파일(airfoils/s1223.dat).\n"
            "갭은 넓은 간격으로 넣고 CFD 후 실행 탭의 refine-gap으로 1위 갭 주변을 1 mm 간격으로 채웁니다.")
    ttk.Label(form, text=hint, foreground="#555").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
    r = 1
    for key, label in (("label", "세트 이름"), ("base_case", "베이스 케이스 (지면)"),
                       ("base_case_free", "베이스 케이스 (리어윙, 지면 없음)"),
                       ("ground_clearance", "지상고 [mm] (세트별, 비우면 조건 탭 값)")):
        ttk.Label(form, text=label).grid(row=r, column=0, sticky="w")
        set_vars[key] = tk.StringVar()
        ttk.Entry(form, textvariable=set_vars[key], width=60).grid(row=r, column=1, columnspan=2, sticky="we", pady=1)
        r += 1
    elem_rows: dict[str, list] = {}
    for el, flds in ELEMENTS.items():
        lf = ttk.LabelFrame(form, text={"main": "메인", "flap1": "플랩 1", "flap2": "플랩 2"}[el], padding=4)
        lf.grid(row=r, column=0, columnspan=4, sticky="we", pady=4)
        elem_rows[el] = [lf]
        for j, f in enumerate(flds):
            key = f"{el}_{f}"
            ttk.Label(lf, text=FIELD_LABELS[f], width=12).grid(row=j, column=0, sticky="w")
            set_vars[key] = tk.StringVar()
            ttk.Entry(lf, textvariable=set_vars[key], width=70).grid(row=j, column=1, sticky="we", pady=1)
            if f == "airfoil":
                ttk.Button(lf, text="파일 목록…", command=lambda k=key: pick_airfoils(k)).grid(row=j, column=2, padx=4)
        r += 1

    # ---- 탭 2: 조건
    t2 = ttk.Frame(nb, padding=8)
    nb.add(t2, text="조건 (지상고·받음각·속도)")
    cond_vars = {k: tk.StringVar() for k in ("ground_clearance", "aoa_start", "aoa_stop", "aoa_step",
                                              "speed_kmh", "max_cda_per_m", "min_ld", "objective")}
    rear = tk.BooleanVar()
    downforce = tk.BooleanVar(value=True)
    rows2 = [("지상고 [mm] (쉼표 구분)", "ground_clearance"), ("받음각 시작 [deg]", "aoa_start"),
             ("받음각 끝 [deg]", "aoa_stop"), ("받음각 간격 [deg]", "aoa_step"), ("속도 [km/h]", "speed_kmh"),
             ("항력 상한 Cd × 코드 [m] (비우면 없음)", "max_cda_per_m"), ("L/D 하한 (비우면 없음)", "min_ld")]
    for i, (label, key) in enumerate(rows2):
        ttk.Label(t2, text=label).grid(row=i, column=0, sticky="w", pady=2)
        ttk.Entry(t2, textvariable=cond_vars[key], width=40).grid(row=i, column=1, sticky="w")
    i = len(rows2)
    ttk.Checkbutton(t2, text="리어윙도 해석 (지면 없음, 자유류: 지상고 목록에 none 추가)", variable=rear).grid(
        row=i, column=0, columnspan=2, sticky="w", pady=4)
    ttk.Checkbutton(t2, text="다운포스 날개 (뒤집힌 날개)", variable=downforce).grid(row=i + 1, column=0, columnspan=2, sticky="w")
    ttk.Label(t2, text="순위 기준").grid(row=i + 2, column=0, sticky="w", pady=4)
    ttk.Combobox(t2, textvariable=cond_vars["objective"], values=["max_force", "max_cl", "max_ld"], width=10,
                 state="readonly").grid(row=i + 2, column=1, sticky="w")
    ttk.Label(t2, foreground="#555", justify="left", text=(
        "리어윙(지면 없음) 케이스는 세트의 '베이스 케이스 (리어윙)'을 씁니다: ground 경계 없이 inlet/outlet/top/bottom으로 만든 케이스.\n"
        "받음각마다 메쉬가 따로 생기므로 1° 간격이면 메쉬 수가 크게 늘어납니다.")).grid(
        row=i + 3, column=0, columnspan=2, sticky="w", pady=8)

    # ---- 탭 3: 제외 규칙
    t3 = ttk.Frame(nb, padding=8)
    nb.add(t3, text="해석 전 제외")
    ttk.Label(t3, justify="left", text=(
        "한 줄에 규칙 하나. 식이 참이면 그 케이스는 해석하지 않습니다 (케이스 변수 사용, and/or/비교 가능).\n"
        "예: flap2_deflection <= flap1_deflection      flap1_chord + flap2_chord > main_chord * 0.8\n"
        "규칙 외에도 갭/오버랩으로 플랩 위치를 못 잡는 조합, 요소끼리 겹치는 조합, 그 받음각에서 지면과 겹치는 조합은 자동으로 뺍니다.")).pack(anchor="w")
    rules = tk.Text(t3, height=8)
    rules.pack(fill="x", pady=4)
    mc_row = ttk.Frame(t3)
    mc_row.pack(anchor="w")
    min_clear = tk.StringVar()
    ttk.Label(mc_row, text="요소 간 최소 간격 [mm] (이보다 좁으면 제외, 0 = 끔)").pack(side="left")
    ttk.Entry(mc_row, textvariable=min_clear, width=8).pack(side="left", padx=4)
    ttk.Button(mc_row, text="미리보기 (저장 안 함)", command=lambda: preview_prefilter()).pack(side="left", padx=12)
    pre_out = tk.Text(t3, height=18)
    pre_out.pack(fill="both", expand=True, pady=4)

    # ---- 탭 4: 실행
    t4 = ttk.Frame(nb, padding=8)
    nb.add(t4, text="실행")
    run_row = ttk.Frame(t4)
    run_row.pack(fill="x")
    cmd_var = tk.StringVar(value=COMMANDS[0])
    ttk.Combobox(run_row, textvariable=cmd_var, values=COMMANDS, width=40).pack(side="left")
    device_var = tk.StringVar(value="cpu")
    ttk.Label(run_row, text="  해석 장치").pack(side="left")
    ttk.Combobox(run_row, textvariable=device_var, values=("cpu", "gpu"), width=5, state="readonly").pack(side="left")
    ttk.Button(run_row, text="실행", command=lambda: run_cmd()).pack(side="left", padx=4)
    ttk.Button(run_row, text="중지", command=lambda: stop_cmd()).pack(side="left")
    ttk.Label(run_row, text="  실행 전에 자동 저장합니다. 옵션은 직접 입력 가능 (예: run --priority -j 2)",
              foreground="#555").pack(side="left")
    log = tk.Text(t4, wrap="none", bg="#111", fg="#ddd", insertbackground="#ddd")
    log.pack(fill="both", expand=True, pady=4)

    bottom = ttk.Frame(root, padding=6)
    bottom.pack(fill="x")
    ttk.Button(bottom, text="다시 읽기", command=lambda: load()).pack(side="left")
    ttk.Button(bottom, text="저장", command=lambda: save()).pack(side="left", padx=4)
    ttk.Button(bottom, text="다른 파일 열기…", command=lambda: open_other()).pack(side="left")
    status = ttk.Label(bottom, text="")
    status.pack(side="left", padx=12)

    # ---- 동작
    def sets() -> list[dict]:
        return state["data"].setdefault("cases", {}).setdefault("set", [])

    def refresh_sets(select: int | None = None) -> None:
        set_list.delete(0, "end")
        for s in sets():
            set_list.insert("end", s.get("label", "?"))
        if sets():
            idx = min(select if select is not None else 0, len(sets()) - 1)
            set_list.selection_set(idx)
            show_set(idx)

    def show_set(idx: int) -> None:
        state["set"] = idx
        s, data = sets()[idx], state["data"]
        for key, var in set_vars.items():
            if key in ("label", "base_case", "base_case_free"):
                var.set(format_values(s.get(key) if key == "label" else s.get("constants", {}).get(key)))
            elif key == "ground_clearance":
                var.set(format_values(s.get("sweep", {}).get(key, s.get("constants", {}).get(key))))
            else:
                var.set(format_values(lookup(data, s, key)))
        n = sum(1 for i in (1, 2) if lookup(data, s, f"flap{i}_airfoil") not in (None, ""))
        for el, (lf, *_) in elem_rows.items():
            lf.grid() if el == "main" or int(el[-1]) <= n else lf.grid_remove()

    def store_set() -> None:
        idx = state["set"]
        if idx is None or idx >= len(sets()):
            return
        s, data = sets()[idx], state["data"]
        s["label"] = set_vars["label"].get().strip() or s.get("label", "set")
        for key in ("base_case", "base_case_free"):
            v = set_vars[key].get().strip()
            s.setdefault("constants", {}).pop(key, None)
            if v:
                s["constants"][key] = v
        set_value(s, "ground_clearance", parse_values(set_vars["ground_clearance"].get()))
        n = sum(1 for i in (1, 2) if lookup(data, s, f"flap{i}_airfoil") not in (None, ""))
        for el, flds in ELEMENTS.items():
            if el != "main" and int(el[-1]) > n:
                continue
            for f in flds:
                set_value(s, f"{el}_{f}", parse_values(set_vars[f"{el}_{f}"].get()))

    def collect_form() -> dict:
        """화면 값 → state['data'] (저장 전)."""
        store_set()
        data = state["data"]
        cases = data.setdefault("cases", {})
        common = cases.setdefault("sweep", {})
        gcs = parse_values(cond_vars["ground_clearance"].get()) + (["none"] if rear.get() else [])
        gcs = list(dict.fromkeys(gcs))
        if gcs:
            common["ground_clearance"] = gcs
        try:
            common["aoa"] = {k: parse_values(cond_vars[f"aoa_{k}"].get())[0] for k in ("start", "stop", "step")}
        except IndexError:
            raise ValueError("받음각 시작/끝/간격을 모두 입력하세요.") from None
        speeds = parse_values(cond_vars["speed_kmh"].get())
        if speeds:
            common["speed_kmh"] = speeds
        data.setdefault("constants", {})["downforce"] = downforce.get()
        data.setdefault("results", {})["objective"] = cond_vars["objective"].get() or "max_cl"
        for k in ("max_cda_per_m", "min_ld"):
            data["results"].pop(k, None)
            if text := cond_vars[k].get().strip():
                data["results"][k] = float(text)
        sc = data.setdefault("screening", {})
        sc["exclude"] = [ln.strip() for ln in rules.get("1.0", "end").splitlines() if ln.strip()]
        sc["min_clearance"] = float(min_clear.get() or 0)
        for s in sets():  # 받음각·속도는 조건 탭 값으로 통일 (지상고만 세트별로 덮어쓸 수 있음)
            for k in ("aoa", "speed_kmh"):
                s.get("sweep", {}).pop(k, None)
                s.get("constants", {}).pop(k, None)
            if not keeps_names(data, s):  # 기존 이름 패턴은 유지 (바꾸면 runs/의 결과와 이름이 어긋남)
                s["name"] = name_pattern(data, s)
        return data

    def load() -> None:
        state["path"] = Path(path_var.get()).resolve()
        try:
            state["data"] = tomllib.loads(state["path"].read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            messagebox.showerror("읽기 실패", str(exc))
            return
        data = state["data"]
        common = data.get("cases", {}).get("sweep", {})
        gc = [g for g in (common.get("ground_clearance") or []) if str(g).lower() not in ("none", "free")]
        rear.set(any(str(g).lower() in ("none", "free") for g in common.get("ground_clearance") or []))
        cond_vars["ground_clearance"].set(format_values(gc))
        aoa = common.get("aoa", [])
        if isinstance(aoa, dict):
            vals = (aoa["start"], aoa["stop"], aoa["step"])
        elif aoa:
            vals = (min(aoa), max(aoa), (sorted(aoa)[1] - sorted(aoa)[0]) if len(aoa) > 1 else 1)
        else:
            vals = (0, 20, 1)
        for k, v in zip(("start", "stop", "step"), vals):
            cond_vars[f"aoa_{k}"].set(str(v))
        cond_vars["speed_kmh"].set(format_values(common.get("speed_kmh")))
        downforce.set(bool(data.get("constants", {}).get("downforce", True)))
        cond_vars["objective"].set(data.get("results", {}).get("objective", "max_cl"))
        for k in ("max_cda_per_m", "min_ld"):
            cond_vars[k].set(format_values(data.get("results", {}).get(k)))
        sc = data.get("screening", {})
        rules.delete("1.0", "end")
        rules.insert("1.0", "\n".join(sc.get("exclude", [])))
        min_clear.set(str(sc.get("min_clearance", 0)))
        state["set"] = None
        refresh_sets()
        status.config(text=f"읽음: {state['path']}")

    def write(path: Path) -> None:
        text = dump_toml(collect_form())
        tomllib.loads(text)  # 쓴 결과가 다시 읽히는지 확인
        path.write_text(text, encoding="utf-8")

    def save() -> bool:
        path = Path(path_var.get()).resolve()
        try:
            if path.is_file():
                shutil.copy2(path, path.with_name(path.name + ".bak"))
            write(path)
            from .config import load_config
            load_config(path)
        except Exception as exc:  # noqa: BLE001 - 어떤 오류든 화면에 보여준다
            messagebox.showerror("저장 실패", str(exc))
            return False
        status.config(text=f"저장함: {path} (이전 파일: {path.name}.bak)")
        return True

    def preview_config():
        """화면 값으로 임시 설정 파일을 만들어 읽는다 (상대 경로가 맞도록 같은 폴더에)."""
        from .config import load_config

        path = Path(path_var.get()).resolve()
        tmp = path.with_name(".gui_preview.toml")
        write(tmp)
        try:
            return load_config(tmp)
        finally:
            tmp.unlink(missing_ok=True)

    def preview_prefilter() -> None:
        pre_out.delete("1.0", "end")
        pre_out.insert("end", "계산 중…\n")
        try:
            cfg = preview_config()
        except Exception as exc:  # noqa: BLE001
            pre_out.insert("end", f"오류: {exc}\n")
            return

        def work():
            from collections import Counter
            from .cases import build_cases
            from .screening import prefilter
            try:
                cases = build_cases(cfg)
                kept, pruned = prefilter(cfg, cases)
                lines = [f"전체 {len(cases)}개 → 해석 전 제외 {len(pruned)}개 → 남음 {len(kept)}개",
                         f"형상(메쉬) {len({c.mesh.name for c in kept if c.mesh})}개", "", "제외 이유 (상위 15):"]
                for reason, n in Counter(r.split(" (")[0][:120] for r in pruned.values()).most_common(15):
                    lines.append(f"  {n:>6}개  {reason}")
                for s in sorted({c.params.get('case_set', '') for c in cases}):
                    n_all = sum(1 for c in cases if c.params.get("case_set", "") == s)
                    n_kept = sum(1 for c in kept if c.params.get("case_set", "") == s)
                    lines.append(f"세트 {s or '-'}: {n_all} → {n_kept}")
                msg = "\n".join(lines)
            except Exception as exc:  # noqa: BLE001
                msg = f"오류: {exc}"
            root.after(0, lambda: (pre_out.delete("1.0", "end"), pre_out.insert("end", msg)))

        threading.Thread(target=work, daemon=True).start()

    def preview_geometry() -> None:
        try:
            cfg = preview_config()
            from .cases import build_cases
            from .geometry import build_geometry, geometry_params
            from .plots import plot_geometry
            label = set_vars["label"].get().strip()
            cases = [c for c in build_cases(cfg) if c.params.get("case_set") == label] or build_cases(cfg)
            c = cases[0]
            geom = build_geometry(geometry_params(c.params), cfg.root)
            png = Path(tempfile.gettempdir()) / "aero_auto_geometry_preview.png"
            plot_geometry(geom, png, title=c.name)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("형상 미리보기 실패", str(exc))
            return
        win = tk.Toplevel(root)
        win.title(f"형상: {c.name} (세트의 첫 조합)")
        img = tk.PhotoImage(file=str(png))
        lbl = ttk.Label(win, image=img)
        lbl.image = img
        lbl.pack()

    def pick_airfoils(key: str) -> None:
        base = Path(path_var.get()).resolve().parent
        files = sorted(p.relative_to(base).as_posix() for p in base.rglob("*.dat")
                       if "runs" not in p.relative_to(base).parts)
        win = tk.Toplevel(root)
        win.title("좌표 파일 선택 (여러 개 가능)")
        lb = tk.Listbox(win, selectmode="extended", width=60, height=25)
        lb.pack(fill="both", expand=True)
        for f in files:
            lb.insert("end", f)
        if not files:
            lb.insert("end", "(프로젝트 폴더에 .dat 파일이 없습니다. NACA 4자리는 직접 입력)")

        def ok():
            chosen = [files[i] for i in lb.curselection() if i < len(files)]
            current = [v for v in (t.strip() for t in set_vars[key].get().split(",")) if v]
            set_vars[key].set(", ".join(dict.fromkeys(current + chosen)))
            win.destroy()

        ttk.Button(win, text="추가", command=ok).pack(pady=4)

    def add_set(n_flaps: int) -> None:
        store_set()
        s = new_set(n_flaps)
        labels = {x.get("label") for x in sets()}
        while s["label"] in labels:
            s["label"] += "b"
        main_src = sets()[0] if sets() else {}
        for k in ("main_airfoil", "main_chord"):
            v = lookup(state["data"], main_src, k)
            if v is not None:
                set_value(s, k, v if isinstance(v, list) else [v])
        sets().append(s)
        refresh_sets(len(sets()) - 1)

    def del_set() -> None:
        idx = state["set"]
        if idx is None or not messagebox.askyesno("세트 삭제", f"{sets()[idx].get('label')} 세트를 지울까요?"):
            return
        sets().pop(idx)
        state["set"] = None
        refresh_sets()

    def on_select(_event) -> None:
        sel = set_list.curselection()
        if sel and sel[0] != state["set"]:
            store_set()
            show_set(sel[0])

    def open_other() -> None:
        p = filedialog.askopenfilename(filetypes=[("TOML", "*.toml")])
        if p:
            path_var.set(p)
            load()

    def run_cmd() -> None:
        if state["proc"] is not None and state["proc"].poll() is None:
            messagebox.showinfo("실행 중", "이전 명령이 아직 실행 중입니다.")
            return
        if not save():
            return
        path = Path(path_var.get()).resolve()
        cmd = [sys.executable, "-m", "aero_automation", "--no-banner", "--no-clear", "-c", str(path),
               *cmd_var.get().split()]
        if "--device" not in cmd:
            cmd += ["--device", device_var.get()]
        log.insert("end", f"\n$ aero-auto {' '.join(cmd[7:])}\n")
        os_env = __import__("os").environ
        here = str(Path(__file__).resolve().parents[1])  # 이 GUI와 같은 코드로 CLI 실행 (설치본이 다른 폴더여도)
        env = {**os_env, "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1",
               "PYTHONPATH": here + (";" if sys.platform == "win32" else ":") + os_env.get("PYTHONPATH", "")}
        state["proc"] = subprocess.Popen(cmd, cwd=path.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", env=env)

        def pump(proc=state["proc"]):
            for line in proc.stdout:
                log_q.put(line)
            log_q.put(f"[종료 코드 {proc.wait()}]\n")

        threading.Thread(target=pump, daemon=True).start()

    def stop_cmd() -> None:
        proc = state["proc"]
        if proc is not None and proc.poll() is None:
            # shortcut: 하위 프로세스만 종료하므로 실행 중이던 Fluent는 남을 수 있음 → 긴 run은 터미널에서 Ctrl+C 권장
            proc.terminate()
            log_q.put("[중지 요청: 실행 중이던 Fluent 프로세스가 남았는지 작업 관리자에서 확인하세요]\n")

    def drain() -> None:
        while not log_q.empty():
            log.insert("end", log_q.get_nowait())
            log.see("end")
        root.after(100, drain)

    set_list.bind("<<ListboxSelect>>", on_select)
    load()
    drain()
    root.mainloop()
