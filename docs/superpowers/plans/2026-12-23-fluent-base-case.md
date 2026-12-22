# Fluent 베이스 케이스 자동 생성 + 파일럿 1케이스 구현 계획

> **구현 완료 (2026-12-23).** 실제 구현은 PyFluent 대신 Fluent에 내장된 Python을 쓴다. 그래서 추가 설치가 필요 없다.

> **작업 에이전트용:** superpowers:subagent-driven-development로 작업별 실행. 체크박스로 진행을 표시한다.

**목표:** `aero-auto base-case`로 베이스 케이스를 만들고, 리어윙 1케이스를 실제 Fluent 2026 R1에서 결과 정리까지 완주한다.
**구조:** 새 `aero_automation/base_case.py`가 메쉬의 경계 이름으로 설정을 정하고 PyFluent로 적용한다. 배치 실행은 기존 `run`과 저널을 그대로 쓴다.
**기술:** PyFluent 0.44.0(이 PC에 설치됨), Fluent `v261`, pytest
**기준 문서:** `docs/FLUENT_BASE_CASE.md` 2~11절. 별도 설계 문서는 없음

## 공통 제약
- PyFluent는 선택 의존성 `fluent`로 추가하고 `base-case` 안에서만 import한다. 다른 명령은 PyFluent 없이 돌아야 한다.
- 설정값: 2D 배정밀도, 정상, Transition SST, 밀도 1.225, 점도 1.7894e-5, 난류 0.5 %/점도비 10, Coupled + Pseudo Time, 2차 정확도, 잔차 1e-6.
- 기존 베이스 케이스는 `--force` 없이는 덮어쓰지 않는다. `*.cas.h5`, `*.dat.h5`는 커밋하지 않는다.
- 제외: 단일 익형 예제, 전체 명령 통합, 메쉬 독립성·실험값 검증, 본 배치 실행.

## 놓치기 쉬운 상황 (담당 작업에서 테스트)
- 저널 명령이 조용히 무시되어 속도·기준값이 베이스 값 그대로 남음 → 결과 케이스를 다시 열어 확인 (작업 4)
- 생성 중 실패 → 불완전한 베이스 케이스를 남기지 않음 (작업 3)
- 지면과 자유류 케이스가 섞임 → `base_case` 파일별로 따로 생성 (작업 2)
- PyFluent 없음 또는 라이선스 오류 → 원인과 할 일을 한국어로 출력 (작업 3)
- 힘 리포트에 `ground`, `top`, `bottom`이 섞임 → 날개 경계만 허용 (작업 2)

## 작업 1: 기준선 정리
파일: `tests/test_workflow.py`, `tests/test_geometry_mesh.py`, `.gitignore`
- [ ] `feat/base-case` 브랜치를 만들고 현재 미커밋 변경을 그대로 첫 커밋으로 보존한다 (**이 계획 승인 = 이 커밋 승인**)
- [ ] 실패 3개의 원인을 각각 확인하고, 인코딩 없는 `read_text()`/`write_text()`에 `encoding="utf-8"`을 넣는다. 제품 코드가 원인이면 그쪽을 고친다
- [ ] `.gitignore`에 `*.cas.h5`, `*.dat.h5` 추가 → `python -m pytest -q` 실패 0개 확인 → 커밋

## 작업 2: 설정 결정 (Fluent 불필요)
파일: `aero_automation/base_case.py`, `tests/test_base_case.py`
제공: `base_targets(cfg, cases) -> dict[Path, Case]`, `base_settings(zones: list[str], velocity: float, chord: float) -> dict`
- [ ] 실패하는 테스트: `test_targets_one_case_per_base_file` — 지면+자유류 설정에서 `base_3el`, `base_3el_free` 2개
- [ ] 실패하는 테스트: `test_free_stream_walls_have_zero_shear` — `top`, `bottom`은 전단 0, `ground` 없음
- [ ] 실패하는 테스트: `test_ground_moves_with_speed` — `ground`는 +x 이동 벽, 속도는 식 `speed`, `top`은 symmetry
- [ ] 실패하는 테스트: `test_reports_only_use_wing_zones` — `cx`, `cy` = `main`, `flap1`, `flap2`. 요소별은 `cx-main`~`cy-flap2`. 파일은 `coef-rfile.out`
- [ ] 실패하는 테스트: `test_single_airfoil_is_rejected` — `flap1`이 없으면 `ConfigError`
- [ ] 두 함수 구현 → `python -m pytest tests/test_base_case.py -q` 통과 → 커밋

## 작업 3: Fluent 적용과 명령 추가
파일: `base_case.py`, `cli.py`, `pyproject.toml`, `tests/test_base_case.py`
제공: `create_base_case(cfg, case, target: Path, force: bool = False, launch=None) -> Path`, `aero-auto base-case [--only] [--force]`
- [ ] 가짜 세션으로 실패하는 테스트: 기존 파일 보존, 중간 예외 시 대상 파일 없음, 예외 때도 세션 종료, PyFluent 없음 안내
- [ ] 구현: 메쉬 생성(`ensure_meshes`) → 읽기·검사 → 설정 → 그래픽 2개와 뷰 `near`, `slot` → 임시 이름으로 저장 → 다시 열어 핵심 설정 대조 → 최종 이름으로 변경
- [ ] PyFluent 설정 경로는 추측하지 않고 실제 세션에서 확인한다
- [ ] `examples/rear_wing_3el`에서 실제 실행 → `base_3el_free.cas.h5` 생성, `aero-auto check`의 베이스 케이스 항목 OK → 커밋

## 작업 4: 파일럿 1케이스
파일: `examples/rear_wing_3el/journal.jou`, `examples/flap_optimization/journal.jou`(현재 내용이 같으므로 함께 수정)
- [ ] `aero-auto run --only "3el_f100d10g8_f80d30g8_v100_a4"` 실행. 저널 오류는 `transcript.txt`의 첫 오류부터 고친다
- [ ] 합격 기준: 상태 `done`, 수렴 판정이 발산·진동 아님, `cy` 음수, `coef-rfile.out`·이미지 3장·`.cas.h5`·`.dat.h5` 존재
- [ ] 결과 케이스를 다시 열어 `speed` = 27.78 m/s, 기준 길이·면적 = 이 케이스의 `chord`인지 확인
- [ ] `aero-auto collect`의 다운포스가 양수인지, 이미지에 날개와 슬롯이 보이는지 확인 → 커밋
- [ ] 수렴하지 않으면 기준을 낮추지 않고 원인과 수치를 보고한다

## 작업 5: 지면 효과 확인과 문서
파일: `docs/FLUENT_BASE_CASE.md`, `README.md`
- [ ] `flap_optimization`에서 `base_2el`, `base_3el`을 생성하고 이동 바닥 설정이 저장됐는지 확인 (본 계산은 안 함)
- [ ] 문서 맨 앞에 자동 생성 방법을 넣고 기존 GUI 절차는 대체 방법으로 남긴다. 파일럿의 실제 소요 시간도 적는다
- [ ] 전체 테스트 통과 → 커밋 → 새 서브에이전트가 브랜치 전체 검토

## 실행 방식
- 서브에이전트가 작업별로 구현하고 다른 서브에이전트가 검토한다. 앞 작업의 결과를 쓰므로 순서대로 진행한다.
- 라이선스와 코어 충돌을 피하려고 Fluent는 한 번에 하나만 실행한다. push와 PR은 하지 않는다.
