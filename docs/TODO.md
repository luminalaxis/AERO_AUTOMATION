# 할 일

2026-12-23 기준. 끝난 항목은 `[x]`로 바꿉니다.

## 1. 새 노트북 준비

- [ ] 저장소의 `main`을 받고 `pip install -e .` 실행. 폴더 경로에 한글이 없어야 합니다.
- [ ] `aero-auto run --help`에 `--device`가 나오는지 확인 (안 나오면 예전 설치본이 실행되는 것)

## 2. GPU 노트북 확인 (RTX 5070 Ti Laptop)

실제 GPU 실행은 아직 한 번도 확인하지 않았습니다. 3D 변환 과정은 CPU에서만 확인했습니다.

- [ ] NVIDIA 드라이버 570 이상, Fluent 2026 R1 설치 확인
- [ ] `runs_gpu_pilot` 폴더를 복사해 `run_gpu.bat` 실행 → `summary.csv` 확인. 이 폴더는 GitHub에 없으므로 USB 등으로 옮깁니다. 실행 중 메모리를 지켜봅니다(자동 종료 장치 없음).
- [ ] 프로젝트에서 `aero-auto check --device gpu`
- [ ] `aero-auto base-case --device gpu` 후 케이스 하나만 `aero-auto run --device gpu --only <케이스 이름>`. 실패하면 `transcript.txt` 확인 (메쉬 교체, 데이터 내보내기 명령이 GPU 모드에서 되는지)
- [ ] 같은 케이스를 CPU로도 풀어 Cl, Cd 차이가 0.5% 이내인지 확인

판단: 20개 묶음의 형상당 시간이 20초 이하이고 2D와 차이가 0.5% 이내면 5번의 묶음 해석을 만듭니다. 1분 이상이면 CPU로 계속합니다.

## 3. 리어윙 3엘리먼트 최적화 (`examples/rear_wing_3el`)

- [ ] `project.toml`의 `iterations`를 2000에서 1000으로 줄이기 (k-ω SST 확인 케이스는 모두 200회 안에 힘이 0.1% 이내로 안정)
- [ ] 치수, 에어포일(지금은 세 요소 모두 E423), 갭·각도 범위, 속도가 실제 설계와 맞는지 확인
- [ ] 한 PC에서 `aero-auto screen` (30,618 → 1,354 케이스). `runs/screening` 폴더를 다른 PC로 복사
- [ ] PC마다 `aero-auto base-case`, `aero-auto check`
- [ ] `aero-auto run --stage1 --priority` (173 케이스). 실속에 가까운 각도에서도 1000회로 수렴하는지 확인
- [ ] `aero-auto collect` → `aero-auto narrow-aoa`
- [ ] `aero-auto run --priority` (PC가 여러 대면 `--part 1/2`, `--part 2/2`)
- [ ] `aero-auto refine-gap` → `aero-auto run --priority` → `aero-auto collect`
- [ ] 상위 형상을 `turbulence_model = "transition-sst"`로 CPU에서 다시 풀어 순위가 유지되는지 확인
- [ ] 최종 후보만 `aero-auto extend --iterations 500 --only <케이스 이름>` → `aero-auto report`. 1000회 케이스는 초반 흔들림 때문에 보고서에 "연장 필요"가 잘못 뜰 수 있습니다.

예상 시간: 8코어 PC 한 대에서 2개씩, 1000회면 1,354 케이스에 약 2.2일 (narrow-aoa로 더 줄어듦).

## 4. 프론트윙 3엘리먼트 최적화

- [ ] 정할 것: 전체 길이와 요소별 코드 범위, 에어포일 후보, 지상고, 속도, 항력 제한 여부
- [ ] 전용 프로젝트 만들기 (지금은 `examples/flap_optimization`의 3el 세트뿐이고 NACA 4412 고정)
- [ ] 상위 형상은 반드시 Transition SST로도 확인. 시험 케이스(지상고 40 mm, 100 km/h)에서 두 모델의 Cl 차이가 받음각 4°에서 33%, 12°에서 18%였습니다. 리어윙은 약 2%였습니다.

## 5. 개발

- [ ] 서로 다른 형상을 묶어 GPU로 한 번에 풀기 (2번 결과가 좋을 때만)
- [ ] `screen`부터 최종 순위까지 한 번에 도는 명령 (지금은 단계마다 직접 실행)
- [ ] 항력이나 L/D 제한을 건 순위
- [ ] 1000회 케이스에서 보고서의 "힘 변화" 판정이 초반 흔들림을 빼도록 수정
- [ ] 갭 확대 이미지(`img_slot_velocity.png`)가 받음각이 다른 케이스에서 갭을 벗어나는 문제 수정
- [ ] 3D 파일이 있는 PC에서 3D 해석 개발
