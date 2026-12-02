# DistillDrive → Bench2Drive(CARLA) 폐루프 평가 이식 계획 (초안)

표시: **(확인)** = 코드를 직접 읽거나 실제로 실행해서 검증한 내용, **(추정)** = 확인된 사실을 바탕으로 한 판단.
2026-11-27 작성. 관련 코드: `/workspace/yujung/Bench2Drive`, `/workspace/yujung/Bench2DriveZoo` (둘 다 이번에 새로 clone, 학습 데이터는 안 받음).

---

## 1. 데이터 변환에 필요한 항목

**재사용 가능한 부분 (확인)**
- `Bench2DriveZoo/mmcv/datasets/prepare_B2D.py`가 CARLA 좌표계(좌수계) → nuScenes 스타일(우수계) 변환을 이미 전부 구현해둠 — `stand_to_ue4_rotate`, `left2right`, `lidar_to_righthand_ego` 등 고정 변환행렬로 world/ego/camera/lidar 좌표를 일괄 변환. 카메라 intrinsic/extrinsic(`cam2ego`, `world2cam`)도 같은 방식으로 변환됨.
- bounding box 필터링 로직(거리 75m, 높이차 10m, 가시성 기준)도 이미 있음 — DistillDrive의 nuScenes 변환기(`tools/data_converter/nuscenes_converter.py`)와 성격이 비슷해서 구조를 그대로 참고 가능.

**새로 만들어야 하는 부분 (추정)**
- `prepare_B2D.py`의 출력 pkl 스키마는 VAD 전용 필드(`command_far/near`, `ego_lcf_feat` 등)로 짜여있어, DistillDrive의 `nuscenes_infos_*.pkl` 스키마(`gt_ego_fut_trajs`, `gt_agent_fut_trajs`, `map_annos` 등)와 1:1로 안 맞음. **직접 변환이 아니라, DistillDrive의 `nuscenes_converter.py` 쪽 로직을 Bench2Drive raw anno(`anno/*.json.gz`)를 읽도록 새로 짜야 할 걸로 보임.**
- `map_annos`(차선/정지선/횡단보도, DistillDrive가 쓰는 roi_size 30x60 지도 주석)는 Bench2Drive 쪽에 대응되는 게 없음 — Bench2DriveZoo의 `gengrate_map()`(지도별 폴리라인 추출)을 참고해서 **새로 만들어야 함**.

## 2. 명령 매핑 (CARLA → 0/1/2)

- Bench2Drive raw anno는 `command_near`/`command_far` 필드를 쓰고, CARLA 표준 `RoadOption`(확인, `/workspace/simulator/CARLA/0.9.15/PythonAPI/carla/agents/navigation/local_planner.py`)은 `VOID=-1, LEFT=1, RIGHT=2, STRAIGHT=3, LANEFOLLOW=4, CHANGELANELEFT=5, CHANGELANERIGHT=6`.
- DistillDrive는 **0=우회전, 1=좌회전, 2=직진** 3종만 씀.
- 매핑 제안(추정, 검증 필요): `RIGHT(2)→0`, `LEFT(1)→1`, `STRAIGHT(3)/LANEFOLLOW(4)→2`. `CHANGELANELEFT/RIGHT(5,6)`는 DistillDrive에 대응 클래스가 없어 가장 가까운 좌/우회전 또는 직진 중 하나로 합쳐야 함 — **어느 쪽으로 합칠지는 미확정.**

## 3. 학습에 쓸 프레임 간격 후보와 데이터량 (추정)

- Bench2DriveZoo의 `B2D_vad_dataset.py`는 `sample_interval=5`가 기본값(확인, 코드 라인 42). CARLA 표준 시뮬레이션은 20Hz(확인, `leaderboard_evaluator.py` `frame_rate=20.0`)이므로, raw 데이터가 그 틱에 맞춰 수집됐다면 `sample_interval=5` → **유효 4Hz** 학습이 됨 (raw 수집 주파수 자체는 문서에서 명시한 곳을 못 찾아 추정).
- Base 셋(1,100 routes, ~400GB)을 전부 그대로 다 쓰면 nuScenes(28,130개 train 프레임, 2Hz)보다 프레임 수가 훨씬 많아질 걸로 보임 — 정확한 프레임 수는 실제 데이터를 받아봐야 계산 가능(이번엔 안 받음).
- 후보: (a) `sample_interval=5`(4Hz) 그대로, (b) `sample_interval=10`(2Hz, nuScenes와 동일 주기로 맞춤 — 기존 DistillDrive 설정 재사용 쉬움).

## 4. 학습 순서

DistillDrive 자체의 기존 3단계(teacher → 인식(stage1) → 증류(stage2))는 Bench2Drive 데이터로도 **그대로 유지 가능할 걸로 보임(추정)** — stage0(teacher)는 GT만 쓰므로 카메라 변환과 무관, stage1/2는 변환된 info pkl만 있으면 기존 config를 데이터 경로만 바꿔서 재사용 가능.
제안 순서: teacher(stage0) → 인식(stage1) → 증류(stage2) → 이번에 쓴 D/E 같은 decoder층 축소 회복학습. D·E 방식(가지치기 후 미세조정)은 백본/데이터가 바뀌어도 같은 절차를 그대로 반복하면 됨(추정).

## 5. nuScenes 가중치에서 시작할 수 있는지

- **같은 부분(확인)**: 모델 구조(SparseDrive 기반, mmdet3d_plugin) 자체는 안 바뀜. ResNet50 백본 가중치는 이미지 도메인이 달라도(CARLA 합성 이미지 vs 실사진) fine-tune 시작점으로 재사용 가능할 걸로 보임(추정).
- **다른 부분(확인)**: 카메라 수/배치, 해상도, 좌표계 원점이 다름 — Bench2Drive는 6카메라 900x1600(nuScenes와 동일 해상도로 보임, 확인 필요)이지만 캘리브레이션 값 자체는 당연히 다름. 지도 주석(`map_annos`)도 새로 만들어야 하므로 map_head는 처음부터 다시 학습해야 함(추정).
- 결론(추정): **백본만 nuScenes에서 이어받고, head/decoder는 새로 학습**하는 게 안전한 접근으로 보임.

## 6. 평가 agent에서 궤적 → 제어 변환 (확인)

- `Bench2DriveZoo/team_code/vad_b2d_agent.py`가 `Bench2DriveZoo/team_code/pid_controller.py`의 `PIDController.control_pid(trajectory, speed, target_point)`를 호출 — 궤적 포인트들과 현재 속도, 목표점을 받아 PID로 steer/throttle/brake 계산.
- `leaderboard`의 agent 베이스 클래스(`autonomous_agent.py`, 확인)는 `run_step()`이 **반드시 `carla.VehicleControl`(steer/throttle/brake)을 반환**해야 함 — 궤적을 그대로 리턴할 수 없고, agent 내부에서 반드시 제어로 변환해야 함.
- 시뮬레이션은 20Hz, **agent는 매 틱마다 호출됨**(확인, `scenario_manager.py`의 `world.on_tick` 콜백 안에서 `self._agent()` 호출) — DistillDrive(현재 2Hz 기준 설계)를 그대로 쓰면 1틱마다 추론은 못 맞추므로, 저속 추론 + 궤적 추적(PID)으로 그 사이를 메우는 기존 VAD 방식을 그대로 따라가야 함(추정).

## 7. 필요한 디스크 공간과 GPU 시간 (추정)

| 항목 | 추정 용량/시간 |
|---|---|
| Bench2Drive Base 데이터(학습용, 안 받음) | ~400GB (README 확인) |
| CARLA AdditionalMaps(Town06/07/11/12/13/15, 아직 설치 안 함) | ~7.4GB 압축, 해제 후 더 커짐 |
| 현재 서버 여유공간 | 70GB (2026-11-27 기준) — **Base 데이터는 지금 공간으론 못 받음, 정리 또는 증설 필요** |
| 학습 GPU 시간 | 미확정 — 데이터량 확인 전엔 추정 불가 |

## 8. 아직 모르는 것
1. Bench2Drive raw anno의 원본 수집 주파수(10Hz인지 20Hz인지) — 문서에서 명시한 곳을 못 찾음.
2. `CHANGELANELEFT`/`CHANGELANERIGHT`를 DistillDrive 3-명령 체계로 어떻게 합칠지.
3. `map_annos`를 Bench2Drive 지도에서 어떻게 새로 만들지(roi_size 등 세부 설계 미정).
4. 실제 데이터 없이는 프레임 수/학습 시간을 정확히 계산할 수 없음.
5. nuScenes 백본 가중치 전이 시 실제 성능 차이 — 실험 전까진 추정일 뿐.

---

## 참고: 3번 시험(CARLA+E 동시 실행) 관련 메모
이번 측정에서 **CARLA "혼자" 구간과 E 모델 로딩이 타이밍상 겹쳐버려서, nvidia-smi 기준 절대 메모리 비교는 신뢰도가 낮음** (본문 결과표의 주석 참고). 다음에 다시 측정할 때는 CARLA가 완전히 안정된 뒤(E 프로세스를 아예 나중에 기동) baseline을 찍고, 그 다음 E를 띄우는 순서로 동기화를 더 엄격히 해야 함.
