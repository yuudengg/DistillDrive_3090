# DistillDrive → Bench2Drive(CARLA) 폐루프 평가 이식 계획 (초안)

표시: **(확인)** = 코드를 직접 읽거나 실제로 실행해서 검증한 내용, **(추정)** = 확인된 사실을 바탕으로 한 판단, **(잠정 결정)** = 팀이 일단 정한 것, 데이터를 본 뒤 바뀔 수 있음.
2026-11-27 작성, 2026-12-03 갱신(코드 확인 결과와 잠정 결정 반영, 10·11절 추가, 13절 실행 환경, 14절 입력 키, 15절 첫 실행 계획, 16절 첫 실행 결과, 17절 GNSS, 18절 추론 시간 측정 계획).
관련 코드: `/workspace/yujung/Bench2Drive`(`0.0.4`, `55831bf`), `/workspace/yujung/Bench2DriveZoo`(`uniad/vad`, `498c1f7`). 학습 데이터는 아직 안 받음.
아래 경로는 따로 적지 않으면 `Bench2DriveZoo/` 기준이다. `B2D_vad_dataset.py` = `mmcv/datasets/B2D_vad_dataset.py`, VAD config = `adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py`.

---

## 1. 데이터 변환에 필요한 항목

**재사용 가능한 부분 (확인)**
- `mmcv/datasets/prepare_B2D.py`가 CARLA 좌표계(좌수계) → nuScenes 스타일(우수계) 변환을 이미 전부 구현해둠 — `stand_to_ue4_rotate`, `left2right`, `lidar_to_righthand_ego` 등 고정 변환행렬로 world/ego/camera/lidar 좌표를 일괄 변환. 카메라 intrinsic/extrinsic(`cam2ego`, `world2cam`)도 같은 방식으로 변환됨.
- bounding box 필터링 로직(거리 75m, 높이차 10m, 가시성 기준)도 이미 있음 — DistillDrive의 nuScenes 변환기(`tools/data_converter/nuscenes_converter.py`)와 성격이 비슷해서 구조를 그대로 참고 가능.
- **지도 정답(map_annos)은 Zoo의 `gengrate_map()`을 재사용한다 (확인).** `prepare_B2D.py:147-190`이 지도별 npz를 읽어 차선 폴리라인과 신호등/정지표지 trigger volume을 `b2d_map_infos.pkl`로 저장하고, `B2D_vad_dataset.py:245-300`(`get_map_info`)이 프레임마다 lidar 좌표로 잘라 쓴다. 자세한 내용은 10.3.

**새로 만들어야 하는 부분 (추정)**
- `prepare_B2D.py`의 출력 pkl 스키마는 VAD 전용 필드(`command_far/near`, `ego_lcf_feat` 등)로 짜여있어, DistillDrive의 `nuscenes_infos_*.pkl` 스키마(`gt_ego_fut_trajs`, `gt_agent_fut_trajs`, `map_annos` 등)와 1:1로 안 맞음. **DistillDrive의 `nuscenes_converter.py` 쪽 로직을 Bench2Drive raw anno(`anno/*.json.gz`)를 읽도록 새로 짜야 할 걸로 보임.**
- 지도는 `gengrate_map()` 결과를 DistillDrive의 `map_annos` 형식(클래스별 폴리라인 목록)으로 옮기는 얇은 변환만 새로 짠다. 입력인 지도 npz(`data/bench2drive/maps`, VAD config `:422`)는 Bench2Drive 데이터와 함께 받는 파일이라 아직 서버에 없음.

## 2. 명령 매핑 (CARLA → 0/1/2) — (잠정 결정)

- CARLA `RoadOption`(확인, `/workspace/simulator/CARLA/0.9.15/PythonAPI/carla/agents/navigation/local_planner.py`): `VOID=-1, LEFT=1, RIGHT=2, STRAIGHT=3, LANEFOLLOW=4, CHANGELANELEFT=5, CHANGELANERIGHT=6`.
- DistillDrive는 **0=우회전, 1=좌회전, 2=직진** 3종(확인, `tools/data_converter/nuscenes_converter.py:387-392`).
- **잠정 결정: 3종으로 합친다. 학습 info 생성과 평가 agent에서 똑같은 매핑을 쓴다.**

| CARLA | 값 | DistillDrive |
|---|---|---|
| LEFT, CHANGELANELEFT | 1, 5 | 1 (좌) |
| RIGHT, CHANGELANERIGHT | 2, 6 | 0 (우) |
| STRAIGHT, LANEFOLLOW, VOID | 3, 4, -1 | 2 (직진) |

- 참고(확인): Zoo의 VAD는 합치지 않고 6종을 그대로 쓴다(10.2). 3종으로 합친 결정이 차선 변경 장면에서 손해인지는 학습 후 비교 대상.
- 구현: `tools/carla/distilldrive_b2d_agent.py`의 `CMD_MAP`. B2D info 변환기를 만들 때 같은 표를 가져다 쓴다.

## 3. 학습에 쓸 프레임 간격과 데이터량

- **원본 데이터는 10Hz다 (확인).** `Bench2Drive/tools/data_collect.py:20` `frame_rate = 10.0`, `B2D_vad_dataset.py:171` `timestamp = frame_idx / 10`.
- Zoo의 `sample_interval=5`(기본값 `B2D_vad_dataset.py:42`, VAD config에서 안 바꿈)는 **0.5초 간격 = 2Hz**다. `future_frames=6`(VAD config `:136`)이면 3초 앞까지, nuScenes(2Hz, 6스텝)와 같다. (이전 판의 "20Hz → 4Hz"는 틀렸음.) 5를 고른 이유를 적은 주석/문서는 없어서 이 근거는 코드에서 추론한 것.
- **DistillDrive도 `sample_interval=5`(0.5초, 2Hz)로 학습한다.** 기존 `ego_fut_ts=6`, 시간 관련 설정을 그대로 쓸 수 있다.
- Base 셋(1,100 routes, ~400GB)의 정확한 프레임 수는 데이터를 받아야 계산 가능.

## 4. 학습 순서

DistillDrive 자체의 기존 3단계(teacher → 인식(stage1) → 증류(stage2))는 Bench2Drive 데이터로도 **그대로 유지 가능할 걸로 보임(추정)** — stage0(teacher)는 GT만 쓰므로 카메라 변환과 무관, stage1/2는 변환된 info pkl만 있으면 기존 config를 데이터 경로만 바꿔서 재사용 가능.
제안 순서: teacher(stage0) → 인식(stage1) → 증류(stage2) → 이번에 쓴 D/E 같은 decoder층 축소 회복학습. D·E 방식(가지치기 후 미세조정)은 백본/데이터가 바뀌어도 같은 절차를 그대로 반복하면 됨(추정).

## 5. nuScenes 가중치에서 시작할 수 있는지

- **같은 부분(확인)**: 모델 구조(SparseDrive 기반, mmdet3d_plugin) 자체는 안 바뀜. ResNet50 백본 가중치는 이미지 도메인이 달라도(CARLA 합성 이미지 vs 실사진) fine-tune 시작점으로 재사용 가능할 걸로 보임(추정).
- **다른 부분(확인)**: 카메라 배치와 캘리브레이션이 다름. B2D 카메라는 6대 모두 1600x900(VAD agent `team_code/vad_b2d_agent.py:196-273`)으로 해상도는 nuScenes와 같다. lidar 원점도 다름(nuScenes는 ego 원점 앞쪽, B2D는 ego 원점 0.39m 뒤, `vad_b2d_agent.py:162`).
- 지도 클래스가 바뀌므로(9.3) map head의 분류층은 새로 학습해야 함.
- 결론(추정): **백본만 nuScenes에서 이어받고, head/decoder는 새로 학습**하는 게 안전한 접근으로 보임.

## 6. 평가 agent에서 궤적 → 제어 변환 (확인)

- `team_code/vad_b2d_agent.py:396`이 `team_code/pid_controller.py:44`의 `PIDController.control_pid(waypoints, speed, target)`를 호출 — 궤적 포인트와 현재 속도, 다음 경유점(목표점)을 받아 PID로 steer/throttle/brake 계산. 입력 조건은 10.4.
- leaderboard의 agent 베이스 클래스(`autonomous_agent.py`)는 `run_step()`이 **반드시 `carla.VehicleControl`을 반환**해야 함 — agent 안에서 궤적을 제어로 바꿔야 함.
- 시뮬레이션은 20Hz이고 **agent는 매 틱 호출된다**(10.1). DistillDrive는 2Hz 모델이므로 9.2의 결정대로 10틱마다 추론하고 그 사이는 PID로 메운다.

## 7. 필요한 디스크 공간과 GPU 시간

| 항목 | 상태 (2026-12-03) |
|---|---|
| Bench2Drive Base 데이터(학습용) | ~400GB (README), 아직 안 받음 |
| CARLA AdditionalMaps(Town06/07/11/12/13/15) | **설치됨(확인)**: `CarlaUE4/Content/Carla/Maps/`에 Town06·07 umap, Town11·12·13·15 폴더(타일 umap 133/37/49/1개, 각 xodr). `Import/` 비어 있음(가져오기 끝, 11-27). 실제 로딩은 아직 안 해 봄 |
| 여유 공간 | `/workspace` **32G** (1.8T 중 99% 사용), 루트(`/`, nvme0) **544G** — **루트 사용은 허락 대기.** 허락 전에는 Base 데이터를 받을 곳이 없음 |
| 학습 GPU 시간 | 미확정 — 데이터량 확인 전엔 추정 불가 |

## 8. 아직 모르는 것
1. ~~원본 수집 주파수~~ → 10Hz로 확인(3절).
2. ~~차선 변경 명령 처리~~ → 3종으로 합치기로 잠정 결정(2절). 6종 대비 손해 여부는 미확인.
3. ~~map_annos 생성 방법~~ → `gengrate_map()` 재사용(1절, 10.3). DistillDrive `map_annos` 형식으로 옮기는 변환기는 아직 없음.
4. 실제 데이터 없이는 프레임 수/학습 시간을 정확히 계산할 수 없음.
5. nuScenes 백본 가중치 전이 시 실제 성능 차이 — 실험 전까진 추정일 뿐.
6. ~~`carla`와 DistillDrive를 한 환경에서 import~~ → **해결(확인, 2026-12-03)**. PyPI에 `carla==0.9.15` py3.8 휠(`cp38-manylinux_2_27`)이 있다. 새 환경 `/workspace/yujung/envs/dd_carla38`(기존 `.venv`는 그대로, 그 site-packages를 `.pth`로 읽기만 하고 carla만 새로 설치, 172MB)에서 `import carla`(0.9.15)와 torch 1.13.0+cu116, mmcv 1.7.1, mmdet 2.28.2, `projects.mmdet3d_plugin` import가 한 프로세스에서 된다(CPU에서만 확인). 그래서 py3.7 환경은 만들 필요 없음. leaderboard 의존성은 13절대로 설치 완료. Zoo의 자체 `mmcv` 패키지는 진짜 mmcv와 이름이 겹치므로 agent는 Zoo를 sys.path에 넣지 않고 PID/route planner 파일만 경로로 읽는다.
7. CARLA 이미지 JPEG 압축 → **잠정: Zoo와 같게 품질 20으로 압축**(`vad_b2d_agent.py:277-282`). agent 옵션 `DD_JPEG_QUALITY`(기본 20, 0이면 끔). **Bench2Drive 데이터를 받으면 학습 이미지의 실제 압축 조건(형식, 품질)을 다시 확인하고 이 값을 맞춘다.** 참고: VAD는 RGB로 바꾼 배열을 그대로 `cv2.imencode`에 넣는데(채널 순서가 뒤바뀐 채 인코딩), agent는 BGR 그대로 인코딩한다(디스크의 jpg 파일과 같은 방식).

## 9. 결정 사항 (잠정, 2026-12-03)

1. **명령은 3종으로 합친다** — 2절 표. 학습과 평가 모두 같은 매핑.
2. **추론은 10틱(0.5초)마다, 그 사이는 마지막 궤적으로 PID 제어.** 학습 주기(2Hz)와 같아서 모델 안의 시간 전파(`timestamp`, `T_global`)가 학습 때와 같은 0.5초 간격을 본다. agent에는 마지막 궤적을 현재 자세로 옮겨 쓰는 선택지(`DD_HOLD_MODE=ego_compensated`)도 넣어 뒀지만 기본은 그대로 쓰기(`raw`).
3. **지도 클래스는 Bench2Drive 6종 그대로** — Broken, Solid, SolidSolid, Center, TrafficLight, StopSign. DistillDrive는 지도 head 클래스 수만 3 → 6으로 바꾼다(`num_map_classes`). 범위는 이미 같다(10.3).
4. **평가 궤적 = 18개 후보(명령 3 × 모드 6) 중 현재 명령의 선택 궤적**(decoder의 `final_planning`). 2안(위험 재선택)은 켜고 끌 자리만 있다(`DD_PLAN2`, 기본 꺼짐, 구현 없음).

## 10. 코드 확인 결과 (2026-12-03, 실행 없이 코드만 읽음)

### 10.1 Zoo VAD agent의 모델 호출 주기 — 매 틱(20Hz)
- `Bench2Drive/leaderboard/leaderboard/scenarios/scenario_manager.py:163-187`: `world.tick()` 한 번마다 `self._agent_wrapper()`를 부름(동기 루프. 이전 판의 "on_tick 콜백"은 틀린 표현). 틱 주기는 `leaderboard_evaluator.py:88` `frame_rate = 20.0`.
- `team_code/vad_b2d_agent.py:315` `run_step`에 건너뛰는 조건이 없고 매번 `:392`에서 `self.model(...)`을 부름. 즉 VAD는 20Hz로 추론.
- 참고: 시나리오는 4,000틱(200초)을 넘기면 중단(`scenario_manager.py:182`).

### 10.2 Zoo VAD의 주행 명령 처리 — 6종 그대로
- `vad_b2d_agent.py:362-369`, 학습 쪽 `B2D_vad_dataset.py:397-403`(`command2hot`)이 같은 방식: VOID(-1) → LANEFOLLOW(4)로 바꾸고 1을 빼서 0~5(LEFT, RIGHT, STRAIGHT, LANEFOLLOW, CHANGELANELEFT, CHANGELANERIGHT) → 6차원 one-hot.
- 모델은 명령마다 궤적 하나씩(`ego_fut_mode=6`, VAD config `:188`), agent는 현재 명령의 궤적을 고름(`vad_b2d_agent.py:395`). **차선 변경도 별도 명령으로 학습.**
- 다음 경유점 좌표(`command_near_xy`)를 lidar 좌표로 바꿔 PID 목표점으로 넘김(`:371-373`, `:396`).

### 10.3 지도 정답 — 있음
- 생성: `prepare_B2D.py:147-190` `gengrate_map()` → `b2d_map_infos.pkl`(VAD config `:423`).
- 프레임별 자르기: `B2D_vad_dataset.py:245-300`. ego에서 50m 안의 차선만 후보(`:262`), lidar 좌표 x ±15m, y ±30m 안의 점만 남김(VAD config `:9` `point_cloud_range`, 데이터셋에 `:499`로 전달). trigger volume은 범위 안에 통째로 들어올 때만 닫힌 폴리라인으로 넣음.
- 클래스 6종: `B2D_vad_dataset.py:57`, VAD config `:129`.
- **범위 30×60m(x 좌우 ±15, y 앞뒤 ±30)는 DistillDrive `roi_size = (30, 60)`(`projects/configs/stage2/distilldrive_stage2_distribution.py:56`)과 같다.** 클래스 구성만 nuScenes(횡단보도/차선 구분선/도로 경계)와 다름.

### 10.4 PID 제어 코드를 DistillDrive 출력에 쓸 수 있는지 — 조건부로 가능
`team_code/pid_controller.py:44` `control_pid(waypoints, speed, target)`의 입력 조건과 DistillDrive 출력 비교:

| PID 조건 | 근거 | DistillDrive | 판정 |
|---|---|---|---|
| 원점을 뺀 **누적 위치** | VAD가 넘기기 전에 cumsum(`vad_b2d_agent.py:394`) | `final_planning`은 decoder에서 이미 cumsum됨(`projects/mmdet3d_plugin/models/motion/decoder.py:134`). 헤드 원출력(`prediction`)은 스텝별 이동량 | 맞음. **cumsum을 다시 하면 안 됨** |
| **0.5초 간격** | `:59` 이동량 × 2.0 = m/s | `ego_fut_ts=6`, 2Hz 학습(`distilldrive_stage2_distribution.py:61`) | 맞음 |
| **y 앞, x 오른쪽** | `:69` 각도 = 90° − atan2(y, x), x>0이면 양수 = CARLA 오른쪽 조향 | 11절 | 맞음 |
| 점 4개 이상 | `:99`가 `waypoints[3]`을 읽음 | 6개 | 맞음 |
| 속도 m/s, 목표점 같은 좌표계 | `:87`, `vad_b2d_agent.py:371-373` | agent에서 VAD와 같은 계산 | 맞음 |

남는 조건: B2D로 다시 학습할 때 lidar 좌표 방향을 VAD와 같게(x 오른쪽, y 앞) 만들어야 함(11절). 명령 수(3/6)는 PID와 무관.

## 11. 좌표계 대조: DistillDrive 출력 vs PID 입력 (코드로 확인)

| 항목 | DistillDrive (nuScenes 학습) | B2D / VAD / PID |
|---|---|---|
| 궤적 좌표계 | nuScenes **LIDAR_TOP** 좌표. 정답 궤적을 global → ego → lidar로 바꿔 만듦(`tools/data_converter/nuscenes_converter.py:378-385`) | VAD 궤적은 B2D lidar 좌표. `lidar2ego`(`vad_b2d_agent.py:162-165`)에서 lidar +x → ego −y(오른쪽), lidar +y → ego +x(앞) |
| x 축 | **오른쪽**: 끝점 x ≥ 2m면 "우회전" 명령(`nuscenes_converter.py:387-388`) | **오른쪽**(위 lidar2ego). PID도 x>0을 오른쪽 조향으로 해석(`pid_controller.py:69`) |
| y 축 | **앞**: 충돌 검사에서 ego 시작 방향 yaw = π/2(`decoder.py:210` `start_yaw=np.pi/2`) | **앞**: PID 각도 0 = +y 방향(`pid_controller.py:69`) |
| 원점 | nuScenes lidar 위치(ego 원점 앞쪽) | B2D lidar = ego 원점에서 0.39m 뒤(`vad_b2d_agent.py:162`) |
| 단위·간격 | m, 0.5초, 6스텝 | m, 0.5초(`pid_controller.py:59`), 4스텝 이상 |
| 누적 여부 | 헤드 원출력 = 스텝별 이동량(`nuscenes_converter.py:394`가 학습 정답을 이동량으로 저장), `planning`/`final_planning` = 누적(`decoder.py:134`) | 누적 위치(`vad_b2d_agent.py:394`) |

**결론**: 축 방향(x 오른쪽, y 앞), 단위, 시간 간격은 같다. 차이는 원점뿐이다. B2D 데이터로 다시 학습하면 원점도 B2D lidar로 맞춰지므로 그대로 쓸 수 있다. nuScenes 가중치를 그대로 CARLA에 올리면 1m 남짓 원점 차이가 생기지만, PID는 앞쪽 4m 근처 점을 조준하므로(`aim_dist=4.0`) 조향 영향은 작을 것으로 본다(추정). agent는 `final_planning`(누적)을 받으므로 cumsum을 하지 않고, 이동량을 받는 경우만 `to_positions(is_delta=True)`로 바꾼다.

## 12. 평가 agent 뼈대 (실행 안 함)

`tools/carla/distilldrive_b2d_agent.py` — `vad_b2d_agent.py` 기반.
- 센서, 카메라 보정(`lidar2img`), GPS/나침반 → 자세 계산, route planner, PID 후처리는 VAD와 같음. PID와 route planner는 Zoo 파일을 경로로 직접 읽음(Zoo의 `mmcv`가 sys.path에 안 들어가게).
- 명령: `CMD_MAP`(2절). 10틱마다 추론(`DD_INFER_EVERY`), 사이는 마지막 궤적(`DD_HOLD_MODE`).
- 궤적: 모델 출력 `final_planning`(현재 명령의 6개 모드 중 선택된 것, 이미 누적). `to_positions()`가 이동량일 때만 cumsum.
- 2안: `DD_PLAN2=1`이면 `select_plan2()`를 부르지만 지금은 아무것도 안 하고 None을 반환(자리만 있음). 채울 내용은 함수 설명에 적어 둠(`reselect_v3.choose`, variant v2, det ≥ 0.1, tau 0.25m).
- 이미지는 BGR 그대로 넣음(학습 때 `mmcv.imread`가 BGR로 읽고 `NormalizeMultiviewImage(to_rgb=True)`가 RGB로 바꿈).
- 이미지: CARLA BGR → JPEG 품질 20 왕복(`DD_JPEG_QUALITY`, 0이면 끔) → 모델.
- 모델 생성은 `tools/test.py:22`와 같은 `mmdet.models.build_detector`(DistillDrive 환경에 mmdet3d는 없음).
- route planner 기준 좌표(fsolve)는 `vad_b2d_agent.py:173-194`를 그대로 옮김(`_init`). 입력 키는 14절에서 확인.
- 가중치 로딩은 `tools/feasibility/common.py`(exp/lang-dump)의 `build_model(deploy=True)`와 같음: teacher 제외(`with_distillation=False`), 줄인 decoder 층만 unexpected로 허용(`strict=False`, 나머지는 assert), config에 `fp16`이 있으면 `wrap_fp16_model`. config의 상대 경로(plan anchor `data/kmeans/...`) 때문에 모델 생성 동안만 DistillDrive 루트로 cwd를 옮김.
- E config 사본: `tools/carla/configs/e_det6_map4.py`(exp/lang-dump의 `tools/feasibility/configs/stage2_distribution_det6_map4.py`와 같은 내용).

## 13. 실행 환경 `dd_carla38` (2026-12-03 설치, CPU에서 import만 확인)

경로 `/workspace/yujung/envs/dd_carla38` (Python 3.8.20, uv venv).
- DistillDrive `.venv`는 수정하지 않는다. `site-packages/zz_distilldrive_venv.pth`가 `.venv`의 site-packages를 읽기 전용으로 붙인다. 이 환경에 직접 설치한 패키지가 `.venv`보다 먼저 보이므로, `.venv`에 이미 있는 패키지는 옛 버전으로 덮지 않는다.
- 설치는 모두 `uv pip install --no-deps`, 하나씩.

| 패키지 | 요구 (leaderboard / scenario_runner requirements.txt) | 설치 전 보이던 버전 | 조치 → 최종 버전 |
|---|---|---|---|
| carla | (egg, py3.7) | - | PyPI 휠 cp38 설치 → **0.9.15** (12-03 앞서 설치) |
| numpy | 1.18.4 | 1.23.5 (.venv) | **설치 안 함** (DistillDrive 것 사용) |
| opencv-python | 4.2.0.32 | 4.8.1.78 (.venv) | **설치 안 함** (옛 버전으로 덮으면 DistillDrive cv2가 바뀜, import 문제 없음) |
| Shapely | 1.7.1 | 1.8.5 (.venv) | **설치 안 함** (같은 이유) |
| matplotlib | 무고정 | 3.5.2 (.venv) | 그대로 |
| requests | 무고정 | 2.28.1 (.venv) | 그대로 |
| pexpect | 무고정 | 4.9.0 (.venv) | 그대로 |
| psutil | 무고정 | 7.2.2 (.venv) | 그대로 |
| six | 무고정 | 1.17.0 (.venv) | 그대로 |
| dictor | 무고정 | - | 0.1.12 |
| ephem | 무고정 | - | 4.2.1 |
| networkx | 2.2 | - | 2.2 |
| py-trees | 0.8.3 | - | 0.8.3 |
| pygame | 무고정 | - | 2.6.1 |
| simple-watchdog-timer | 무고정 | - | 0.1.1 |
| tabulate | 무고정 | - | 0.9.0 |
| transforms3d | 무고정 | - | 0.4.2 |
| xmlschema | 1.0.18 | - | 1.0.18 |
| pydot | (py-trees 의존성) | - | 2.0.0 — import 에러로 추가, carla015와 같은 버전 |
| elementpath | (xmlschema 의존성) | - | 1.3.3 — import 에러로 추가, carla015와 같은 버전 |

- `uv pip check`는 numpy, pyparsing, setuptools, decorator가 없다고 나오지만, 이 검사가 `.pth`로 붙인 `.venv`를 안 보기 때문이다. 실제로는 `.venv`의 numpy 1.23.5, pyparsing 3.1.4, setuptools 75.3.4, decorator 5.3.1이 import된다.
- import 확인(PYTHONPATH = DistillDrive 루트, `$CARLA_ROOT/PythonAPI`, `$CARLA_ROOT/PythonAPI/carla`, `Bench2Drive/leaderboard`, `leaderboard/team_code`, `scenario_runner`. `run_evaluation.sh`의 py3.7 egg 경로는 빼야 함):
  - `leaderboard.leaderboard_evaluator`, `scenarios.scenario_manager`, `scenarios.route_scenario`, `autoagents.autonomous_agent`, `autoagents.agent_wrapper`, `envs.sensor_interface`, `utils.statistics_manager`, `utils.route_parser`, `srunner.scenariomanager.carla_data_provider`, `srunner.tools.route_manipulation`, `agents.navigation.global_route_planner`, `srunner.scenarios.*`·`leaderboard.scenarios.*` 전부 OK.
  - 같은 프로세스에서 torch 1.13.0+cu116, mmcv 1.7.1, mmdet 2.28.2, `projects.mmdet3d_plugin`, carla 0.9.15, `tools/carla/distilldrive_b2d_agent.py`(모듈 import만) OK.
- **opencv 4.8.1, Shapely 1.8.5를 고정 버전(4.2.0.32, 1.7.1) 대신 사용. 첫 실행에서 이미지 처리나 도형 관련 에러가 나면 이 차이를 먼저 확인.**
- CARLA 서버 연결, GPU, 실제 경로 실행은 아직 안 해 봄.

## 14. 모델 입력 키: agent가 다 채우는지 (2026-12-03 코드 확인 + CPU 전처리 시험)

추론 때 모델이 실제로 읽는 키만 추렸다(`projects/mmdet3d_plugin/models` 전체 grep). `gt_ego_fut_trajs/masks`, `gt_agent_fut_*`, `gt_map_*`, `ego_status`는 `self.training` 안 또는 손실에서만 읽고(`motion_planning_head.py:397-401`, `:817-838`), `focal`은 학습 때 depth branch에서만 쓴다(`distilldrive.py:85-86`). `ego_status`는 추론 때 입력이 아니라 모델이 예측한 이전 상태를 쓴다(`instance_queue.py:174`).

| 키 (Collect 이후) | 쓰는 곳 | nuScenes 평가 때 값 | agent에서 채우는 값 | CARLA에서 바로 얻을 수 있나 |
|---|---|---|---|---|
| `img` [1, 6, 3, 256, 704] | backbone | jpg 파일 6장(`mmcv.imread` BGR) → resize 0.44, crop(0, 140, 704, 396), normalize | CARLA 카메라 6대(1600x900, BGRA→BGR) → JPEG q20 왕복 → 같은 resize/crop/normalize | 예 |
| `projection_mat` [1, 6, 4, 4] | deformable 샘플링(`blocks.py:127`) | 캘리브레이션 `lidar2img` × resize/crop 행렬 | VAD의 B2D 고정 `lidar2img`(`vad_b2d_agent.py:106-131`) × 같은 resize/crop 행렬 | 예 (센서 배치가 고정이라 상수) |
| `image_wh` [1, 6, 2] | 위와 같음 | (704, 256) | `ResizeCropFlipImage`가 계산 → (704, 256) | 예 |
| `timestamp` | 시간 전파(`instance_bank.py:94-95`) | 실제 시각(초), 2Hz 키프레임 → 간격 0.5초 | `step / 20`, 10틱마다 추론 → 간격 0.5초 | 예 |
| `img_metas.T_global`, `T_global_inv` | 이전 프레임 인스턴스를 현재 좌표로 옮김(`instance_bank.py:103`, `instance_queue.py:66`) | nuScenes 위치 추정값(ego2global × lidar2ego) | GNSS → xy, 나침반 → yaw로 ego2world를 만들고 × B2D `lidar2ego`(VAD와 같음) | **간접** (아래 ①) |
| `gt_ego_fut_cmd` [1, 3] | 18개 후보 중 명령 고르기(`decoder.py:170`) | **정답 미래 궤적 끝점 x로 만든 값**(`nuscenes_converter.py:387-392`, 3초 뒤 좌우 2m) | route planner의 RoadOption → `CMD_MAP` | **뜻이 다름** (아래 ②) |
| (`ego_status`) | 추론 때 안 씀 | CAN bus | 안 채움 | 해당 없음 |

CPU 시험(가짜 이미지, GPU 없음): 위 3단계 + Collect를 통과하고 collate 후 모양이 위 표와 같음. `AUG_CONFIG` = resize 0.44, crop (0, 140, 704, 396)으로 데이터셋 test 분기(`nuscenes_3d_dataset.py:233`)와 같다. 카메라 순서(`CAMS`)도 nuScenes info와 같다(FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT).

**CARLA에서 바로 얻을 수 없거나 뜻이 다른 것**
- ① **자세(T_global)**: nuScenes는 위치 추정 결과를 쓰지만 SENSORS 트랙은 시뮬레이터 정답 자세를 쓸 수 없다. 제안: VAD처럼 GNSS + 나침반으로 만든다(구현됨). GNSS가 흔들리면 이전 프레임 정보를 옮길 때 오차가 생기므로, 첫 실행 로그에서 연속 프레임 간 이동량이 속도 × 0.5초와 맞는지 본다.
- ② **명령(gt_ego_fut_cmd)**: nuScenes 학습·평가 명령은 정답 미래 궤적에서 만든 값이라 사실상 "3초 뒤 2m 이상 옆으로 가는지"다. CARLA 명령은 경로상 다음 교차로/차선 변경 지시라서 뜻이 다르다(예: 교차로 30m 전부터 LEFT가 나오면 아직 직진 중인데 좌회전 후보를 고름). 제안: 첫 실행은 그대로 `CMD_MAP`을 쓰고 로그에 원래 RoadOption과 매핑값을 남긴다(구현됨). B2D로 다시 학습할 때 info의 명령을 같은 `CMD_MAP`으로 만들면 학습과 평가의 뜻이 같아진다(9.1). nuScenes 가중치 E로 돌리는 첫 실행에서는 이 차이로 회전 장면 성능이 나쁠 수 있음을 감안한다.
- ③ **이미지 도메인**: nuScenes 실사진 대신 CARLA 렌더링, 카메라 배치·화각도 다름(5절). 첫 실행은 동작 확인용이라 그대로 간다.

## 15. CARLA 첫 실행 계획 (아직 실행 안 함, 실행 전 사용자 확인 필요)

**목표**: 운전을 잘하는지가 아니라, **agent가 에러 없이 경로 끝까지(또는 시간 초과까지) 돌고 leaderboard가 점수(Driving Score, Route Completion, 벌점)를 계산해서 결과 json을 쓰는지** 확인.

| 항목 | 값 |
|---|---|
| 환경 | `/workspace/yujung/envs/dd_carla38` (13절) |
| 코드 | `exp/carla-smoke-test`를 **메인 DistillDrive 폴더에서 체크아웃**해서 실행. 빌드된 커스텀 연산 `projects/mmdet3d_plugin/ops/deformable_aggregation_ext.cpython-38-x86_64-linux-gnu.so`가 메인 폴더에만 있음(git 추적 안 됨, 임시 worktree에서는 plugin import 실패). 지금 메인 폴더는 `language-v72-labels` 브랜치라 체크아웃 전에 확인 필요 |
| 가중치 | E 시드 0: `work_dirs/recover_stage2_distribution_det6_map4/iter_21096.pth` + `tools/carla/configs/e_det6_map4.py` |
| 지도 / 경로 | Town01, `Bench2Drive/leaderboard/data/bench2drive220.xml`의 route **28035**(T_Junction, waypoint 25개, Town01 4개 중 가장 짧음). 이 route 하나만 담은 xml을 `tools/split_xml.py` 또는 직접 잘라서 `work_dirs/carla/route_28035.xml`로 만든다 |
| 포트 | CARLA RPC **2000**, Traffic Manager **8000**(스모크 시험과 같음). evaluator가 `find_free_port`로 비어 있는 포트를 찾아 올림(`leaderboard_evaluator.py:202`) |
| GPU | `CUDA_VISIBLE_DEVICES=0`, `--gpu-rank=0` |
| 예상 GPU 메모리 | CARLA만 약 6.3GB(스모크 시험 `smoke_test_result.json`). E 단독 추론 메모리는 이전 측정값이 저장돼 있지 않음(동시 측정은 로딩과 겹쳐 신뢰도 낮음, 아래 참고). 추정: E 추론 3~5GB → **합계 약 10~12GB**, 3090 24GB 안 (추정) |
| 예상 시간 | 서버 기동 대기 30초(`:207`) + 모델 로딩 + 경로 주행. 시나리오 상한 4,000틱 = 시뮬레이션 200초 |
| 결과 | `--checkpoint=work_dirs/carla/first_run/result.json`, `SAVE_PATH=work_dirs/carla/first_run/` (agent 로그 `distilldrive_agent_log.json`) |

**실행 명령 (초안, `/workspace/yujung/Bench2Drive`에서)**
```bash
export CARLA_ROOT=/workspace/simulator/CARLA/0.9.15
export PYTHONPATH=/workspace/yujung/DistillDrive:$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla:leaderboard:leaderboard/team_code:scenario_runner
#   ^ run_evaluation.sh의 py3.7 carla egg 경로는 넣지 않는다 (dd_carla38의 carla 0.9.15 휠을 써야 함)
export SCENARIO_RUNNER_ROOT=scenario_runner LEADERBOARD_ROOT=leaderboard CHALLENGE_TRACK_CODENAME=SENSORS
export IS_BENCH2DRIVE=True SAVE_PATH=/workspace/yujung/DistillDrive/work_dirs/carla/first_run
export DD_INFER_EVERY=10 DD_PLAN2=0 DD_JPEG_QUALITY=20 DD_HOLD_MODE=raw
D=/workspace/yujung/DistillDrive
CUDA_VISIBLE_DEVICES=0 /workspace/yujung/envs/dd_carla38/bin/python leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes=$D/work_dirs/carla/route_28035.xml --repetitions=1 --track=SENSORS \
  --checkpoint=$SAVE_PATH/result.json --agent=$D/tools/carla/distilldrive_b2d_agent.py \
  --agent-config="$D/tools/carla/configs/e_det6_map4.py+$D/work_dirs/recover_stage2_distribution_det6_map4/iter_21096.pth" \
  --debug=0 --resume=False --port=2000 --traffic-manager-port=8000 --gpu-rank=0
```

**실행 전 확인 (사용자에게 확인받기)**
1. `nvidia-smi`로 GPU 사용량, 다른 사람의 CARLA 프로세스(`ps -eo user,pid,args | grep CarlaUE4`)가 있는지 본다.
2. **주의**: evaluator는 에러로 끝나면 `-graphicsadapter=0`이 들어간 프로세스를 사용자 구분 없이 `kill -9`하려고 한다(`leaderboard_evaluator.py:500-503`). 권한상 다른 사람 프로세스는 죽지 않겠지만, 같은 GPU에서 내 다른 CARLA가 돌고 있으면 같이 죽는다. `tools/clean_carla.sh`는 `killall -9 -r CarlaUE4-Linux`라서 쓰지 않는다.
3. 메인 DistillDrive 폴더를 `exp/carla-smoke-test`로 체크아웃해도 되는지(작업 중인 변경 없음 확인).
4. 결과를 볼 곳: `result.json`의 `_checkpoint.records[0]`(점수, 벌점, 상태), agent 로그의 `inferred` 간격(10틱), `raw_cmd`/`cmd`, 첫 몇 번의 `traj`가 앞쪽(y>0)을 향하는지.

## 16. CARLA 첫 실행 결과 (2026-12-03 12:30~12:36)

worktree `/workspace/yujung/DistillDrive_carla_wt`(exp/carla-smoke-test, 빌드된 `.so`와 `data/`는 메인 폴더로 심볼릭 링크), `tools/carla/run_first.sh`, Town01 route 28035(`tools/carla/routes/route_28035.xml`), E 시드 0. 결과: `work_dirs/carla/first_run/`(`result.json`, `distilldrive_agent_log.json`, `gpu_apps.csv`, `run.log`).

**목표 달성**: agent 에러 없이 끝까지 돌고 점수가 계산됨. evaluator 종료 코드 0, traceback 없음. route 상태 `Failed - TickRuntime`은 4,000틱(게임 200초) 상한에 걸린 것(`scenario_manager.py:182`)이지 agent 에러가 아님.

| 항목 | 값 |
|---|---|
| Driving Score / Route Completion / Infraction penalty | 17.31 / 79.31% (경로 120.8m) / 0.218 |
| 충돌 | 차량 2회(같은 차량), 펜스 1회 |
| 차선 이탈 | 6.47m (6.75%) |
| 신호·정지 표지 위반 | 0 |
| 시간 | 게임 200.05초 / 실제 305.3초 (비율 0.655) |
| GPU 메모리 최대 (1초 샘플) | CARLA 7,545MiB, E(python) 3,424MiB, 합계 약 11GB |
| 추론 1회 | 첫 번째 1,605ms(워밍업), 이후 평균 262ms (중앙값 261, p90 267, 최대 308) |
| 틱당 시간 | 추론 없는 틱 49ms, 추론 틱 311ms, 전체 평균 76ms. 추론 400회 모두 정확히 10틱 간격 |

- **행동**: 시간의 88%를 정지(speed < 0.1m/s, 최고 6.7m/s). 추론의 52%가 3초 이동 2m 미만 계획(중앙값 0.2m). 첫 궤적은 +y(앞)로 17m라 좌표 방향은 맞음. nuScenes 가중치를 그대로 쓴 결과라 성능 판단용 아님.
- **자세(GNSS + 나침반)**: 10틱(0.5초) 이동량 / (속도 × 0.5초) 중앙값 1.08(p5 0.47, p95 1.70). 정지 중에도 위치가 틱마다 중앙값 0.94m(p95 1.9m) 튐 → 틱 단위 이동량은 GNSS 잡음에 묻힘. 나침반은 정지 중 변화 0.0001°. 이동 방향과 나침반 방향 차이 중앙값 15.7°(p95 54°, 위치 잡음 탓으로 보임). 17절 참고.
- **명령**: LANEFOLLOW(4)→2가 3,276틱, RIGHT(2)→0이 724틱. step 246에서 목표점이 정면 28.7m인데 RIGHT가 나옴(14절 ②의 뜻 차이 실제 사례).
- **경고**: fsolve "iteration is not making good progress"(VAD와 같은 계산, 경로 추종은 정상), mmdet `pretrained` deprecated(동작 무관).
- 실행 전 확인: GPU 405MiB(guest 원격 데스크톱만), CarlaUE4 프로세스 없음(다른 사용자·yujung 모두), 포트 2000/8000 비어 있음. 실행 후 CARLA(PID 114637)는 evaluator가 종료 시 정리, 남은 프로세스 없음.

## 17. GNSS 잡음 (2026-12-03, 코드만 읽음)

| 질문 | 답 | 근거 |
|---|---|---|
| 리더보드 GNSS 센서에 잡음 설정이 있나 | **있음.** 위도·경도·고도 표준편차 0.000005°, 편향 0. 위도 0.000005° ≈ 0.56m라 첫 실행에서 본 틱당 약 0.9m 흔들림과 맞음. IMU에도 가속도·자이로 잡음(0.001, z 가속도 0.015)이 있고 나침반 잡음 설정은 없음 | `Bench2Drive/leaderboard/leaderboard/autoagents/agent_wrapper.py:207-213`(GNSS), `:220-226`(IMU) |
| Zoo VAD agent가 GNSS 잡음을 거르나 | **안 거름.** 매 틱 GNSS를 `gps_to_location`으로 바꿔 그대로 씀(can_bus 위치, ego2world, route planner) | `Bench2DriveZoo/team_code/vad_b2d_agent.py:284-292`, `:336-337`, `:375-379`; `team_code/planner.py:83-118`(route planner도 그대로) |
| B2D 학습 데이터의 자차 위치·자세는 정답인가 GNSS인가 | **둘 다 있음.** (a) `sensors.LIDAR_TOP.world2lidar` = lidar 액터의 `get_transform()` → **시뮬레이터 정답**. VAD 학습은 이걸로 `lidar2global`, 정답 궤적, 지도 자르기를 함. (b) anno의 `x`, `y`, `theta` = `tick_data['pos']`, `compass` → 이름상 GNSS(`_get_position`)·나침반 값. 데이터 수집에도 같은 GNSS 잡음 설정을 씀. 단, 공개된 `data_collect.py`에는 `tick_data['pos']`를 채우는 줄이 없어 (b)의 정확한 출처는 코드만으로 확정 못 함 | `Bench2Drive/tools/data_collect.py:1115-1121`(world2lidar), `:793-799`(x, y, theta), `:699-702`(`_get_position`), `:362-368`(수집 때 GNSS 잡음); `Bench2DriveZoo/mmcv/datasets/B2D_vad_dataset.py:180`(lidar2global ← world2lidar), `:160-161`(ego_yaw/translation ← anno) |
| 센서만 쓰는 필터(칼만 필터, 속도계·나침반 보정)가 규칙상 허용되나 | **허용으로 판단.** Bench2Drive 규칙은 "허용 센서 + 상위 명령만 입력"이고, SENSORS 트랙 허용 센서에 GPS, IMU, 속도계가 들어 있음. 이 센서값만으로 agent 안에서 계산하는 필터는 입력 제한에 걸리지 않음. 필터를 금지하는 명시 조항은 찾지 못함(명시적으로 허용한 문장도 없음) | `Bench2Drive/docs/anno.md:7`, `leaderboard/leaderboard/autoagents/autonomous_agent.py:54-55`, `agent_wrapper.py:40-49`(`SENSORS_LIMITS`) |

**뜻**: DistillDrive를 B2D로 학습하면 `T_global`은 (a) 정답 자세로 학습하게 되는데(VAD와 같은 구조), 평가 때는 잡음 있는 GNSS로 만든다. 학습–평가 차이를 줄이는 방법 후보: ① 평가 때 속도계 + 나침반(+IMU)으로 GNSS를 거르는 필터(예: 속도·방향으로 예측하고 GNSS로 보정하는 칼만 필터), ② 학습 때 `T_global`에 같은 크기의 잡음을 넣기. 첫 실행 로그(`distilldrive_agent_log.json`의 pos, speed, compass)로 필터를 오프라인에서 먼저 시험해 볼 수 있다.

### 17.1 오프라인 필터 시험 (2026-12-03, 첫 실행 로그, CPU만)

- 필터 (`tools/carla/gnss_filter.py`, `GnssKalman`): 위치 2차원 칼만 필터.
  - 예측: `p += speed × 0.05s × (sin c, −cos c)`. 속도계와 나침반만 쓴다.
  - 보정: GNSS로 보정하며, 측정 잡음은 축마다 0.56m.
  - 모델 잡음 proc_std는 0.05m/틱.
  - `pos` 좌표계(CARLA 왼손 좌표)에서 동작한다. 방향 식은 raw 로그의 heading 오차 중앙값(16°)이 16절 값과 같게 나오는 것으로 확인했다.
- 시험 스크립트는 `tools/carla/gnss_filter_offline.py <log.json>`이다. 첫 실행은 4,000틱이며 정지 구간 3,256틱, 주행 구간(0.5초 평균 속도 > 1m/s) 476틱이다.

| 지표 | 필터 전 (raw GNSS) | 필터 후 (proc_std 0.05) |
|---|---|---|
| 정지 중 틱당 위치 흔들림 중앙값 / p95 | 0.937m / 1.916m | **0.057m / 0.118m** |
| 0.5초 이동량 ÷ (속도×0.5s) 중앙값 [p5, p95] | 1.101 [0.471, 1.947] | **1.006 [0.786, 1.192]** |
| 0.5초 이동 방향 − 나침반 방향 중앙값 / p95 | 16.1° / 65.6° | **2.9° / 9.8°** |

proc_std 민감도 (정지 흔들림 중앙값, 방향 차 중앙값):
- 0.02: 0.023m, 1.4°
- 0.05: 0.057m, 2.9°
- 0.1: 0.112m, 4.4°
- 0.2: 0.210m, 6.5°

해석과 한계:
- 이동량 비율과 방향 차이는 필터가 속도·나침반으로 예측하므로 **일부는 구조상 좋아진다**. 실제 위치 정확도를 보여 주는 지표가 아니다.
- 첫 실행 로그에는 정답 위치가 없다. 그래서 agent에 `DD_LOG_GT_POSE=1`(정답 xy를 로그에만 기록하고 주행에는 쓰지 않음)을 넣었다. 18절 profile 실행 로그로 raw와 필터의 정답 위치 오차를 따로 잰다(17.3).
- 필터는 바퀴 미끄러짐이나 급가속이 없다고 가정한다. 충돌 같은 순간에는 GNSS 보정이 따라오는 데 몇 초가 걸린다(정상 상태 칼만 이득이 작음).

### 17.2 agent 옵션

- `DD_GNSS_FILTER=1`: `_pose`에서 GNSS 위치를 `GnssKalman.step(pos, speed, compass)` 결과로 바꾼다. 이 값이 route planner, target, `T_global` 모두에 들어간다. 로그에는 `raw_pos`를 추가로 남긴다. **기본은 끔**이며, 첫 실행과 profile 실행 모두 끈 상태다.
- `DD_LOG_GT_POSE=1`: `CarlaDataProvider.get_hero_actor().get_location()`의 x, y를 로그의 `gt_xy`에 기록한다. 평가 지표용이며 제어에는 쓰지 않는다.
- **정답 위치가 주행에 들어가지 않는지 코드 확인 (2026-12-03)**: 들어가는 곳이 없다.
  - `CarlaDataProvider`와 `gt_xy`는 agent 안에서 `run_step` 끝의 `if LOG_GT_POSE:` 블록에만 나온다. `grep -rn "gt_xy\|get_hero_actor\|CarlaDataProvider" tools/carla/`로 확인했다.
  - 이 블록은 `control`을 다 만든 뒤에 실행되고, 값은 `self.log[-1]["gt_xy"]`에만 저장된다. `return control` 직전이라 이번 틱 제어에도 다음 틱에도 영향이 없다.
  - 각 경로의 입력:
    - 모델 입력: `_infer`가 받는 것은 카메라 이미지, `cmd`, `T_global`, `self.step`뿐이다.
    - `T_global`: `_pose`에서 GNSS, 나침반, 속도계로만 만든다.
    - GNSS 필터: `GnssKalman.step(raw GNSS pos, speed, compass)`.
    - route planner와 target: `_pose`의 `pos`를 쓴다.
    - PID: `traj`, `speed`, `target`을 받는다.
    - `self.log`는 `destroy`에서 json으로 쓸 때만 읽힌다.
  - 오프라인 스크립트(`gnss_filter_offline.py`)는 `gt_xy`를 오차 계산에만 쓰고, 필터 입력에는 넣지 않는다.

### 17.3 정답 위치로 본 필터 효과 (18절 profile 실행 `work_dirs/carla/profile_run/` 로그, `DD_LOG_GT_POSE=1`, 필터는 꺼진 채 주행)

- raw GNSS와 정답 사이에는 **고정 오프셋**이 있다. 최소제곱으로 맞춘 값(`fixed_offset`)은 다음과 같다.
  - 세계 좌표 (−177.65, 0.01)m.
  - 차체 기준 안테나 위치 앞쪽 −1.36m, 옆 −0.07m.
- 두 오프셋의 출처:
  - 안테나 위치는 GNSS 센서 장착 x=−1.4m(`sensors()`)와 맞는다.
  - 세계 x 오프셋 −177.65m는 `gps_to_location`의 lat_ref/lon_ref 기준점에서 생긴다. fsolve가 "not making good progress" 경고를 냈고, Zoo VAD도 같은 계산이다.
- 이 오프셋이 문제 되지 않는 이유:
  - route planner는 같은 함수로 변환된 좌표를 쓰므로 서로 맞는다.
  - DistillDrive는 `T_global`을 프레임 사이 상대 변환(시간 정렬)에만 쓰므로 주행에는 영향이 없다고 본다.
  - 단, B2D 학습 데이터의 world2lidar(정답 세계 좌표)와 절대값을 섞어 쓰는 코드가 생기면 다시 확인해야 한다.
- 아래 오차는 이 고정 오프셋을 뺀 뒤 잰 값이다.

| 정답 위치 오차 | raw GNSS | 필터 proc_std 0.02 | **0.05 (기본)** | 0.1 |
|---|---|---|---|---|
| 정지 중 중앙값 / p95 | 0.652 / 1.359m | 0.085 / 0.179m | **0.135 / 0.284m** | 0.193 / 0.405m |
| 주행 중(>1m/s) 중앙값 / p95 | 0.679 / 1.287m | 0.080 / 0.269m | **0.118 / 0.272m** | 0.172 / 0.370m |
| 전체 최대 | 2.35m | 0.67m | 0.67m | 0.67m |

- **결론**: 필터를 쓰면 실제 위치 오차가 약 1/5로 줄고, 주행 중에도 늦게 따라가는 문제는 보이지 않는다. 이 route에서는 proc_std를 더 줄일수록 좋지만, 충돌이나 미끄러짐이 많은 route에서는 과신할 위험이 있어 기본값 0.05를 유지한다.
- 주행에 켤지(`DD_GNSS_FILTER=1`)는 B2D 학습 데이터 쪽 결정(17절 ①/②)과 함께 정한다. 이 profile 로그 기준 필터 전후 지표:
  - 정지 흔들림: 0.937 → 0.057m
  - 0.5초 이동량 비율 중앙값: 1.084 → 1.014
  - 방향 차 중앙값: 15.1 → 2.5°

## 18. 추론 262ms 나눠 재기 (계획 → 18.1에 결과)

**재는 구간** (`_infer` 안, 각 구간 앞뒤로 `torch.cuda.synchronize()` 후 `time.perf_counter()`):

| # | 구간 | 지금 코드 | 비고 |
|---|---|---|---|
| 1 | JPEG 왕복 | `jpeg_roundtrip` × 6장 (1600x900, q20) | CPU. `DD_JPEG_QUALITY=0`과 비교 |
| 2 | 전처리 | `self.pipeline(results)`: ResizeCropFlipImage(PIL resize/crop), NormalizeMultiviewImage, Adaptor, Collect | CPU |
| 3 | collate + GPU 전송 | `collate` + `scatter` | img 1×6×3×256×704 float32 ≈ 13MB |
| 4 | 모델 | `self.model(return_loss=False, ...)` | 필요하면 `extract_feat`(backbone+neck)과 head로 한 번 더 나눔 |
| 5 | 후처리 | `final_planning` 꺼내기, `to_positions`, (2안 자리) | CPU, 매우 작을 것으로 예상 |

**방법**
- agent에 `DD_PROFILE=1`일 때만 구간별 시간을 로그에 남기는 옵션을 넣는다(기본 꺼짐, 결과 동작은 그대로).
- 같은 route 28035로 1회 실행. 처음 3회는 워밍업이라 빼고 나머지의 평균·중앙값·p90.
- 비교 기준: nuScenes 데이터로 잰 E 추론(이전 feasibility 측정, repo 정밀도 약 91ms, 다만 그때는 matmul 패치 등 조건이 다를 수 있음). 모델 구간이 이보다 훨씬 크면 CARLA와 GPU를 같이 쓰는 영향(CARLA 렌더링과 경쟁)으로 본다.
- 확인할 가설: (a) CPU 쪽(JPEG + PIL resize 6장)이 큰 몫, (b) CARLA와 GPU 경쟁, (c) `InstanceQueue.prepare_motion` 원본 broadcast(900×900×256) 경로가 matmul 패치 없이 돌아서 느림(feasibility 기록상 matmul로 바꾸면 약 −10.6ms).

### 18.1 결과 (2026-12-03 12:51~12:56, `work_dirs/carla/profile_run/`)

- **조건**:
  - `RUN_NAME=profile_run DD_PROFILE=1 DD_LOG_GT_POSE=1 DD_GNSS_FILTER=0`. 나머지(route 28035, E 시드 0, INFER_EVERY 10, JPEG q20, HOLD raw)는 첫 실행과 같다.
  - 단, 코드에는 이번에 **matmul 패치(b13eb67)가 들어갔다**.
- **실행 전 확인**: GPU 411MiB(guest 원격 데스크톱 260MiB만), CarlaUE4 프로세스 없음, 포트 2000/8000 비어 있음.
- **실행 후**: evaluator 종료 코드 0, CARLA는 evaluator가 정리해서 남은 프로세스가 없다.
- **추론 시간**: 추론 400회 중 첫 회(워밍업)를 뺀 399회 기준.

| 구간 | 중앙값 | 평균 | p95 | 비율 |
|---|---|---|---|---|
| 1 JPEG 왕복 (6장 1600×900, q20, 인코딩+디코딩) | **118.4ms** | 119.2 | 124.0 | 47% |
| 2 전처리 (pipeline: resize/crop, normalize, adaptor, collect) | **60.6ms** | 61.1 | 62.9 | 24% |
| 3 collate + scatter (GPU 전송) | 1.7ms | 1.7 | 1.9 | 1% |
| 4 모델 forward | **68.8ms** | 69.1 | 70.1 | 27% |
| 5 후처리 | 0.0ms | 0.0 | 0.0 | 0% |
| 합계 (`t_infer_ms`) | 250.5ms | 251.9 | 258.4 | |

- **워밍업 1회**: 1,098ms(모델 859ms, collate 21ms). 첫 실행의 워밍업은 1,605ms였다.
- **틱당 시간**: 추론 없는 틱 47ms, 추론 틱 298ms. 첫 실행은 각각 49ms, 311ms였다.
- **가설 판정** (위 (a), (b), (c)):
  - (a) **맞음.** CPU 쪽(JPEG + 전처리)이 179ms로 71%를 차지한다.
    - JPEG 왕복은 평가를 학습 이미지 압축에 맞추려는 것이라 없애면 안 된다. 대신 줄일 수 있다:
      - `cv2.imencode/imdecode`를 스레드 6개로 병렬화한다.
      - resize를 먼저 하고 JPEG를 나중에 하는 식으로 순서를 바꾸는 방법은 학습과 달라져서 안 된다.
    - 전처리는 PIL resize 6장이 주된 부분으로 보인다. cv2 resize나 GPU resize로 바꿀 수 있다.
  - (b) **크지 않다.** 모델 forward는 69ms로, nuScenes에서 잰 약 91ms(repo 정밀도, 조건 다름)보다 오히려 작다. CARLA와 GPU를 같이 쓰는 영향은 뚜렷하지 않다.
  - (c) **패치 효과 확인.**
    - 합계 평균이 262 → 252ms로 줄었다. 이번에는 동기화를 4번 더 했는데도 줄었다. matmul 기록(약 −10.6ms)과 맞는다.
    - E 프로세스 GPU 메모리 최대도 3,424 → 2,632MiB로 줄었다(900×900×256 broadcast 제거). CARLA는 7,541MiB였다.
- **주행 결과** (참고, 같은 조건이어도 시뮬레이션이 결정적이지 않다):
  - DS 34.20 / RC 85.1% / penalty 0.402.
  - 위반: 펜스 충돌 1, 신호 위반 1, 경로 차선 이탈 12.0m(11.67%), 최저 속도 위반 15.
  - 상태 `Failed - TickRuntime`(4,000틱 상한), 정지 시간 79%.

### 18.2 전처리 병렬화 후 (2026-12-03 13:03~13:08, `work_dirs/carla/profile_fastprep/`)

- **변경** (`DD_FAST_PREP=1`, 기본 켬; agent만 수정):
  - 카메라 6장마다 JPEG 왕복 → `ResizeCropFlipImage._img_transform`(PIL) → `mmcv.imnormalize`를 스레드 6개에서 처리한다.
  - 그다음 남은 파이프라인 단계(Adaptor, Collect)를 실행한다.
  - cv2, PIL, cv2 normalize는 GIL을 풀어서 병렬로 돈다.
- **같은 결과인지 확인** (nuScenes 이미지 6장, CPU, 모델 직전 입력을 기존 경로와 비교):
  - `img`(1×6×3×256×704), `projection_mat`, `image_wh`, `timestamp`, `gt_ego_fut_cmd`, `img_metas`(T_global, T_global_inv, timestamp)가 모두 `torch.equal` / `array_equal` True다(비트 단위 동일).
  - 기존 경로의 float32 → `np.uint8` 왕복은 uint8 값에서 손실이 없어서, uint8로 바로 넘겨도 같다.
- **cv2/GPU resize를 쓰지 않은 이유**: nuScenes 6장에서 PIL bicubic 결과와의 픽셀 차이가 다음과 같아 "결과가 같아야 함" 조건을 못 맞춘다.

| resize | 평균 차이 | 최대 차이 | 다른 픽셀 비율 |
|---|---|---|---|
| cv2 INTER_CUBIC | 0.80 | 49 | 39.6% |
| cv2 INTER_LINEAR | 0.56 | 29 | 35.3% |
| cv2 INTER_AREA | 0.26 | 12 | 22.3% |
| torch bicubic antialias (GPU 가능) | 0.07 | 1 | 7.3% |

- 오프라인 CPU 측정(nuScenes 6장): 기존 154.5ms → 병렬 35.2ms.

**CARLA 실행 비교** (같은 route, `DD_PROFILE=1 DD_LOG_GT_POSE=1 DD_GNSS_FILTER=0`, 워밍업 제외 399회)

| 구간 (중앙값) | 18.1 (기존) | 18.2 (병렬) |
|---|---|---|
| JPEG + resize/crop + normalize | 118.4 + 약 56 | **33.8** (`jpeg_pipeline_par`) |
| 나머지 파이프라인 (Adaptor, Collect) | (pipeline 60.6에 포함) | 4.2 |
| collate + scatter | 1.7 | 2.3 |
| 모델 | 68.8 | 69.2 |
| **합계** | **250.5ms** (p95 258.4) | **112.8ms** (p95 121.5) |
| 추론 틱 / 추론 없는 틱 / 틱 평균 | 298 / 47 / 72.8ms | 161 / 48 / 60.0ms |
| 실제 실행 시간 (게임 200초) | 293.3초 | 242.2초 |

- 추론 시간이 55% 줄었고(−138ms), 이제 모델이 61%를 차지한다. GPU 메모리는 그대로다(E 2,632MiB, CARLA 7,543MiB).
- 주행 결과: DS 33.65 / RC 80.96% / penalty 0.42. 위반은 펜스 1, 신호 1, 차선 이탈 1, 최저 속도 14. 18.1(DS 34.20)과 비슷하지만, 같은 설정에서도 흔들림이 있어서(19절) 이 차이로 판단하지 않는다.
- 실행 전 확인: GPU 412MiB(원격 데스크톱만), CarlaUE4 없음, 포트 비어 있음.
- 실행 후: 내 CARLA는 evaluator가 정리했다. 종료 직후 다른 사용자(suhyun)의 CarlaUE4(RPC 포트 3000)가 새로 떴는데, 건드리지 않았다. 앞으로 실행 전에 포트 2000/8000 확인을 계속한다.

## 19. 평가 반복 계획: 같은 설정 3회 점수 흔들림 (아직 실행 안 함)

**목적**: route 1개를 완전히 같은 설정으로 3번 돌렸을 때 DS, RC, penalty가 얼마나 흔들리는지 잰다. 이후 설정 비교(필터 켬/끔, JPEG 등)에서 차이가 이 흔들림보다 커야 의미가 있다고 본다.

**이미 보인 흔들림** (참고, 설정이 완전히 같지는 않음):
- 첫 실행(matmul 패치 전)은 DS 17.31 / RC 79.3%, profile 실행(패치 후)은 DS 34.20 / RC 85.1%였다.
- 두 로그를 비교하면:
  - GNSS 값은 0~12틱에서 완전히 같다. 센서 잡음은 시드가 고정된 것으로 보인다.
  - 그런데 0틱의 첫 추론 궤적부터 최대 0.26m가 다르고, 속도는 13틱부터 갈라진다.
  - 원인 후보: (a) matmul 패치의 수치 차이(기록상 bit-exact지만 CARLA 입력에서는 미확인), (b) GPU 비결정성(cuDNN, atomics), (c) CARLA 렌더링의 비결정성(같은 틱의 이미지가 다를 수 있음).

**방법**
1. **설정**: 코드 커밋 하나를 고정한다. route 28035, E 시드 0, `DD_GNSS_FILTER=0`, `DD_FAST_PREP=1`, `DD_PROFILE=0`, `DD_LOG_GT_POSE=1`, `--traffic-manager-seed 0`(기본값). `CarlaDataProvider` 난수 시드 2000도 기본값이다.
   - 3회 모두 같은 명령을 쓰고 `RUN_NAME=repeat_{1,2,3}`만 다르게 한다.
   - CARLA는 매 실행 evaluator가 새로 띄우고 정리한다.
2. **순서**: 3회를 **연달아(순차)** 돌린다.
   - 동시에 돌리면 GPU 메모리는 들어가지만(10GB×2) 시간 비교와 CARLA끼리의 경쟁 때문에 조건이 달라진다.
   - 매 실행 전에 GPU, CarlaUE4, 포트를 확인한다.
3. **추가로 남길 것** (agent 로그 옵션, 기본 끔): 추론 틱의 카메라 이미지 해시(`DD_LOG_IMG_HASH=1`, 6장 md5)와 `final_planning`.
   - 갈라지는 첫 틱에서 이미지가 같은데 궤적이 다르면 원인은 모델(GPU) 쪽이고, 이미지부터 다르면 CARLA 렌더링 쪽이다.
4. **집계**:
   - DS, RC, penalty, 위반 종류별 개수의 평균, 표준편차, 최소~최대.
   - 처음 갈라지는 틱, 그리고 그때까지 궤적 최대 차이.
   - 주행 경로(gt_xy) 사이의 최대 거리.
   - 추론 시간 중앙값.
5. **판단 기준** (제안):
   - DS 범위(최대−최소)가 5점 미만이면, 설정 비교 때 route당 1회로도 큰 차이는 볼 수 있다고 본다.
   - 그 이상이면 설정마다 3회 이상의 평균을 쓰거나 route 수를 늘린다.
   - (b)가 원인이면 `torch.backends.cudnn.deterministic=True`로 1회 더 돌려 흔들림이 줄어드는지 본다. 이 옵션은 추론 시간이 늘 수 있다.

**예상 시간**
- 한 회: 게임 200초(4,000틱 상한). 전처리를 병렬화한 뒤 실제 약 242초이고(18.2), 여기에 CARLA 시작, 모델 로딩, 정리 약 30~60초가 더해져 **약 4.5~5분**.
- 3회 순차: **약 14~15분**. 실행 사이 확인까지 넣으면 약 17분.
- 주행이 4,000틱 전에 끝나거나 실패하면 더 짧아진다.
- 디스크는 실행당 로그(json) 약 수 MB이고, 이미지는 저장하지 않는다.

---

## 참고: 3번 시험(CARLA+E 동시 실행) 관련 메모
이번 측정에서 **CARLA "혼자" 구간과 E 모델 로딩이 타이밍상 겹쳐버려서, nvidia-smi 기준 절대 메모리 비교는 신뢰도가 낮음** (본문 결과표의 주석 참고). 다음에 다시 측정할 때는 CARLA가 완전히 안정된 뒤(E 프로세스를 아예 나중에 기동) baseline을 찍고, 그 다음 E를 띄우는 순서로 동기화를 더 엄격히 해야 함.
