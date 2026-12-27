# 📘 12 · 13장 · YOLO11-pose Jetson 실습

> 교재 12.1 ~ 13.6 | 실행 환경: Jetson Orin Nano (JetPack 6) · Docker 컨테이너 · USB 웹캠

11장에서 PC로 해 본 자세 추정을 **Jetson Orin Nano**의 GPU로 옮겨, 웹캠으로 실시간 실행하고 관절 각도로 동작을 분석합니다.
11장 PC 기초 실습([`../unit4_pose_basics/`](../unit4_pose_basics/))을 먼저 해 두세요.

```text
12장  jetson_check → jetson_check_cv → lab3_webcam → lab3b_realtime_info
13장  angle → lab5_arm_angle → lab6_squat → lab7_tensorrt → speed_compare
```

---

## 1. 준비 (교재 12.1)

10장과 **같은 이미지 · 같은 컨테이너 · 같은 스크립트**(`run_docker.sh`)를 씁니다.
10장을 하지 않았다면 Docker 설치와 이미지 만들기([`../unit3_deploy_jetson/README.md`](../unit3_deploy_jetson/README.md) 2.1)를 먼저 하세요.

- **USB 웹캠** – 컨테이너에 들어가기 **전에** 꽂아 둡니다. 연결되어 있지 않으면 `run_docker.sh`가 안내 문구를 내고 멈춥니다.
- **모니터(DisplayPort)** – 결과 창은 Jetson에 연결된 모니터에 뜹니다.
- **인터넷** – `yolo11n-pose.pt`를 처음 한 번 자동으로 내려받습니다.

**① 처음 한 번 – 준비 확인** (Jetson 터미널)
```bash
cd ~/ai_vision_lab/unit5_6_pose_lab
ls /dev/video*              # /dev/video0 이 보이면 웹캠이 연결된 것
chmod +x run_docker.sh      # 실행 권한 주기
```

**② 매번 – 들어가서 실행하고 나오기**
```bash
sudo nvpmodel -m 2 && sudo jetson_clocks    # (Jetson 터미널) 성능 모드 켜기 – 속도를 재기 전에
./run_docker.sh                             # 들어가기 → 프롬프트가 root@…:/workspace/unit5_6_pose_lab# 로 바뀜
python3 jetson_check.py                     # (컨테이너 안) 실습 파일 실행
exit                                        # (컨테이너 안) 나오기
```
- `-m 2`는 보통 MAXN SUPER(최대 성능)의 번호입니다. 장비에 따라 다를 수 있으니 교재 2.5.2의 방법으로 먼저 확인하세요.
- `ai_vision` 컨테이너가 없으면 처음 들어갈 때 자동으로 만들고 추가 설치를 합니다(몇 분, 인터넷 필요).

---

## 2. 실습 파일

| 단계 | 파일 | 하는 일 | 결과 | 끝내기 | 교재 |
|---|---|---|---|---|---|
| 첫 실행 | `jetson_check.py` | GPU 확인, `bus.jpg`를 5번 추론하며 시간 재기 | 터미널 출력 + `result_jetson.jpg` | 저절로 끝남 | 12.2.1 |
| 첫 실행 (창) | `jetson_check_cv.py` | 같은 확인을 하고 결과를 창으로 보기 | `Jetson Pose` 창 | **아무 키** | 12.2.2 |
| 실습 3 | `lab3_webcam.py` | 웹캠 실시간 자세 추정 | `Pose` 창 | **q** | 12.3 |
| 실습 3-B | `lab3b_realtime_info.py` | 사람 수 · 추론 시간 · FPS · 첫 번째 사람의 코 좌표 표시 | `Pose Info` 창 | **q** | 12.4 |
| 실습 4 | `angle.py` | 세 점으로 각도를 구하는 함수 `get_angle(a, b, c)` | 터미널에 각도 3개 | 저절로 끝남 | 13.1 |
| 실습 5 | `lab5_arm_angle.py` | 오른쪽 팔꿈치 각도 (6 · 8 · 10번) | `Arm Angle` 창 | **q** | 13.2 |
| 실습 6 | `lab6_squat.py` | 오른쪽 무릎 각도(12 · 14 · 16번)로 스쿼트 횟수 세기 | `Squat Counter` 창 | **q** | 13.3 |
| 실습 7 | `lab7_tensorrt.py` | `.pt` → `.engine` 변환 후 웹캠 실행 | `yolo11n-pose.engine` + 웹캠 창 | **q** | 13.4 |
| 실습 7 (속도) | `speed_compare.py` | `.pt`와 `.engine`의 속도를 웹캠으로 재서 비교 | 웹캠 창 + 터미널에 표 | `.pt`는 저절로, `.engine`은 **q** | 13.4 |

그 밖의 파일: `run_docker.sh`(컨테이너 들어가기, 10장과 같은 파일), `bus.jpg`(예제 사진)

- 키는 **결과 창을 클릭한 뒤** 누릅니다.
- `lab5_arm_angle.py`와 `lab6_squat.py`는 `angle.py`를 불러 쓰므로 **같은 폴더**에 있어야 합니다.
- 실습 3 · 3-B · 5 · 6 · 7은 화면 왼쪽 위에 실시간 FPS(처리 속도, 3-B만 카메라 읽기 · 화면 출력까지 포함한 전체 속도)가, 창 제목에 `Arm Angle | yolo11n-pose.pt (PyTorch)`처럼 모델명이 나옵니다. `jetson_check_cv.py`는 사진 한 장이라 창 제목에 3~5회차 평균 FPS가 나옵니다.
- 관절 번호는 교재 11.3을 참고하세요. 왼쪽 · 오른쪽은 화면이 아니라 **사람 기준**입니다.

### 결과 그림에는 바운딩 박스가 없습니다
관절에 집중하도록 **관절 점과 뼈대만** 그립니다. 박스도 보려면 아래 옵션을 지웁니다.

| 파일 | 옵션 |
|---|---|
| `jetson_check.py` · `jetson_check_cv.py` · 실습 3 · 3-B · 5 · 6 · 7 · `speed_compare.py` | `boxes=False` |

---

## 3. 실습별 확인할 것

### 첫 실행 – `jetson_check.py`
- `GPU 사용 가능: True`와 GPU 이름(Orin)이 나와야 합니다.
- 1~2회차는 준비 시간이 들어가 느립니다. **3~5회차**의 추론 시간을 11장 PC와 비교합니다.
- `찾은 사람 수: 4 명`이면 PC와 같은 결과입니다.

### 실습 3-B – `lab3b_realtime_info.py`
- `Infer`는 AI 계산 시간, `FPS`는 카메라 읽기 · 그리기 · 화면 출력까지 포함한 전체 속도입니다.
- 코 좌표는 신뢰도가 0.5보다 클 때만 표시됩니다.

### 실습 4 – `angle.py`
```text
90.0
180.0
5.710593137499633
```

### 실습 5 – `lab5_arm_angle.py`
- 오른쪽 어깨 · 팔꿈치 · 손목의 신뢰도가 **모두 0.5보다 클 때만** 각도가 표시됩니다. 세 관절이 화면에 다 들어오게 하세요.

### 실습 6 – `lab6_squat.py`
- 무릎 각도가 **100° 미만**이면 `down`, `down`이었다가 **160° 초과**로 펴지면 `up`으로 바뀌며 1회를 셉니다.
- 오른쪽 다리를 보므로 **오른쪽 옆모습**이 카메라를 향하게 서고, 발목까지 화면에 들어오게 합니다.

### 실습 7 – `lab7_tensorrt.py` · `speed_compare.py`
1. `python3 lab7_tensorrt.py` – 실행할 때마다 엔진을 새로 만듭니다(몇 분). 이어서 뜨는 웹캠 화면의 왼쪽 위에 실시간 FPS가, 창 제목에 모델명이 나옵니다. 이미 만든 엔진으로 웹캠만 다시 보려면 아래 명령을 씁니다(FPS는 나오지 않음).
   ```bash
   yolo predict model=yolo11n-pose.engine source=0 show=True show_boxes=False
   ```
2. `python3 speed_compare.py` – 모델마다 처음 30프레임을 빼고 다음 200프레임의 평균을 냅니다. `.pt`는 다 재면 저절로 `.engine`으로 넘어가고, `.engine` 창은 측정이 끝나도 **q**를 누를 때까지 계속 나옵니다. **q**로 창을 닫으면 표가 나옵니다. 측정 중에 **q**를 누르면 그 모델의 측정만 일찍 끝납니다. 화면 왼쪽 위에는 `FPS 106.0`처럼 실시간 FPS(표의 `FPS`와 같은 계산)가, 창 제목에는 `yolo11n-pose.engine (TensorRT)`처럼 모델명이 나옵니다.

| 표의 칸 | 뜻 |
|---|---|
| `inference` | 모델 추론 시간 |
| `total` | 전처리 + 추론 + 후처리 시간 (카메라 읽기 · 화면 출력은 빠짐) |
| `FPS` | 1000 ÷ `total` |
| `speedup` | 표의 첫 줄(`yolo11n-pose.pt`)보다 `total`이 몇 배 빠른지 |

> `.engine` 파일은 **만든 장비와 TensorRT 버전에서만** 동작합니다. 다른 Jetson이나 conda 환경에서는 다시 변환하세요.

---

## 4. 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `GPU 사용 가능: False` | 컨테이너 안(`root@…`)에서 실행했는지 확인합니다. 그래도 같으면 컨테이너를 다시 만듭니다(아래) |
| `~/ai_vision_lab 안에서 실행하세요.` | `cd ~/ai_vision_lab/unit5_6_pose_lab`으로 이동한 뒤 다시 실행합니다 |
| `USB 웹캠(/dev/video0)을 먼저 연결하세요.` | 웹캠을 꽂고 다시 실행합니다. 카메라 번호가 0이 아니면 아래 **카메라 번호 바꾸기**를 합니다 |
| 웹캠 창이 뜨지 않고 바로 끝남 | 카메라를 열지 못한 것입니다. 웹캠을 뺐다 꽂았다면 컨테이너를 다시 만듭니다(아래) |
| 창이 뜨지 않음 (`cannot open display`) | SSH로 접속했다면 들어가기 전에 `export DISPLAY=:0`처럼 Jetson 모니터의 값을 지정합니다(모니터의 터미널에서 `echo $DISPLAY`로 확인) |
| `ModuleNotFoundError: No module named 'angle'` | `angle.py`가 있는 이 폴더에서 실행합니다 |
| `… 파일이 없어 건너뜁니다` (`speed_compare.py`) | `lab7_tensorrt.py`를 먼저 실행해 모델 파일을 만듭니다. |

**컨테이너 다시 만들기** – 카메라와 GPU는 컨테이너를 만들 때 연결됩니다.
```bash
exit                       # 컨테이너에서 나오기
docker rm -f ai_vision     # 컨테이너 지우기 (실습 파일은 그대로 남음)
./run_docker.sh            # 다시 만들고 들어가기 (몇 분, 인터넷 필요)
```

**카메라 번호 바꾸기** – 예를 들어 웹캠이 `/dev/video1`이면 아래를 모두 1번으로 바꾼 뒤 컨테이너를 다시 만듭니다.

| 파일 | 바꿀 곳 |
|---|---|
| `run_docker.sh` | `CAM="/dev/video0"` |
| 실습 3 · 3-B · 5 · 6 | `cv2.VideoCapture(0)` |
| `lab7_tensorrt.py` | `source=0` |
| `speed_compare.py` | `0,   # 첫 번째 웹캠` 줄의 `0` |

---

**다음 단계** → [`../unit7_8_face_recognition/`](../unit7_8_face_recognition/) · 14 · 15장 얼굴 인식 (PC → Jetson)
