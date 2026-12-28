# 12 · 13장 · 웹캠으로 동작 분석하기 (Jetson)

← 이전: [11장](../unit4_pose_basics/) | [처음 화면](../README.md) | 다음: [14 · 15장](../unit7_8_face_recognition/) →

11장의 관절 찾기를 Jetson의 GPU로 실시간 실행하고, 관절 각도로 스쿼트 횟수를 셉니다.

| 교재 | 실행하는 곳 | 환경 | 준비물 |
|:---:|---|---|---|
| 12.1 ~ 13.5절 | Jetson Orin Nano (JetPack 6) | 10장과 같은 Docker 컨테이너 | USB 웹캠 · 모니터 · 인터넷 |

[바로 시작하기](#바로-시작하기) · [실습 파일](#실습-파일) · [실습별 확인할 것](#실습별-확인할-것) · [잘 안 될 때](#잘-안-될-때)

---

## 바로 시작하기

10장을 하지 않았다면 [Docker 설치와 이미지 만들기](../unit3_deploy_jetson/README.md#docker-설치와-이미지-만들기)를 먼저 합니다.

**1. 준비 확인하기** (처음 한 번, Jetson 터미널)

```bash
cd ~/ai_vision_lab/unit5_6_pose_lab
ls /dev/video*              # /dev/video0 이 보이면 웹캠이 연결된 것
chmod +x run_docker.sh      # 실행 권한 주기
```

**2. 컨테이너에 들어가기** (실습할 때마다)

```bash
sudo nvpmodel -m 2 && sudo jetson_clocks    # 성능 모드 켜기 – 속도를 재기 전에
./run_docker.sh                             # 프롬프트가 root@…:/workspace/unit5_6_pose_lab# 로 바뀜
```

`-m 2` 는 보통 MAXN SUPER(최대 성능)의 번호입니다. 장비에 따라 다를 수 있으니 교재 2.5.2절의 방법으로 확인합니다.

**3. 실습하기** (컨테이너 안)

```bash
# 12장
python3 jetson_check.py            # GPU 확인 · 추론 시간
python3 jetson_check_cv.py         # 결과를 창으로 보기
python3 lab3_webcam.py             # 실습 3
python3 lab3b_realtime_info.py     # 실습 3-B

# 13장
python3 angle.py                   # 실습 4
python3 lab5_arm_angle.py          # 실습 5
python3 lab6_squat.py              # 실습 6
python3 lab7_tensorrt.py           # 실습 7 – 변환에 몇 분
python3 speed_compare.py           # 실습 7 – 속도 비교
exit                               # 나오기
```

---

## 실습 파일

키는 **결과 창을 클릭한 뒤** 누릅니다.

| 실습 | 파일 | 하는 일 | 끝내기 | 교재 |
|:---:|---|---|:---:|:---:|
| **첫 실행** | `jetson_check.py` | GPU 확인, 같은 사진을 5번 추론하며 시간 재기 → `result_jetson.jpg` | 저절로 | 12.2.1 |
| **첫 실행** | `jetson_check_cv.py` | 같은 확인을 하고 결과를 창으로 보기 | 아무 키 | 12.2.2 |
| **3** | `lab3_webcam.py` | 웹캠 실시간 자세 추정 | `q` | 12.3 |
| **3-B** | `lab3b_realtime_info.py` | 사람 수 · 추론 시간 · FPS · 코 좌표 표시 | `q` | 12.4 |
| **4** | `angle.py` | 세 점으로 각도를 구하는 함수 `get_angle(a, b, c)` | 저절로 | 13.1 |
| **5** | `lab5_arm_angle.py` | 오른쪽 팔꿈치 각도 (6 · 8 · 10번) | `q` | 13.2 |
| **6** | `lab6_squat.py` | 오른쪽 무릎 각도(12 · 14 · 16번)로 스쿼트 횟수 세기 | `q` | 13.3 |
| **7** | `lab7_tensorrt.py` | TensorRT 엔진으로 변환한 뒤 웹캠 실행 | `q` | 13.4 |
| **7** | `speed_compare.py` | `.pt` 와 `.engine` 의 속도 비교 | `.engine` 창에서 `q` | 13.4 |

- `lab5` 와 `lab6` 은 `angle.py` 를 불러 쓰므로 **같은 폴더**에 있어야 합니다.
- 관절의 왼쪽 · 오른쪽은 화면이 아니라 **사람 기준**입니다. 번호는 교재 11.3절에 있습니다.
- 결과 화면에는 박스 없이 **관절 점과 뼈대만** 나옵니다. 박스도 보려면 코드의 `boxes=False` 를 지웁니다.

---

## 실습별 확인할 것

**첫 실행 · `jetson_check.py`**
- `GPU 사용 가능: True` 와 GPU 이름(Orin)이 나옵니다.
- `찾은 사람 수: 4 명` 이면 PC와 같은 결과입니다.
- 1 ~ 2회차에는 준비 시간이 섞일 수 있습니다. **3 ~ 5회차**의 평균으로 11장 PC와 비교합니다.

**실습 3 · 5 · 6 · 7**
- 화면 왼쪽 위에 FPS가, 창 제목에 모델 이름이 나옵니다. 이 FPS는 전처리 + 추론 + 후처리 시간으로 계산한 값입니다.

**실습 3-B · `lab3b_realtime_info.py`**
- `Infer` 는 AI 계산 시간, `FPS` 는 카메라 읽기 · 화면 출력까지 포함한 전체 속도입니다.
- 코 좌표는 신뢰도가 0.5보다 클 때만 나옵니다.

**실습 4 · `angle.py`**
- `90.0` · `180.0` · `5.710593137499633` 이 차례로 나옵니다.

**실습 5 · `lab5_arm_angle.py`**
- 오른쪽 어깨 · 팔꿈치 · 손목이 화면에 다 들어와야 각도가 나옵니다(세 점의 신뢰도가 모두 0.5보다 클 때).

**실습 6 · `lab6_squat.py`**
- 무릎 각도가 **100° 미만**이면 `down`, 그 뒤 **160°를 넘게** 펴면 `up` 으로 바뀌며 1회를 셉니다.
- **오른쪽 옆모습**이 카메라를 향하게 서고, 발목까지 화면에 들어오게 합니다.

**실습 7 · `lab7_tensorrt.py`**
- 실행할 때마다 엔진을 새로 만듭니다(몇 분). 만든 엔진으로 웹캠만 다시 보려면 아래 명령을 씁니다(FPS는 나오지 않음).

```bash
yolo predict model=yolo11n-pose.engine source=0 show=True show_boxes=False
```

**실습 7 · `speed_compare.py`**
- `lab7_tensorrt.py` 를 **먼저 실행**해 엔진을 만들어 둡니다.
- `.pt` 창은 다 재면 저절로 닫힙니다. `.engine` 창은 **`q` 를 눌러 닫아야 표가 나옵니다.**
- 모델마다 처음 30프레임을 빼고 다음 200프레임의 평균을 냅니다. 측정 중에 `q` 를 누르면 그때까지 잰 값으로 평균을 냅니다.

| 표의 칸 | 뜻 |
|---|---|
| `inference` | 모델 추론 시간 |
| `total` | 전처리 + 추론 + 후처리 시간 (카메라 읽기 · 화면 출력은 빠짐) |
| `FPS` | 1000 ÷ `total` |
| `speedup` | `yolo11n-pose.pt` 보다 `total` 이 몇 배 빠른지 |

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `GPU 사용 가능: False` | 컨테이너 안(`root@…`)에서 실행했는지 확인합니다. 그래도 같으면 컨테이너를 다시 만듭니다 |
| `~/ai_vision_lab 안에서 실행하세요.` | `cd ~/ai_vision_lab/unit5_6_pose_lab` 으로 이동한 뒤 다시 실행합니다 |
| `USB 웹캠(/dev/video0)을 먼저 연결하세요.` | 웹캠을 꽂고 다시 실행합니다. 번호가 0이 아니면 아래 「카메라 번호 바꾸기」를 합니다 |
| 웹캠 창이 뜨지 않고 바로 끝남 | 카메라를 열지 못한 것입니다. 웹캠을 뺐다 꽂았다면 컨테이너를 다시 만듭니다 |
| 창이 뜨지 않음 (`cannot open display`) | SSH로 접속했다면 들어가기 전에 `export DISPLAY=:0` 처럼 Jetson 모니터의 값을 지정합니다 (모니터의 터미널에서 `echo $DISPLAY` 로 확인) |
| `No module named 'angle'` | `angle.py` 가 있는 이 폴더에서 실행합니다 |
| `… 파일이 없어 건너뜁니다` | `lab7_tensorrt.py` 를 먼저 실행해 모델 파일을 만듭니다 |
| `.engine` 이 열리지 않음 | 만든 장비 · TensorRT 버전에서만 열립니다. 실행할 곳에서 다시 변환합니다 |

**컨테이너 다시 만들기** — 카메라와 GPU는 컨테이너를 만들 때 연결됩니다. 실습 파일은 그대로 남습니다.

```bash
exit                       # 컨테이너에서 나오기
docker rm -f ai_vision     # 컨테이너 지우기
./run_docker.sh            # 다시 만들고 들어가기 (몇 분, 인터넷 필요)
```

<details>
<summary><b>카메라 번호 바꾸기</b></summary>

<br>

예를 들어 웹캠이 `/dev/video1` 이면 아래를 모두 1번으로 바꾼 뒤 컨테이너를 다시 만듭니다.

| 파일 | 바꿀 곳 |
|---|---|
| `run_docker.sh` | `CAM="/dev/video0"` |
| 실습 3 · 3-B · 5 · 6 | `cv2.VideoCapture(0)` |
| `lab7_tensorrt.py` | `source=0` |
| `speed_compare.py` | `0,   # 첫 번째 웹캠` 줄의 `0` |

</details>

---

← 이전: [11장](../unit4_pose_basics/) | [처음 화면](../README.md) | 다음: [14 · 15장 · 얼굴을 찾고 알아보기](../unit7_8_face_recognition/) →
