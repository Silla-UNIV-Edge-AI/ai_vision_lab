# 7장 · 객체 탐지와 YOLO11 첫걸음

[처음 화면](../README.md) | 다음: [8장](../unit2_rps_finetuning/) →

미리 학습된 YOLO11 모델로 사진과 웹캠에서 물체를 찾습니다. 모델을 새로 학습하지 않습니다.

| 교재 | 실행하는 곳 | 환경 | 준비물 |
|:---:|---|---|---|
| 7.2 · 7.3 · 7.5절 | PC (Jetson도 가능) | conda `yolo11_env` | 웹캠 (`lab4_sources.py webcam` 에만) |

[바로 시작하기](#바로-시작하기) · [실습 파일](#실습-파일) · [기대 결과](#기대-결과) · [잘 안 될 때](#잘-안-될-때)

---

## 바로 시작하기

**1. 환경 만들기** (처음 한 번)

```bash
conda create -n yolo11_env python=3.10 -y
conda activate yolo11_env
pip install ultralytics
```

> [!WARNING]
> **Jetson에서는 위 설치 명령을 쓰지 마세요.** GPU를 쓰지 못하는 PyTorch가 설치됩니다. 교재 **7.2.4절**의 순서로 설치합니다.

**2. 실습하기** (터미널을 새로 열 때마다 여기부터)

```bash
conda activate yolo11_env              # 프롬프트 앞에 (yolo11_env) 표시
cd ai_vision_lab/unit1_yolo11_basics   # 실습 폴더로 이동

python lab0_detect_simple.py           # 세 줄로 첫 탐지
python lab1_detect.py                  # 사진 4장에서 물체 찾기
python lab2_analyze.py                 # 결과를 숫자로 읽기
python lab3_options.py                 # 옵션 바꿔 보기
python lab4_sources.py                 # 인터넷 사진
python lab4_sources.py webcam          # 웹캠 (결과 창에서 q 키로 종료)
python lab5_video_save.py              # 동영상 video.mp4 → output.mp4 (video.mp4를 먼저 넣어 둡니다)
python lab5_five_tasks.py              # 분류 · 탐지 · 분할 · 자세 추정 · 회전 객체 탐지
```

---

## 실습 파일

### 교재 실습

| 파일 | 하는 일 | 교재 |
|---|---|---|
| `lab0_detect_simple.py` 🖥️ | 세 줄 예제 – 사진 한 장을 탐지하고 결과를 창으로 보기 | 7.3.1 |
| `lab1_detect.py` | 사진 4장을 한 번에 예측하고, 박스를 그린 사진을 저장 | 7.3.2 |
| `lab2_analyze.py` | 사진마다 물체 개수를 세고, 박스의 신뢰도 · 좌표 꺼내기 | 7.3.4 |
| `lab3_options.py` | `classes` · `conf` · `imgsz` 옵션에 따른 박스 수 비교 | 7.5.1 |
| `lab4_sources.py` 🖥️ | 인터넷 사진 / `webcam` 을 붙이면 웹캠 실시간 탐지 | 7.5.2 |
| `lab5_video_save.py` 🖥️ | 동영상 `video.mp4` 를 한 장면씩 탐지해 `output.mp4` 로 저장. 동영상은 직접 찍어 넣습니다 | 7.5.2 |
| `lab5_five_tasks.py` | 모델 파일만 바꿔 다섯 가지 작업 실행 | 7.5.4 |

### 더 해 보기

| 파일 | 하는 일 |
|---|---|
| `lab1_detect_simple.py` 🖥️ | 사진 한 장의 물체 이름 · 신뢰도 · 위치를 출력하고 결과를 창으로 보기 |
| `lab3_options_img.py` 🖥️ | `lab3` 의 결과 사진을 창으로 하나씩 보기 (창을 클릭하고 아무 키 → 다음 사진) |
| `yolo11_pretrained_full.py` | `lab1` 과 `lab2` 를 한 파일로 합친 버전 |
| `zidane.jpg` · `boats.jpg` | 7.5.2 · 7.5.4의 예제 사진. 코드는 인터넷에서 받으므로, 인터넷이 안 될 때 주소 대신 파일 이름을 씁니다 |
| `terminal_commands.sh` | 설치 · 실행 · CLI 명령 모음 (한 줄씩 복사해서 사용, 교재 7.5.3 · 7.5.4) |

🖥️ 결과를 창으로 보여 주므로 **모니터가 연결된 컴퓨터**에서 실행합니다.

---

## 기대 결과

**`lab1_detect.py`** (예측 로그 제외)

```text
사진 : ['test1.jpg', 'test2.jpg', 'test3.jpg', 'test4.jpg']
클래스 수 : 80
0번, 63번 : person laptop
결과 폴더 : …/unit1_yolo11_basics/runs/detect/predict
```

**`lab2_analyze.py`**

```text
Results saved to runs/detect/predict-2
test1.jpg {'laptop': 1, 'mouse': 1, 'keyboard': 1, 'cell phone': 1}
test2.jpg {'giraffe': 1, 'zebra': 4}
test3.jpg {'sandwich': 2, 'dining table': 1, 'cup': 2, 'bowl': 1}
test4.jpg {'person': 2, 'horse': 1, 'truck': 1}

[test1.jpg 박스]
laptop     0.96  (148, 19) - (548, 336)
...
```

**`lab3_options.py`**

| 사진 | 옵션 | 결과 |
|---|---|---|
| test4 (사람만) | `conf=0.25` → `conf=0.5` | 2명 → 1명 |
| test2 | `imgsz=640` → `imgsz=1280` | 박스 5개 → 7 ~ 9개 |

신뢰도와 박스 수는 버전 · 장비에 따라 조금 다를 수 있습니다.

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `ModuleNotFoundError: No module named 'ultralytics'` | `conda activate yolo11_env` 를 먼저 실행합니다 |
| 사진을 찾을 수 없음 | `unit1_yolo11_basics` 폴더에서 실행합니다. `test_image_dir` 폴더가 없으면 `lab1_detect.py` 가 압축 파일을 자동으로 풉니다 |
| 결과 사진이 보이지 않음 | 다시 실행하면 `predict-2` 처럼 새 폴더에 저장됩니다. 실행할 때 출력되는 `결과 폴더` 를 확인합니다 |
| 결과 창이 뜨지 않음 | 모니터가 연결된 컴퓨터에서 실행합니다. SSH로 접속했다면 파일로 저장하는 `lab1_detect.py` 를 씁니다 |

---

[처음 화면](../README.md) | 다음: [8장 · 내 데이터로 YOLO 학습하기](../unit2_rps_finetuning/) →
