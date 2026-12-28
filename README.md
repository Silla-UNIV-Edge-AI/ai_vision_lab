<div align="center">

# ai_vision_lab

**「딥러닝과 엣지 AI」 교재 8~15장의 실습 코드와 실습 사진**

사진 속 물체 찾기에서 시작해, 웹캠으로 동작을 분석하고 얼굴을 알아보는 엣지 AI까지 만듭니다.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-111F68)
![Jetson](https://img.shields.io/badge/Jetson_Orin_Nano-JetPack_6-76B900?logo=nvidia&logoColor=white)
![Use](https://img.shields.io/badge/용도-수업용-lightgrey)

[한눈에 보기](#한눈에-보기) · [장별 핵심 내용](#장별-핵심-내용) · [빠른 시작](#빠른-시작) · [실행 환경](#실행-환경) · [장별 실습 명령](#장별-실습-명령) · [잘 안 될 때](#잘-안-될-때)

<br>

| 1부 · 객체 탐지<br>8 ~ 10장 | 2부 · 자세 추정<br>11 ~ 13장 | 3부 · 얼굴 검출 및 인식<br>14 · 15장 |
|:---:|:---:|:---:|
| <img src="unit3_deploy_jetson/03_thumbs_project/expected_results/thumbs.jpg" width="230" alt="위는 올린 엄지를 Thumbs-up 0.89로, 아래는 내린 엄지를 Thumbs-down 0.84로 찾은 전이학습 모델의 예측 결과"> | <img src="unit4_pose_basics/expected_results/pose.jpg" width="230" alt="사람의 관절 점과 뼈대를 그린 자세 추정 결과"> | <img src="unit7_8_face_recognition/expected_results/face.jpg" width="230" alt="위는 두 얼굴에 네모와 번호를 그린 검출 결과, 아래는 같은 얼굴에 이름을 붙인 인식 결과"> |
| **무엇이 어디에** 있을까? | **어떤 자세**일까? | **누구**일까? |
| 내가 학습시킨 모델이<br>엄지 방향을 구분 | 관절 17개를 찾아<br>점과 선으로 표시 | 얼굴을 찾고(위)<br>이름을 표시(아래) |

</div>

---

## 한눈에 보기

**엣지 AI**는 사진과 영상을 인터넷 너머의 서버로 보내지 않고, **카메라가 연결된 장치 안에서 바로** AI를 실행하는 기술입니다. 이 저장소에서는 그 장치로 Jetson Orin Nano를 씁니다.

세 부 모두 진행 순서가 같습니다. **PC나 Colab에서 원리를 익히고 → Jetson에서 웹캠으로 실시간 실행합니다.**

| 이 과정을 마치면 할 수 있는 것 | 교재 |
|---|:---:|
| 공개 데이터셋으로 나만의 물체 탐지 모델을 **직접 학습**합니다 | 9 · 10장 |
| 학습한 모델을 TensorRT로 바꿔 Jetson에서 **더 빠르게 실행**합니다 | 10장 |
| 관절의 각도를 계산해 **스쿼트 횟수를 자동으로** 셉니다 | 13장 |
| 웹캠에 비친 사람을 알아보는 **얼굴 인식 출석부**를 만듭니다 | 15장 |

---

## 장별 핵심 내용

> **폴더의 unit 번호 + 7 = 교재의 장 번호** (예: unit1 → 8장, unit5_6 → 12 · 13장)<br>
> 폴더 이름을 누르면 그 장의 **파일 목록 · 실행 방법 · 기대 결과**가 나옵니다.

### 1부 · 객체 탐지

**물체의 이름(클래스) · 위치(박스) · 확신하는 정도(신뢰도)를 찾습니다.**

| 교재 | 핵심 내용 | 실습으로 하는 것 | 폴더 · 장소 |
|:---:|---|---|---|
| **8&#8288;장** | YOLO는 사진 전체를 한 번에 보고 물체를 찾는다 | 미리 학습된 YOLO11로 사진 · 웹캠에서 물체 찾기 | [`unit1_yolo11_basics`](unit1_yolo11_basics/)<br>PC · Jetson |
| **9&#8288;장** | **전이학습** – 이미 배운 모델을 내 데이터로 다시 학습시킨다 | 가위 · 바위 · 보 모델 `best.pt` 만들기 | [`unit2_rps_finetuning`](unit2_rps_finetuning/)<br>Colab |
| **10&#8288;장** | **TensorRT** – 모델을 Jetson의 GPU에 맞게 바꾸면 빨라진다 | 모델 형식별 속도 비교, 엄지 올림 · 내림 프로젝트 | [`unit3_deploy_jetson`](unit3_deploy_jetson/)<br>Jetson · Colab |

### 2부 · 자세 추정

**사람의 관절 17개를 찾고, 그 좌표로 동작을 판단합니다.**

| 교재 | 핵심 내용 | 실습으로 하는 것 | 폴더 · 장소 |
|:---:|---|---|---|
| **11&#8288;장** | 관절마다 번호 · 좌표 · 신뢰도가 나온다 | 관절 좌표를 읽어 손을 들었는지 판단하기 | [`unit4_pose_basics`](unit4_pose_basics/)<br>PC |
| **12&#8288;장** | 같은 모델을 Jetson의 GPU로 실시간 실행한다 | 웹캠 자세 추정, 사람 수 · FPS 표시 | [`unit5_6_pose_lab`](unit5_6_pose_lab/)<br>Jetson |
| **13&#8288;장** | 세 점의 좌표로 **관절 각도**를 구한다 | 팔꿈치 각도 재기, 스쿼트 횟수 세기 | [`unit5_6_pose_lab`](unit5_6_pose_lab/)<br>Jetson |

### 3부 · 얼굴 검출 및 인식

**얼굴이 어디에 있는지 찾고(검출), 등록한 사람 가운데 누구인지 알아봅니다(인식).**

| 교재 | 핵심 내용 | 실습으로 하는 것 | 폴더 · 장소 |
|:---:|---|---|---|
| **14&#8288;장** | **얼굴 검출** – 얼굴의 위치와 눈 · 코 · 입의 점을 찾는다 | 사람 수 세기, 얼굴만 오려 저장하기 | [`unit7_8_face_recognition`](unit7_8_face_recognition/)<br>PC · Jetson |
| **15&#8288;장** | **얼굴 임베딩** – 얼굴을 숫자 128개로 바꿔, 서로 가까우면 같은 사람으로 본다 | 이름표 붙이기, 웹캠 얼굴 인식, 출석부 | [`unit7_8_face_recognition`](unit7_8_face_recognition/)<br>PC · Jetson |

<details>
<summary><b>맨 위 폴더에 있는 파일</b></summary>

<br>

| 파일 | 하는 일 |
|---|---|
| `Dockerfile` | Jetson 실습용 Docker 이미지 `ultralytics-jetson:gui` 를 만듭니다 |
| `setup_container.sh` | 컨테이너를 처음 만들 때 `run_docker.sh` 가 한 번 자동으로 실행합니다 |
| `CREDITS.md` | 실습 사진의 출처입니다 |

`Dockerfile` 과 `setup_container.sh` 는 9(보충) · 10 · 12 · 13장의 Jetson 실습에서 함께 쓰므로 옮기거나 지우지 않습니다.

</details>

---

## 빠른 시작

처음이라면 아래 세 단계만 따라 하세요. PC에서 사진 속 물체를 찾는 **8장 첫 실습**입니다.

> **준비물** — Git과 Miniforge. Miniforge 설치는 교재 8.3.2절에 있습니다.<br>
> 명령은 Windows는 **Miniforge Prompt**, macOS · Linux는 **터미널**에 입력합니다.

**1단계. 코드 내려받기** (홈 폴더에서)

```bash
git clone https://github.com/Silla-UNIV-Edge-AI/ai_vision_lab.git
```

**2단계. 실습 환경 만들기** (처음 한 번)

```bash
conda create -n yolo11_env python=3.10 -y
conda activate yolo11_env
pip install ultralytics
```

**3단계. 첫 실습 실행하기**

```bash
cd ai_vision_lab/unit1_yolo11_basics
python lab1_detect.py
```

마지막 줄에 `결과 폴더 : …/runs/detect/predict` 가 나오면 성공입니다. 그 폴더를 열면 박스가 그려진 사진 4장이 있습니다.

> [!WARNING]
> **Jetson에서는 2단계를 그대로 실행하지 마세요.** GPU를 쓰지 못하는 PyTorch가 설치됩니다. 교재 **8.3.3절**의 순서로 설치합니다.

<details>
<summary><b>Git 없이 내려받기 · 최신 코드로 바꾸기</b></summary>

<br>

- **Git이 없을 때** — 이 페이지 위쪽의 **Code → Download ZIP**으로 받아 압축을 풉니다. 폴더 이름 `ai_vision_lab-main`을 `ai_vision_lab`으로 바꿔 홈 폴더에 둡니다.
- **최신 코드로 바꿀 때** — `ai_vision_lab` 폴더 안에서 `git pull`을 실행합니다.

</details>

---

## 실행 환경

장마다 켜야 하는 환경이 다릅니다. **터미널을 새로 열 때마다** 아래 명령으로 환경부터 켭니다.

| 교재 | 환경 | 켜는 방법 | 켜졌다는 표시 |
|:---:|---|---|---|
| **8&nbsp;·&nbsp;11장** | PC<br>conda 가상환경 | `conda activate yolo11_env` | `(yolo11_env)` |
| **9장** | Google Colab<br>T4 GPU | 노트북 열기 | `Tesla T4` |
| **10&nbsp;·&nbsp;12&nbsp;·&nbsp;13장** | Jetson<br>Docker 컨테이너 | `./run_docker.sh` | `root@…` |
| **14&nbsp;·&nbsp;15장** | PC · Jetson<br>conda 가상환경 | `conda activate face_env` | `(face_env)` |

켜졌다는 표시는 터미널의 프롬프트 앞부분에 나옵니다. 9장은 `!nvidia-smi` 셀의 출력에서 확인합니다.

- **처음 설치하는 방법** — `yolo11_env` 는 [빠른 시작](#빠른-시작), Docker는 [10장의 Docker 준비](unit3_deploy_jetson/README.md#docker-설치와-이미지-만들기), `face_env` 는 [14 · 15장의 바로 시작하기](unit7_8_face_recognition/README.md#바로-시작하기)
- **Jetson에서 8장을 할 때** — 교재 8.3.3절대로 GPU용 `yolo11_env` 를 만듭니다.
- **Jetson 폴더 위치** — `run_docker.sh` 는 `~/ai_vision_lab` 에서만 동작합니다. 폴더를 홈 폴더에 그대로 둡니다.
- 장별 환경을 더 자세히 비교한 표는 교재 부록 B에 있습니다.

---

## 장별 실습 명령

배우는 장을 누르면 실행할 명령이 나옵니다. 경로는 모두 홈 폴더의 `ai_vision_lab` 을 기준으로 합니다.

<details>
<summary><b>8장 · 미리 학습된 모델로 물체 찾기</b> — PC</summary>

```bash
conda activate yolo11_env
cd ai_vision_lab/unit1_yolo11_basics

python lab1_detect.py              # 사진 4장에서 물체 찾기
python lab2_analyze.py             # 결과를 숫자로 읽기
python lab3_options.py             # 옵션 바꿔 보기 (conf · classes · imgsz)
python lab4_sources.py             # 인터넷 사진
python lab4_sources.py webcam      # 웹캠 (q 키로 종료)
```

자세히 → [unit1_yolo11_basics](unit1_yolo11_basics/)

</details>

<details>
<summary><b>9장 · 가위 · 바위 · 보 모델 학습하기</b> — Google Colab</summary>

<br>

1. 학습 노트북을 Colab에서 엽니다 → [RPS_finetuning_step_by_step.ipynb 열기](https://colab.research.google.com/github/Silla-UNIV-Edge-AI/ai_vision_lab/blob/main/unit2_rps_finetuning/RPS_finetuning_step_by_step.ipynb)
2. **런타임 → 런타임 유형 변경 → T4 GPU** 를 고릅니다.
3. 왼쪽 열쇠 아이콘 **보안 비밀**에 `ROBOFLOW_API_KEY` 를 넣고 노트북 액세스를 켭니다. 키 발급은 교재 9.2.2절에 있습니다.
4. 셀을 위에서부터 **하나씩** 실행합니다. 셀 ②는 셀 ①이 안 될 때만 씁니다. 학습은 약 30 ~ 35분 걸립니다.
5. 마지막 셀 ⑭에서 `best.pt` 를 내려받아 10장에서 씁니다.

자세히 → [unit2_rps_finetuning](unit2_rps_finetuning/)

</details>

<details>
<summary><b>10장 · 학습한 모델을 Jetson에서 실행하기</b> — Jetson</summary>

<br>

USB 웹캠을 먼저 꽂습니다. Jetson에서 처음이라면 [Docker 설치와 이미지 만들기](unit3_deploy_jetson/README.md#docker-설치와-이미지-만들기)를 먼저 합니다.

```bash
cd ~/ai_vision_lab/unit3_deploy_jetson/01_reuse_model
./run_docker.sh                    # 컨테이너에 들어가기

# 아래는 컨테이너 안에서
python3 reuse_model_image.py       # 사진 1장
python3 prepare_my_hand.py         # 사진 3장을 한 창에
python3 reuse_model_webcam.py      # 웹캠 (q 키로 종료)
exit                               # 나오기
```

이어서 `02_jetson_export` (TensorRT 변환 · 속도 비교), `03_thumbs_project` (엄지 올림 · 내림 프로젝트)를 합니다.

자세히 → [unit3_deploy_jetson](unit3_deploy_jetson/)

</details>

<details>
<summary><b>11장 · 사람의 관절 찾기</b> — PC</summary>

```bash
conda activate yolo11_env          # 8장에서 만든 환경 그대로
cd ai_vision_lab/unit4_pose_basics

python lab1_first_pose.py          # 물체 탐지와 관절 찾기 비교
python lab2_keypoints.py           # 관절 17개의 좌표 읽기
python lab2b_pose_logic.py         # 손을 들었는지 판단하기
```

이름 끝에 `_cv` 가 붙은 파일은 결과를 창으로 바로 보여 줍니다.

자세히 → [unit4_pose_basics](unit4_pose_basics/)

</details>

<details>
<summary><b>12 · 13장 · 웹캠으로 동작 분석하기</b> — Jetson</summary>

```bash
cd ~/ai_vision_lab/unit5_6_pose_lab
./run_docker.sh                    # 10장과 같은 컨테이너에 들어가기

# 12장 (컨테이너 안에서)
python3 jetson_check.py            # GPU 확인 · 추론 시간
python3 jetson_check_cv.py         # 결과를 창으로 보기
python3 lab3_webcam.py             # 웹캠 실시간 자세 추정
python3 lab3b_realtime_info.py     # 사람 수 · FPS 표시

# 13장 (컨테이너 안에서)
python3 angle.py                   # 세 점으로 각도 구하기
python3 lab5_arm_angle.py          # 팔꿈치 각도
python3 lab6_squat.py              # 스쿼트 횟수 세기
python3 lab7_tensorrt.py           # TensorRT로 빠르게 (변환에 몇 분)
python3 speed_compare.py           # 속도 비교 (.engine 창은 q 키로 닫아야 표가 나옴)
exit
```

자세히 → [unit5_6_pose_lab](unit5_6_pose_lab/)

</details>

<details>
<summary><b>14 · 15장 · 얼굴을 찾고 알아보기</b> — PC → Jetson</summary>

```bash
cd ai_vision_lab/unit7_8_face_recognition
conda env create -f environment.yml    # 처음 한 번
conda activate face_env
python check_env.py                    # '모든 준비 완료!'가 나오면 성공

# 14장 – 얼굴 찾기
python lab0a_haar_face.py              # 이어서 lab0b_haar_face_eye.py · lab0c_haar_webcam.py
python lab1_find_faces.py              # 몇 명이 있을까
python lab2_landmarks.py               # 눈 · 코 · 입에 점 찍기
python lab3_crop_faces.py              # 얼굴만 오려 저장하기

# 15장 – 누구인지 알아보기
python lab4_compare.py                 # 같은 사람일까 (OpenCV로 읽기: lab4_compare_cv2.py)
python lab5_name_tag_cv2.py            # 이름표 붙이기 (한글: lab5_name_tag_pil.py)
python lab6_webcam.py                  # 웹캠 실시간 얼굴 인식 (q 키로 종료)
```

Jetson에서도 같은 파일과 명령을 씁니다. Miniforge 설치부터 시작하는 순서는 교재 15.4.1절에 있습니다.

자세히 → [unit7_8_face_recognition](unit7_8_face_recognition/)

</details>

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `ModuleNotFoundError` | 환경이 켜져 있는지 프롬프트를 확인합니다 → [실행 환경](#실행-환경) |
| 사진 · 모델 파일을 찾을 수 없음 | 그 장의 실습 폴더로 `cd` 한 뒤 다시 실행합니다 |
| `~/ai_vision_lab 안에서 실행하세요.` | Jetson의 실습 폴더로 이동한 뒤 `./run_docker.sh` 를 실행합니다 |
| `USB 웹캠(/dev/video0)을 먼저 연결하세요.` | 웹캠을 꽂고 `ls /dev/video*` 로 확인한 뒤 다시 실행합니다 |
| 결과 창이 뜨지 않음 | 모니터가 연결된 컴퓨터에서 실행합니다. Jetson에 SSH로 접속했다면 먼저 `export DISPLAY=:0` 처럼 모니터의 값을 지정합니다 |
| 웹캠 창이 닫히지 않음 | 창을 한 번 클릭하고 **영문 입력 상태**에서 `q` 키를 누릅니다 |
| `.engine` 파일이 열리지 않음 | 만든 장비 · 환경에서만 열립니다. 실행할 곳에서 다시 변환합니다 |

장마다 자주 나오는 오류: [8장](unit1_yolo11_basics/README.md#잘-안-될-때) · [9장](unit2_rps_finetuning/README.md#잘-안-될-때) · [10장](unit3_deploy_jetson/README.md#잘-안-될-때) · [11장](unit4_pose_basics/README.md#잘-안-될-때) · [12 · 13장](unit5_6_pose_lab/README.md#잘-안-될-때) · [14 · 15장](unit7_8_face_recognition/README.md#잘-안-될-때)

---

## 알아 두면 좋은 점

- **파일 맨 위 설명** — 실습 파일은 대부분 맨 위에 준비물 · 실행 방법 · 기대 결과가 적혀 있습니다. 장 · 절 번호는 모두 교재의 번호입니다.
- **실습 번호** — 자세 추정(11 ~ 13장)은 실습 1 ~ 7, 얼굴 검출 및 인식(14 · 15장)은 실습 0 ~ 7로 따로 셉니다.
- **모델 파일** — `yolo11n.pt` 는 unit1 폴더에, 학습을 마친 예시 모델 `best.pt` 는 unit2 · unit3 폴더에 들어 있습니다. `yolo11n-pose.pt` 처럼 폴더에 없는 모델은 처음 실행할 때 자동으로 내려받습니다(인터넷 필요).
- **데이터셋** — 9 · 10장의 학습 사진은 용량이 커서 넣지 않았습니다. 노트북이 Roboflow에서 직접 받습니다.
- **결과 숫자** — 신뢰도와 속도는 버전 · 장비에 따라 조금씩 다릅니다. 다시 실행하면 결과 폴더가 `predict-2` , `predict-3` 으로 늘어납니다.

<details>
<summary><b>동작을 확인한 환경</b></summary>

<br>

| 구분 | 확인한 버전 |
|---|---|
| Docker 이미지 (10 · 12 · 13장) | Ultralytics 8.4.254 (JetPack 6용) · OpenCV 4.14 · TensorRT 10.7 |
| `face_env` (14 · 15장) | JetPack 6.2.3 · Python 3.10 · dlib 20.0.1 (CPU) · face_recognition 1.4.4 · OpenCV 4.14 |
| Colab 노트북 (9장 · 10.5절) | T4 GPU에서 실행한 결과가 노트북에 저장되어 있음 |

</details>

---

## 사진 출처와 문의

- **사진 출처** — [`CREDITS.md`](CREDITS.md) 와 [`img/CREDITS.md`](unit7_8_face_recognition/img/CREDITS.md) 에 있습니다. 실습 사진은 수업용이므로, 외부에 배포할 때는 원저작권을 확인합니다.
- **얼굴 사진** — 다른 사람의 사진은 **반드시 본인의 동의를 받은 뒤** 사용합니다.
- **코드 오류 · 개선 제안** — [Issues](../../issues) 에 올려 주세요.
- **수업 문의** — 신라대학교 사범대학 컴퓨터교육과 「딥러닝과 엣지 AI」 담당 교수 (jhkim3217@gmail.com)
