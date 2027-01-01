<div align="center">

# ai_vision_lab

**「딥러닝과 엣지 AI」 교재 7~14장의 실습 코드와 실습 사진**

객체 탐지에서 시작해 자세 추정과 얼굴 인식까지, PC에서 익힌 AI를 Jetson Orin Nano에서 실행합니다.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-111F68)
![Jetson](https://img.shields.io/badge/Jetson_Orin_Nano-JetPack_6.2.3-76B900?logo=nvidia&logoColor=white)
![Use](https://img.shields.io/badge/용도-수업용-lightgrey)

[한눈에 보기](#한눈에-보기) · [장별 핵심 내용](#장별-핵심-내용) · [빠른 시작](#빠른-시작) · [실행 환경](#실행-환경) · [장별 실습 명령](#장별-실습-명령) · [잘 안 될 때](#잘-안-될-때) · [참고](#참고)

<br>

| Ⅰ부 · 객체 탐지<br>7 ~ 9장 | Ⅱ부 · 자세 추정<br>10 ~ 12장 | Ⅲ부 · 얼굴 인식<br>13 · 14장 |
|:---:|:---:|:---:|
| <img src="unit3_deploy_jetson/03_thumbs_project/expected_results/thumbs.jpg" width="230" alt="위는 올린 엄지를 Thumbs-up 0.89로, 아래는 내린 엄지를 Thumbs-down 0.84로 찾은 파인튜닝 모델의 예측 결과"> | <img src="unit4_pose_basics/expected_results/pose.jpg" width="230" alt="사람의 관절 점과 뼈대를 그린 자세 추정 결과"> | <img src="unit7_8_face_recognition/expected_results/face.jpg" width="230" alt="위는 두 얼굴에 네모와 번호를 그린 검출 결과, 아래는 같은 얼굴에 이름을 붙인 인식 결과"> |
| **무엇이 어디에** 있을까? | **어떤 자세**일까? | **누구**일까? |
| 파인튜닝한 모델이<br>엄지 방향을 구분 | 키포인트 17개를 찾아<br>점과 선으로 표시 | 얼굴을 찾고(위)<br>이름을 표시(아래) |

</div>

---

## 한눈에 보기

**엣지 AI**는 사진과 영상을 서버로 보내지 않고 **카메라가 연결된 장치 안에서 바로** AI를 실행하는 기술입니다. 이 교재는 그 장치로 Jetson Orin Nano를 씁니다.

실습 3부는 진행 순서가 같습니다. **PC나 Colab에서 원리를 익히고 → Jetson에서 웹캠으로 실시간 실행합니다.**

| 이 교재로 만드는 것 | 교재 |
|---|:---:|
| 공개 데이터셋으로 **파인튜닝한 나만의 객체 탐지 모델** | 8 · 9장 |
| TensorRT로 변환해 Jetson에서 **더 빠르게 실행되는 모델** | 9 · 12장 |
| 무릎 각도로 횟수를 세는 **스쿼트 카운터** | 12장 |
| 웹캠에 비친 사람을 알아보는 **얼굴 인식 출석부** | 14장 |

> **기초편(1 ~ 6장)** — JetPack 설치, 리눅스, GPIO, 카메라, OpenCV를 다룹니다. 이 저장소에는 코드가 없으므로 교재를 보며 실습합니다.

---

## 장별 핵심 내용

> **폴더의 unit 번호 + 6 = 교재의 장 번호** (예: unit1 → 7장, unit5_6 → 11 · 12장)<br>
> 폴더 이름을 누르면 그 장의 **파일 목록 · 실행 방법 · 기대 결과**가 나옵니다.

### Ⅰ부 · 객체 탐지

사진에서 물체의 **이름(클래스) · 위치(박스) · 신뢰도**를 찾습니다.

| 교&#8288;재 | 배우는 것 | 실습 | 폴더 | 장소 |
|:---:|---|---|---|---|
| **7&#8288;장** | **사전 학습 모델** – YOLO11은 사진 전체를 한 번에 보고 물체를 찾는다 | 사진 · 웹캠 · 동영상에서 물체 찾기 | [`unit1_yolo11_basics`](unit1_yolo11_basics/) | PC · Jetson |
| **8&#8288;장** | **파인튜닝** – 이미 배운 모델을 내 데이터로 더 학습시킨다 | 가위 · 바위 · 보 모델 `best.pt` 만들기 | [`unit2_rps_finetuning`](unit2_rps_finetuning/) | Colab |
| **9&#8288;장** | **TensorRT 변환** – 모델을 Jetson의 GPU에 맞게 바꾸면 빨라진다 | 모델 형식별 속도 비교, Thumbs-up/down 프로젝트 | [`unit3_deploy_jetson`](unit3_deploy_jetson/) | Jetson · Colab |

### Ⅱ부 · 자세 추정

사람의 **키포인트(관절 점) 17개**를 찾고, 그 좌표로 동작을 판단합니다.

| 교&#8288;재 | 배우는 것 | 실습 | 폴더 | 장소 |
|:---:|---|---|---|---|
| **10&#8288;장** | **키포인트** – 관절마다 번호 · 좌표 · 신뢰도가 나온다 | 좌표를 읽어 손을 들었는지 판단하기 | [`unit4_pose_basics`](unit4_pose_basics/) | PC |
| **11&#8288;장** | **실시간 처리** – 같은 모델을 Jetson의 GPU로 실행한다 | 웹캠 자세 추정, 사람 수 · FPS 표시 | [`unit5_6_pose_lab`](unit5_6_pose_lab/) | Jetson |
| **12&#8288;장** | **관절 각도** – 세 점의 좌표로 각도를 구한다 | 팔꿈치 각도 재기, 스쿼트 횟수 세기 | [`unit5_6_pose_lab`](unit5_6_pose_lab/) | Jetson |

### Ⅲ부 · 얼굴 인식

얼굴이 **어디에** 있는지 찾고(검출), 등록한 사람 가운데 **누구**인지 알아봅니다(인식).

| 교&#8288;재 | 배우는 것 | 실습 | 폴더 | 장소 |
|:---:|---|---|---|---|
| **13&#8288;장** | **얼굴 검출** – 얼굴의 위치와 눈 · 코 · 입의 점을 찾는다 | 사람 수 세기, 얼굴만 오려 저장하기 | [`unit7_8_face_recognition`](unit7_8_face_recognition/) | PC |
| **14&#8288;장** | **얼굴 임베딩** – 얼굴을 숫자 128개로 바꿔 거리가 가까우면 같은 사람으로 본다 | 이름표 붙이기, 웹캠 얼굴 인식, 출석부 | [`unit7_8_face_recognition`](unit7_8_face_recognition/) | PC → Jetson |

<details>
<summary><b>맨 위 폴더에 있는 파일</b></summary>

<br>

| 파일 | 하는 일 |
|---|---|
| `Dockerfile` | Jetson 실습용 Docker 이미지 `ultralytics-jetson:gui` 를 만듭니다 |
| `setup_container.sh` | 컨테이너를 처음 만들 때 `run_docker.sh` 가 한 번 자동으로 실행합니다 |
| `CREDITS.md` | 실습 사진의 출처를 적었습니다 |

`Dockerfile` 과 `setup_container.sh` 는 8(보충) · 9 · 11 · 12장의 Jetson 실습에서 함께 쓰므로 옮기거나 지우지 않습니다.

</details>

---

## 빠른 시작

처음이라면 아래 세 단계를 따라 합니다. PC에서 사진 속 물체를 찾는 **7장의 첫 실습**입니다.

> **준비물** — Git과 Miniforge. Miniforge 설치는 교재 7.2.2절에 있습니다.<br>
> 명령은 Windows는 **Miniforge Prompt**, macOS · Linux는 **터미널**에 입력합니다.

**1단계. 실습 코드 내려받기** (홈 폴더에서)

```bash
git clone https://github.com/Silla-UNIV-Edge-AI/ai_vision_lab.git
```

**2단계. 가상환경 만들기** (처음 한 번)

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
> **Jetson에서는 2단계를 그대로 실행하지 않습니다.** GPU를 쓰지 못하는 PyTorch가 설치됩니다. 교재 **7.2.4절**의 순서로 설치합니다.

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
| **7&nbsp;·&nbsp;10장** | PC (7장은 Jetson도 가능)<br>conda 가상환경 | `conda activate yolo11_env` | `(yolo11_env)` |
| **8장** | Google Colab<br>T4 GPU | 노트북 열기 | `Tesla T4` |
| **9&nbsp;·&nbsp;11&nbsp;·&nbsp;12장** | Jetson<br>Docker 컨테이너 | `./run_docker.sh` | `root@…` |
| **13&nbsp;·&nbsp;14장** | PC · Jetson<br>conda 가상환경 | `conda activate face_env` | `(face_env)` |

켜졌다는 표시는 터미널의 프롬프트 앞부분에 나옵니다. 8장은 `!nvidia-smi` 셀의 출력에서 확인합니다.

- **처음 설치하는 방법** — `yolo11_env` 는 [빠른 시작](#빠른-시작), Docker는 [9장의 Docker 준비](unit3_deploy_jetson/README.md#docker-설치와-이미지-만들기), `face_env` 는 [13 · 14장의 바로 시작하기](unit7_8_face_recognition/README.md#바로-시작하기)
- **Jetson에서 7장을 할 때** — 교재 7.2.4절대로 GPU용 `yolo11_env` 를 만듭니다.
- **Jetson 폴더 위치** — `run_docker.sh` 는 `~/ai_vision_lab` 에서만 동작합니다. 폴더를 홈 폴더에 그대로 둡니다.
- 장별 환경을 더 자세히 비교한 표는 교재 부록 B에 있습니다.

---

## 장별 실습 명령

배우는 장을 누르면 실행할 명령이 나옵니다. 경로는 모두 홈 폴더의 `ai_vision_lab` 을 기준으로 합니다.

<details>
<summary><b>7장 · 객체 탐지와 YOLO11 첫걸음</b> — PC · Jetson</summary>

```bash
conda activate yolo11_env
cd ai_vision_lab/unit1_yolo11_basics

python lab0_detect_simple.py       # 7.3.1절  세 줄로 해 보는 객체 탐지
python lab1_detect.py              # 7.3.2절  사진 4장 한 번에 탐지하기
python lab2_analyze.py             # 7.3.4절  결과를 숫자로 읽기
python lab3_options.py             # 7.5.1절  옵션 바꾸기 (conf · classes · imgsz)
python lab4_sources.py             # 7.5.2절  인터넷 사진
python lab4_sources.py webcam      # 7.5.2절  웹캠 (q 키로 종료)
python lab5_video_save.py          # 7.5.2절  동영상 (video.mp4를 먼저 넣어 둠)
python lab5_five_tasks.py          # 7.5.4절  다섯 가지 작업
```

자세히 → [unit1_yolo11_basics](unit1_yolo11_basics/)

</details>

<details>
<summary><b>8장 · 내 데이터로 YOLO 학습하기 (가위 · 바위 · 보)</b> — Google Colab</summary>

<br>

1. 학습 노트북을 Colab에서 엽니다 → [RPS_finetuning_step_by_step.ipynb 열기](https://colab.research.google.com/github/Silla-UNIV-Edge-AI/ai_vision_lab/blob/main/unit2_rps_finetuning/RPS_finetuning_step_by_step.ipynb)
2. **런타임 → 런타임 유형 변경 → T4 GPU** 를 고릅니다.
3. 왼쪽 열쇠 아이콘 **보안 비밀**에 `ROBOFLOW_API_KEY` 를 넣고 노트북 액세스를 켭니다. 키 발급은 교재 8.2.2절에 있습니다.
4. 셀을 위에서부터 **하나씩** 실행합니다. 셀 ②는 셀 ①이 안 될 때만 씁니다. 학습은 약 30 ~ 35분 걸립니다.
5. 마지막 셀 ⑭에서 `best.pt` 를 내려받아 9장에서 씁니다.

자세히 → [unit2_rps_finetuning](unit2_rps_finetuning/)

</details>

<details>
<summary><b>9장 · 학습한 모델 활용과 엣지 배포</b> — Jetson · Colab</summary>

<br>

USB 웹캠을 먼저 꽂습니다. Jetson에서 처음이라면 [Docker 설치와 이미지 만들기](unit3_deploy_jetson/README.md#docker-설치와-이미지-만들기)를 먼저 합니다.

```bash
cd ~/ai_vision_lab/unit3_deploy_jetson/01_reuse_model
./run_docker.sh                    # 컨테이너에 들어가기

# 아래는 컨테이너 안에서
python3 reuse_model_image.py       # 9.1.2절  사진 1장
python3 prepare_my_hand.py         # 9.1.3절  사진 3장을 한 창에
python3 reuse_model_webcam.py      # 9.1.4절  웹캠 (q 키로 종료)
exit                               # 나오기
```

이어서 아래 두 폴더의 실습을 합니다. 명령은 폴더 안내에 있습니다.

- `02_jetson_export` — 9.4절 TensorRT 변환과 속도 비교
- `03_thumbs_project` — 9.5절 응용 프로젝트 Thumbs-up/down (학습은 Colab, 예측은 Jetson)

자세히 → [unit3_deploy_jetson](unit3_deploy_jetson/)

</details>

<details>
<summary><b>10장 · 사람의 자세를 읽는 AI</b> — PC</summary>

```bash
conda activate yolo11_env          # 7장에서 만든 환경 그대로
cd ai_vision_lab/unit4_pose_basics

python lab1_first_pose.py          # 10.8.2절  실습 1       객체 탐지와 비교
python lab1_first_pose_cv.py       # 10.8.3절  실습 1-CV    결과를 창으로 보기
python lab2_keypoints.py           # 10.8.4절  실습 2       키포인트 17개의 좌표 읽기
python lab2_keypoints_cv.py        # 10.8.5절  실습 2-CV    모든 사람의 뼈대 그리기
python lab2b_pose_logic.py         # 10.8.6절  실습 2-B     손을 들었는지 판단하기
python lab2b_pose_logic_cv.py      # 10.8.7절  실습 2-B CV  판단 결과를 창으로 보기
```

자세히 → [unit4_pose_basics](unit4_pose_basics/)

</details>

<details>
<summary><b>11 · 12장 · 실시간 자세 추정과 동작 분석</b> — Jetson</summary>

```bash
cd ~/ai_vision_lab/unit5_6_pose_lab
./run_docker.sh                    # 9장과 같은 컨테이너에 들어가기

# 11장 (컨테이너 안에서)
python3 jetson_check.py            # 11.2.1절  GPU와 추론 시간 확인
python3 jetson_check_cv.py         # 11.2.2절  결과를 창으로 보기
python3 lab3_webcam.py             # 11.3절    실습 3    웹캠 실시간 자세 추정
python3 lab3b_realtime_info.py     # 11.4절    실습 3-B  사람 수 · 추론 시간 · FPS

# 12장 (컨테이너 안에서)
python3 angle.py                   # 12.1절    실습 4    세 점으로 각도 구하기
python3 lab5_arm_angle.py          # 12.2절    실습 5    팔꿈치 각도
python3 lab6_squat.py              # 12.3절    실습 6    스쿼트 횟수 세기
python3 lab7_tensorrt.py           # 12.4절    실습 7    TensorRT 변환 (몇 분 걸림)
python3 speed_compare.py           # 12.4절    속도 비교 (.engine 창은 q 키로 닫아야 표가 나옴)
exit
```

자세히 → [unit5_6_pose_lab](unit5_6_pose_lab/)

</details>

<details>
<summary><b>13 · 14장 · 얼굴을 찾고 알아보는 AI</b> — PC → Jetson</summary>

```bash
cd ai_vision_lab/unit7_8_face_recognition
conda env create -f environment.yml    # 13.2.3절  face_env 만들기 (처음 한 번)
conda activate face_env
python check_env.py                    # 13.2.5절  '모든 준비 완료!'가 나오면 성공

# 13장 – 얼굴 찾기
python lab0a_haar_face.py              # 13.3.4절  실습 0-A  사진 속 얼굴
python lab0b_haar_face_eye.py          # 13.3.5절  실습 0-B  얼굴 안의 눈
python lab0c_haar_webcam.py            # 13.3.6절  실습 0-C  웹캠 (q 키로 종료)
python lab1_find_faces.py              # 13.4절    실습 1    몇 명이 있을까
python lab2_landmarks.py               # 13.5절    실습 2    눈 · 코 · 입에 점 찍기
python lab3_crop_faces.py              # 13.6절    실습 3    얼굴만 오려 저장하기

# 14장 – 누구인지 알아보기
python lab4_compare.py                 # 14.1.2절  실습 4    같은 사람일까
python lab4_compare_cv2.py             # 14.1.4절  실습 4    OpenCV로 읽어 비교하기
python lab5_name_tag_cv2.py            # 14.2.2절  실습 5    이름표 붙이기
python lab5_name_tag_pil.py            # 14.2.3절  실습 5    한글 이름표
python lab6_webcam.py                  # 14.3절    실습 6    웹캠 얼굴 인식 (q 키로 종료)

# 미니 프로젝트 완성 코드
python smile_selfie.py                 # 14.5.2절  스마일 셀카
python attendance.py                   # 14.5.2절  얼굴 인식 출석부
```

**실습 7**(14.4절)은 Jetson에서 `lab6_webcam.py` 를 실행합니다. Miniforge 설치부터 시작하는 순서는 교재 14.4.1절에 있습니다.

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
| `.engine` 파일이 열리지 않음 | 만든 장치 · 환경에서만 열립니다. 실행할 장치에서 다시 변환합니다 |

장마다 자주 나오는 오류: [7장](unit1_yolo11_basics/README.md#잘-안-될-때) · [8장](unit2_rps_finetuning/README.md#잘-안-될-때) · [9장](unit3_deploy_jetson/README.md#잘-안-될-때) · [10장](unit4_pose_basics/README.md#잘-안-될-때) · [11 · 12장](unit5_6_pose_lab/README.md#잘-안-될-때) · [13 · 14장](unit7_8_face_recognition/README.md#잘-안-될-때)

---

## 참고

**실습 파일**

- **파일 맨 위 설명** — 대부분의 파일 맨 위에 준비물 · 실행 방법 · 기대 결과가 적혀 있습니다. 장 · 절 번호는 모두 교재의 번호입니다.
- **실습 번호** — Ⅱ부(10 ~ 12장)는 실습 1 ~ 7, Ⅲ부(13 · 14장)는 실습 0 ~ 7로 따로 셉니다.
- **모델 파일** — `yolo11n.pt` 는 unit1 폴더에, 학습을 마친 예시 모델 `best.pt` 는 unit2 · unit3 폴더에 들어 있습니다. `yolo11n-pose.pt` 처럼 폴더에 없는 모델은 처음 실행할 때 자동으로 내려받습니다(인터넷 필요).
- **데이터셋** — 8 · 9장의 학습 사진은 용량이 커서 넣지 않았습니다. 노트북이 Roboflow에서 직접 받습니다.
- **결과 숫자** — 신뢰도와 속도는 버전 · 장치에 따라 조금씩 다릅니다. 다시 실행하면 결과 폴더가 `predict-2`, `predict-3`으로 늘어납니다.

**동작을 확인한 환경**

| 구분 | 확인한 버전 |
|---|---|
| Docker 이미지 (9 · 11 · 12장) | Ultralytics 8.4.254 (JetPack 6용) · OpenCV 4.14 · TensorRT 10.7 |
| `face_env` (13 · 14장) | JetPack 6.2.3 · Python 3.10 · dlib 20.0.1 (CPU) · face_recognition 1.4.4 · OpenCV 4.14 |
| Colab 노트북 (8장 · 9.5절) | T4 GPU에서 실행한 결과가 노트북에 저장되어 있음 |

**사진 출처와 문의**

- **사진 출처** — [`CREDITS.md`](CREDITS.md) 와 [`img/CREDITS.md`](unit7_8_face_recognition/img/CREDITS.md) 에 있습니다. 실습 사진은 수업용이므로, 외부에 배포할 때는 원저작권을 확인합니다.
- **얼굴 사진** — 다른 사람의 사진은 **반드시 본인의 동의를 받은 뒤** 사용합니다.
- **코드 오류 · 개선 제안** — [Issues](../../issues) 에 올려 주십시오.
- **수업 문의** — 신라대학교 사범대학 컴퓨터교육과 「딥러닝과 엣지 AI」 담당 교수 (jhkim3217@gmail.com)
