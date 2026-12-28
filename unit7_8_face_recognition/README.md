# 14 · 15장 · 얼굴을 찾고 알아보기

← 이전: [12 · 13장](../unit5_6_pose_lab/) | [처음 화면](../README.md)

사진과 웹캠에서 얼굴을 찾고, 등록한 사람 가운데 누구인지 알아봅니다.

| 교재 | 실행하는 곳 | 환경 | 준비물 |
|:---:|---|---|---|
| 14 · 15장 | PC → Jetson | conda `face_env` | 웹캠 (실습 0-C · 6 · 미니 프로젝트) |

[바로 시작하기](#바로-시작하기) · [실습 파일](#실습-파일) · [실습 사진](#실습-사진) · [설치 자세히](#설치-자세히) · [잘 안 될 때](#잘-안-될-때)

---

## 바로 시작하기

**1. 환경 만들기** (처음 한 번)

```bash
cd ai_vision_lab/unit7_8_face_recognition
conda env create -f environment.yml     # face_env 와 라이브러리를 한 번에 설치
```

Jetson에서도 같은 명령을 씁니다. Miniforge 설치부터 하는 순서는 교재 15.4.1절에 있습니다.

**2. 설치 확인하기**

```bash
conda activate face_env                 # 프롬프트 앞에 (face_env) 표시
python check_env.py                     # '모든 준비 완료!'가 나오면 성공
python webcam_test.py                   # 웹캠 화면이 뜨면 성공 (q 키로 종료)
```

`check_env.py` 의 dlib 줄은 `GPU(CUDA) 사용: False` 가 **정상**입니다. 이 실습은 CPU로 합니다.

**3. 실습하기** — 터미널을 새로 열 때마다 `conda activate face_env` 를 먼저 실행하고, 아래 표의 순서대로 `python 파일이름.py` 를 실행합니다.

---

## 실습 파일

창이 뜨는 실습은 사진이면 **아무 키**, 웹캠이면 **`q` 키**로 끝냅니다.

### 14장 – 얼굴 찾기

| 실습 | 파일 | 하는 일 | 교재 |
|:---:|---|---|:---:|
| **0-A** | `lab0a_haar_face.py` | Haar Cascade로 사진 속 얼굴 찾기 | 14.3.4 |
| **0-B** | `lab0b_haar_face_eye.py` | 얼굴 안에서 눈까지 찾기 | 14.3.5 |
| **0-C** | `lab0c_haar_webcam.py` | 웹캠으로 실시간 얼굴 찾기 | 14.3.6 |
| **1** | `lab1_find_faces.py` | 단체 사진의 사람 수 세기 | 14.4 |
| **2** | `lab2_landmarks.py` | 눈 · 코 · 입에 점 68개 찍기 | 14.5.2 |
| **3** | `lab3_crop_faces.py` | 얼굴만 오려서 저장하기 | 14.6 |

### 15장 – 누구인지 알아보기

| 실습 | 파일 | 하는 일 | 교재 |
|:---:|---|---|:---:|
| **4** | `lab4_compare.py` | 두 사진이 같은 사람인지 판별 | 15.1.2 |
| **4** | `lab4_compare_cv2.py` | OpenCV로 사진을 읽어 비교 | 15.1.4 |
| **5** | `lab5_name_tag_cv2.py` | 단체 사진에 영어 이름표 붙이기 | 15.2.2 |
| **5** | `lab5_name_tag_pil.py` | 한글 이름표 붙이기 (Pillow) | 15.2.3 |
| **6 · 7** | `lab6_webcam.py` | 웹캠 실시간 얼굴 인식 (7은 Jetson에서 실행) | 15.3.3 · 15.4 |

### 미니 프로젝트 (15.5절)

| 파일 | 하는 일 |
|---|---|
| `smile_selfie.py` | 웃으면 저절로 찍히는 셀카 (실습 0 응용) |
| `attendance.py` | 얼굴 인식 출석부 → `attendance.csv` (실습 6 응용) |

<details>
<summary><b>코드 읽는 법</b></summary>

<br>

- 파일 맨 위에 실습 번호 · 교재 위치 · 준비 · 실행 · 결과가 적혀 있습니다.
- 단계 번호 `# 1) # 2) …` 는 교재의 코드 설명 순서와 같습니다.
- 얼굴 좌표의 형식은 두 가지입니다.

| 쓰는 곳 | 좌표 순서 |
|---|---|
| Haar Cascade (실습 0) | `(x, y, w, h)` |
| face_recognition (실습 1부터) | `(top, right, bottom, left)` |

</details>

---

## 실습 사진

사진은 모두 `img` 폴더에 들어 있습니다.

| 폴더 | 사진 | 쓰는 실습 |
|---|---|---|
| `img/haar/` | `single.jpg` (한 사람), `group.jpg` (두 사람) | 0-A · 0-B |
| `img/known/` | `bill` · `steve` · `elon` · `messi` · `obama` · `biden` (.jpg) | 2 · 4 · 5 · 6 |
| `img/unknown/` | `messi2.jpg` (같은 사람일까?) | 4 |
| `img/groups/` | `team1.jpg` (4명), `team2.jpg` (11명), `bill-steve-elon.jpg`, `obama-biden.jpg` | 0-A 비교 · 1 · 3 · 5 |

**내 얼굴 등록하기** — `img/known/me.jpg` 로 내 사진을 넣고, 코드의 `known_people` 에 한 줄을 추가합니다. 정면을 보고 밝은 곳에서 혼자 찍은 사진이 좋습니다.

> [!IMPORTANT]
> 다른 사람의 사진은 **반드시 본인의 동의를 받은 뒤** 사용합니다. 사진 출처는 [`img/CREDITS.md`](img/CREDITS.md)에 있습니다.

---

## 설치 자세히

`environment.yml` 이 아래 라이브러리를 한 번에 설치합니다. 버전은 Jetson(JetPack 6.2.3)의 `face_env` 에서 확인한 것입니다.

| 라이브러리 | 버전 조건 | 확인한 버전 | 하는 일 |
|---|---|:---:|---|
| Python | `3.10` | 3.10.22 | 실행 환경 |
| dlib | **CPU 빌드** (`dlib=*=cpu*`) | 20.0.1 | 얼굴 찾기 · 68개 점 · 얼굴 임베딩 계산 |
| NumPy | – | 2.2.6 | 배열 계산 |
| Pillow | – | 12.3.0 | 사진 처리, 한글 이름표 |
| face_recognition | – | 1.4.4 | dlib을 쉽게 쓰게 해 주는 라이브러리 |
| setuptools | `<81` | 80.10.2 | `face_recognition_models` 에 필요 |
| opencv-python | `<5` | 4.14.0 | Haar Cascade, 웹캠, 화면 표시 |

<details>
<summary><b>버전 조건이 있는 이유</b></summary>

<br>

- **dlib은 CPU 빌드** — GPU(CUDA) 빌드가 설치되면 Jetson에서 `A call to cuDNN failed` 오류가 납니다.
- **setuptools 81 미만** — `face_recognition_models` 가 쓰는 `pkg_resources` 가 필요합니다.
- **OpenCV 5 미만** — OpenCV 5부터는 실습 0의 `cv2.CascadeClassifier` 가 빠져 있습니다.

</details>

<details>
<summary><b>이미 만든 환경 고치기</b></summary>

<br>

`GPU(CUDA) 사용: True` 로 나오면 dlib만 CPU 빌드로 바꿉니다.

```bash
conda install -n face_env -c conda-forge "dlib=*=cpu*"
```

pip 라이브러리가 빠졌거나 버전이 다르면 `face_env` 를 켠 상태에서 다시 설치합니다.

```bash
pip install face_recognition "opencv-python<5" "setuptools<81"
```

</details>

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `ModuleNotFoundError` | `conda activate face_env` 를 먼저 실행합니다 |
| `Please install face_recognition_models …` | `pip install "setuptools<81"` 을 실행합니다 |
| `module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5가 설치된 것입니다. `pip install "opencv-python<5"` 를 실행합니다 |
| `A call to cuDNN failed` (Jetson) | GPU용 dlib이 설치된 것입니다. `conda install -n face_env -c conda-forge "dlib=*=cpu*"` 를 실행합니다 |
| `IndexError: list index out of range` | 사진에서 얼굴을 찾지 못한 것입니다. 정면을 본 밝은 사진으로 바꿉니다 |
| 웹캠 화면이 안 뜸 | `VideoCapture(0)` 의 0을 1로 바꿔 봅니다 |
| 한글 이름이 `???` 로 깨짐 | `lab5_name_tag_pil.py` 를 씁니다 |
| `OSError: cannot open resource` | 한글 글꼴이 없습니다. Linux · Jetson은 `sudo apt install fonts-nanum` 을 실행합니다 |

---

**교재 실습의 마지막 장입니다. 수고하셨습니다!** 배운 기술을 합치는 종합 프로젝트는 교재 15.6절에 있습니다.

← 이전: [12 · 13장](../unit5_6_pose_lab/) | [처음 화면으로 돌아가 전체 흐름 복습하기](../README.md#수업-순서대로-따라-하기)
