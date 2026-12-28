# 10장 · 학습한 모델을 Jetson에서 실행하기

← 이전: [9장](../unit2_rps_finetuning/) | [처음 화면](../README.md) | 다음: [11장](../unit4_pose_basics/) →

9장에서 만든 `best.pt` 를 Jetson Orin Nano로 옮기고, TensorRT로 변환해 빠르게 실행합니다.

| 교재 | 실행하는 곳 | 환경 | 준비물 |
|:---:|---|---|---|
| 10.1 ~ 10.5절 | Jetson Orin Nano (10.5절 학습은 Colab) | Docker 컨테이너 | USB 웹캠 · 모니터 · 인터넷 |

[Docker 준비](#docker-설치와-이미지-만들기) · [실습하기](#실습하기) · [파일](#파일) · [엄지 프로젝트](#03_thumbs_project--엄지-올림--내림-프로젝트) · [컨테이너 사용법](#컨테이너-사용법) · [잘 안 될 때](#잘-안-될-때)

> **수업 전에 한 번 준비해 두세요.** 처음에는 이미지(약 7.6GB)와 추가 패키지를 내려받느라 오래 걸립니다. 아래 「Docker 설치와 이미지 만들기」를 마친 뒤 `./run_docker.sh` 를 한 번 실행하고, `>> 준비 완료` 가 나오면 `exit` 로 나옵니다.

---

## Docker 설치와 이미지 만들기

Jetson마다 **처음 한 번만** 합니다. 아래 명령에서 `gui` 가 보이면 이미 준비된 것이니 [실습하기](#실습하기)로 갑니다.

```bash
docker images ultralytics-jetson
```

**1. Docker 설치하기** — `docker --version` 이 버전을 보여 주면 건너뜁니다.

```bash
sudo apt update
sudo apt install -y docker.io nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker   # 컨테이너에서 GPU를 쓰도록 연결
sudo systemctl restart docker
sudo usermod -aG docker $USER                        # sudo 없이 docker 쓰기
sudo reboot                                          # 다시 켜져야 위 설정이 적용됨
```

`usermod` 명령을 실행하면 이 계정은 관리자와 같은 권한을 갖게 됩니다. 여러 사람이 함께 쓰는 장비라면 주의합니다.

**2. 설치 확인하기** — 다시 켜진 뒤 실행합니다.

```bash
docker run --rm hello-world          # Hello from Docker! 가 나오면 성공
docker info | grep -i runtimes       # nvidia 가 보이면 성공
```

**3. 이미지 만들기** — 약 7.6GB를 내려받습니다.

```bash
cd ~/ai_vision_lab
docker build -t ultralytics-jetson:gui - < Dockerfile    # 가운데 - 도 빠뜨리지 말 것
docker images ultralytics-jetson                         # gui 가 보이면 성공
```

JetPack · 모니터 · 웹캠 · 성능 모드는 교재 **부록 A**(수업 전 점검표)로 확인합니다.

---

## 실습하기

규칙은 하나입니다. **`./run_docker.sh` 로 컨테이너에 들어가 명령을 실행하고, `exit` 로 나옵니다.** USB 웹캠은 먼저 꽂아 둡니다.

**1. 저장한 모델 다시 쓰기** (10.1 · 10.2절)

```bash
cd ~/ai_vision_lab/unit3_deploy_jetson/01_reuse_model
cp ~/Downloads/best.pt .                 # 9장에서 받은 모델 (없으면 건너뛰기 – 예시 best.pt 가 있음)
chmod +x ../*/run_docker.sh              # 실행 권한 주기 (처음 한 번)
./run_docker.sh                          # 들어가기 → 프롬프트가 root@… 로 바뀜

python3 reuse_model_image.py             # 사진 1장 (아무 키로 종료)
python3 prepare_my_hand.py               # 사진 3장을 한 창에 (아무 키로 종료)
python3 reuse_model_webcam.py            # 웹캠 (q 키로 종료)
exit
```

**2. TensorRT로 변환하고 속도 비교하기** (10.3 · 10.4절)

```bash
cd ~/ai_vision_lab/unit3_deploy_jetson/02_jetson_export
cp ../01_reuse_model/best.pt .
sudo nvpmodel -m 2 && sudo jetson_clocks # 성능 모드 켜기 (번호는 교재 2.5.2절의 방법으로 확인)
./run_docker.sh

yolo export model=best.pt format=engine half=True imgsz=416      # 약 8 ~ 10분, 처음 한 번
yolo predict model=best.engine source=0 imgsz=416 show=True      # 웹캠 (q 키로 종료)
python3 speed_compare.py                                         # 세 형식의 속도를 표로 보기
exit
```

**3. 엄지 올림 · 내림 프로젝트** (10.5절) → [아래에서 자세히](#03_thumbs_project--엄지-올림--내림-프로젝트)

---

## 파일

**`01_reuse_model`** — 저장한 모델 다시 쓰기

| 파일 | 하는 일 | 교재 |
|---|---|---|
| `reuse_model_image.py` | 사진 1장 예측 | 10.1.2 |
| `prepare_my_hand.py` | 손 사진 3장을 한 창에 나란히 예측 | 10.1.3 |
| `reuse_model_webcam.py` | 웹캠 실시간 예측 | 10.1.4 |
| `colab_cli_commands.txt` | 학습 · 검증 · 추론을 명령 한 줄로 (Colab용) | 10.2 |

**`02_jetson_export`** — 변환과 속도 비교

| 파일 | 하는 일 | 교재 |
|---|---|---|
| `jetson_export_and_run.sh` | 성능 모드 → 변환 → 실행 → 속도 비교 명령 모음 (한 줄씩 복사) | 10.3 · 10.4 ③ |
| `speed_compare.py` | `.pt` · `.onnx` · `.engine` 의 속도를 재서 표로 보기 | 10.4 ③ |
| `timing_template.py` | 전처리 · 추론 · 후처리 시간을 나누어 재는 틀 | 10.4 ④ |

**`03_thumbs_project`** — 응용 프로젝트

| 파일 | 하는 일 | 교재 |
|---|---|---|
| `Thumbs_finetuning_step_by_step.ipynb` | 엄지 모델 학습 노트북 (Colab) | 10.5.2 ~ 10.5.4 |
| `predict.py` | 사진 · 웹캠 예측 | 10.5.5 |
| `run_examples.sh` | STEP 9 · 10의 명령 모음 (한 줄씩 복사) | 10.5.5 |
| `download_dataset.py` · `train.ipynb` · `requirements.txt` | (선택) Jetson에서 직접 학습할 때 | 10.5.5 |

`run_docker.sh` 는 폴더마다 같은 파일이 들어 있습니다(교재 10.1.1절). 9장 보충 · 12 · 13장의 것과도 같습니다.

---

## 03_thumbs_project – 엄지 올림 · 내림 프로젝트

9장과 같은 방법으로 학습하고, Jetson에서 예측합니다.

| 단계 | 하는 곳 | 하는 일 |
|:---:|---|---|
| **STEP 1 ~ 8** | Colab | [학습 노트북을 Colab에서 열어](https://colab.research.google.com/github/Silla-UNIV-Edge-AI/ai_vision_lab/blob/main/unit3_deploy_jetson/03_thumbs_project/Thumbs_finetuning_step_by_step.ipynb) 학습하고 `best_thumbs.pt` 내려받기 |
| **STEP 9** | Jetson | `best_thumbs.pt` 를 `best.pt` 로 복사하고 TensorRT로 변환 |
| **STEP 10** | Jetson | `predict.py` 로 사진 · 웹캠 예측 |

```bash
cd ~/ai_vision_lab/unit3_deploy_jetson/03_thumbs_project
cp ~/Downloads/best_thumbs.pt best.pt    # 내가 학습한 모델 (없으면 건너뛰기 – 예시 best.pt 가 있음)
./run_docker.sh

yolo export model=best.pt format=engine half=True imgsz=640 workspace=2   # 10분 이상, 처음 한 번
python3 predict.py my_photo.jpg --show   # 사진 → my_photo_result.jpg
python3 predict.py --webcam              # 웹캠 (q 키로 종료)
python3 predict.py --webcam --conf 0.15  # 놓치는 손이 많을 때
python3 predict.py --webcam --conf 0.7   # 엉뚱한 것을 잡을 때
exit
```

- **신뢰도 기준** — 기본값은 0.25입니다.
- **모델 고르기** — 지정하지 않으면 `best.engine` → `best.onnx` → `best.pt` 순서로 찾아 쓰고, 고른 파일을 첫 줄에 보여 줍니다.
- **내 사진으로 하기** — `my_photo.jpg` 를 내 손 사진으로 덮어씁니다. 처음에는 예시 사진이 들어 있습니다.
- **화면의 FPS** — 프레임 사이의 실제 시간으로 잰 값이라 웹캠 속도(보통 30)를 크게 넘지 않습니다.
- **학습 결과 비교** — 노트북에 Colab에서 실행한 결과가 저장되어 있습니다(20 epoch, 검증 mAP50 0.978 · mAP50-95 0.720).
- **데이터셋** — Roboflow Universe `mendeteksi-thumbs-up-thumbs-down / thumbs-up-thumbs-down-zobmd` 버전 3 (CC BY 4.0)

<details>
<summary><b>(선택) Jetson에서 직접 학습하기</b></summary>

<br>

메모리(8GB)가 빠듯하고 Colab보다 오래 걸립니다. 컨테이너 안에서 실행합니다.

```bash
export ROBOFLOW_API_KEY=내키
python3 download_dataset.py                # dataset/ 폴더 받기
jupyter notebook                           # Jetson 브라우저 http://localhost:8888 → train.ipynb (종료 Ctrl+C)
python3 predict.py --webcam
```

- 노트북의 마지막 셀이 `best.onnx` · `best.engine` 을 이 폴더로 복사합니다.
- `pip install -r requirements.txt` 는 호스트 conda 환경(교재 부록 C)에서만 실행합니다. 컨테이너에서는 실행하지 않습니다.

</details>

---

## 컨테이너 사용법

| 명령 | 입력하는 곳 | 뜻 |
|---|---|---|
| `./run_docker.sh` | Jetson 터미널 (실습 폴더) | 들어가기. 컨테이너가 없으면 만들고 들어감 |
| `exit` | 컨테이너 안 | 나오기. 컨테이너는 남아 있어 다음에는 바로 들어감 |
| `docker rm -f ai_vision` | Jetson 터미널 | 컨테이너 지우기. 다음에 들어갈 때 새로 만듦 (실습 파일은 그대로) |

- `sudo nvpmodel` · `sudo jetson_clocks` · `jtop` 은 **컨테이너 밖**(Jetson 터미널)에서 실행합니다.
- 들어갈 때 있던 폴더가 그대로 컨테이너의 작업 폴더가 됩니다.

<details>
<summary><b>컨테이너는 어떻게 만들어지나요?</b></summary>

<br>

- 이미지 이름은 `ultralytics-jetson:gui`, 컨테이너 이름은 `ai_vision` 입니다. `~/ai_vision_lab` 폴더가 컨테이너의 `/workspace` 로 연결됩니다.
- `run_docker.sh` 는 실습 폴더 · 웹캠 확인 → 화면 연결 → 컨테이너 만들기(처음 한 번) → 들어가기 → 나온 뒤 결과 파일의 소유자 되돌리기 순서로 동작합니다.
- 컨테이너를 처음 만들 때 `~/ai_vision_lab/setup_container.sh` 가 한 번 실행됩니다. ONNX Runtime 확인 · 교체, 결과 폴더 설정, roboflow · Jupyter Notebook 설치를 합니다(몇 분, 인터넷 필요).
- 예전 스크립트로 만든 컨테이너 `unit3` 가 남아 있으면 `docker rm -f unit3` 로 지워도 됩니다.

</details>

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `docker: command not found` | Docker가 없습니다 → [설치 1단계](#docker-설치와-이미지-만들기) |
| `permission denied` … `docker.sock` | `sudo usermod -aG docker $USER` 를 실행한 뒤 재부팅합니다 |
| `unknown or invalid runtime name: nvidia` | 설치 1단계의 `sudo nvidia-ctk …` 와 `sudo systemctl restart docker` 를 다시 실행합니다 |
| `Unable to find image 'ultralytics-jetson:gui' locally` | 이미지가 없습니다 → [설치 3단계](#docker-설치와-이미지-만들기) |
| `./run_docker.sh` 에서 `Permission denied` | `chmod +x run_docker.sh` 를 실행합니다 |
| `~/ai_vision_lab 안에서 실행하세요.` | 실습 폴더로 이동한 뒤 다시 실행합니다 |
| `USB 웹캠(/dev/video0)을 먼저 연결하세요.` | 웹캠을 꽂습니다. 번호가 0이 아니면 `run_docker.sh` 의 `CAM` 줄을 고치고 컨테이너를 지운 뒤 다시 들어갑니다 |
| 창이 뜨지 않음 (`cannot open display`) | SSH로 접속했다면 들어가기 전에 `export DISPLAY=:0` 처럼 Jetson 모니터의 값을 지정합니다 (모니터의 터미널에서 `echo $DISPLAY` 로 확인) |
| 처음 들어갈 때 "설치 실패"가 나옴 | 인터넷을 확인하고 컨테이너 안에서 `bash /workspace/setup_container.sh` 를 다시 실행합니다 |
| `best.engine` 이 열리지 않음 | 엔진은 만든 Jetson · 환경에서만 열립니다(컨테이너는 TensorRT 10.7, 부록 C의 conda는 10.3). 실행할 곳에서 다시 변환합니다 |
| 모델을 바꿨는데 결과가 그대로임 | `best.pt` 를 바꾸면 `best.engine` 도 다시 변환합니다 |

---

← 이전: [9장](../unit2_rps_finetuning/) | [처음 화면](../README.md) | 다음: [11장 · 사람의 관절 찾기](../unit4_pose_basics/) →
