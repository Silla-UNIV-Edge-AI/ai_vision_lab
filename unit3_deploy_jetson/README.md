# 📘 10장 · 학습한 모델 활용과 엣지 배포 — Jetson Orin Nano

> 교재 10.1 ~ 10.5 | 실행 환경: Colab + Jetson Orin Nano (Docker)

Jetson 공통 준비(JetPack 6 · DisplayPort 화면 · 웹캠 · 성능 모드)는 교재 **부록 A**(Jetson 수업 전 점검표)를 먼저 확인하세요.
이 폴더의 위치는 `~/ai_vision_lab/unit3_deploy_jetson` 이고, 절마다 하위 폴더(01 → 10.1 · 10.2절, 02 → 10.3 · 10.4절, 03 → 10.5절)에서 실습합니다.

---

## 1. 파일 한눈에 보기

| 폴더 / 파일 | 하는 일 | 교재 |
|---|---|---|
| `01_reuse_model/reuse_model_image.py` | 9장 best.pt 다시 불러와 사진 1장 예측 | 10.1.2 |
| `01_reuse_model/prepare_my_hand.py` | 손 사진 3장(my_hand_scissors · rock · paper)을 한 번에 예측해 한 창에 나란히 보기 | 10.1.3 |
| `01_reuse_model/reuse_model_webcam.py` | 9장 best.pt 로 웹캠 실시간 예측 | 10.1.4 |
| `01_reuse_model/colab_cli_commands.txt` | 학습 · 검증 · 추론을 CLI 한 줄로 (Colab) | 10.2 |
| `02_jetson_export/jetson_export_and_run.sh` | 성능 모드 → TensorRT FP16 변환 → .pt · .onnx · .engine 웹캠 추론 비교 → jtop | 10.3 · 10.4 ③ |
| `02_jetson_export/speed_compare.py` | .pt · .onnx · .engine 의 속도(추론 시간 · FPS)를 웹캠으로 재서 표로 보기 | 10.4 ③ |
| `02_jetson_export/timing_template.py` | 전처리 · 추론 · 후처리 구간별 시간 재기 (틀) | 10.4 ④ |
| `03_thumbs_project/` | 👍/👎 응용 프로젝트 (아래) | 10.5 |
| `run_docker.sh` | Docker 컨테이너(`ai_vision`)에 들어가기 – 9장 보충 · 10 · 12 · 13장 공용 (아래) | 10.1.1 · 10.6 |

---

## 2. Docker 컨테이너에서 실행 (`run_docker.sh`) — 교재 10.1.1

> **⏰ 수업 전에 한 번 실행해 두세요.** 처음에는 이미지(약 7.6GB)와 추가 패키지를 내려받느라 오래 걸립니다. 웹캠을 꽂고 인터넷에 연결한 상태에서 2.1의 이미지 만들기와 2.2의 `./run_docker.sh` 를 미리 한 번 실행하고, `>> 준비 완료` 가 나오면 `exit` 로 나옵니다. 그러면 수업에서는 `./run_docker.sh` 만 실행하면 됩니다.
> 준비되었는지 확인: `docker images ultralytics-jetson` 에 `gui`, `docker ps -a` 에 `ai_vision` 이 보이면 됩니다.

### 2.1 준비 — Docker 설치와 이미지 만들기 (Jetson마다 처음 한 번)
Jetson 터미널에서 실행합니다(인터넷 필요). `docker images ultralytics-jetson` 을 실행했을 때 `gui` 가 보이면 이미 준비된 것이니 2.2로 넘어가세요.

**① Docker 설치** — `docker --version` 이 버전을 보여 주면 이미 설치된 것이니 ②로 넘어가세요.
```bash
sudo apt update
sudo apt install -y docker.io nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker   # 컨테이너에서 GPU를 쓰도록 연결
sudo systemctl restart docker
sudo usermod -aG docker $USER                        # sudo 없이 docker 쓰기 (이 계정은 관리자 권한과 같아짐)
sudo reboot                                          # 다시 켜져야 위 설정이 적용됨
```

**② 설치 확인** — 다시 켜진 뒤 실행합니다.
```bash
docker run --rm hello-world          # Hello from Docker! 가 나오면 성공
docker info | grep -i runtimes       # nvidia 가 보이면 성공
```

**③ 이미지 만들기** — `~/ai_vision_lab/Dockerfile` 로 `ultralytics-jetson:gui` 를 만듭니다(약 7.6GB를 내려받아 오래 걸림).
```bash
cd ~/ai_vision_lab
docker build -t ultralytics-jetson:gui - < Dockerfile    # 가운데 - 도 빠뜨리지 말 것
docker images ultralytics-jetson                         # gui 가 보이면 성공
```

| 오류 메시지 | 해결 방법 |
|---|---|
| `docker: command not found` | Docker가 없음 → ① |
| `permission denied` … `docker.sock` | `sudo usermod -aG docker $USER` 를 실행한 뒤 재부팅 |
| `unknown or invalid runtime name: nvidia` | ①의 `sudo nvidia-ctk …` 와 `sudo systemctl restart docker` 를 다시 실행 |
| `Unable to find image 'ultralytics-jetson:gui' locally` | 이미지가 없음 → ③ |

### 2.2 컨테이너에 들어가기
각 폴더에 같은 `run_docker.sh` 가 들어 있습니다(9장 보충 `unit2_rps_finetuning`, 12 · 13장 `unit5_6_pose_lab` 의 것과도 같은 파일). 규칙은 하나입니다.
**`./run_docker.sh` 로 컨테이너에 들어간 뒤, 그 안에서 평소처럼 명령을 실행하고 `exit` 로 나옵니다.**
들어갈 때 있던 폴더가 그대로 컨테이너의 작업 폴더가 됩니다. USB 웹캠은 먼저 연결해 두세요.
```bash
cd ~/ai_vision_lab/unit3_deploy_jetson/01_reuse_model
cp ~/Downloads/best.pt .                 # Colab에서 받은 best.pt 복사 (9장 STEP 8)
chmod +x ../*/run_docker.sh              # 실행 권한 주기 (처음 한 번)
./run_docker.sh                          # 들어가기 → 프롬프트가 root@… 로 바뀌면 성공 (처음에는 준비하느라 몇 분)
python3 reuse_model_image.py             #   (컨테이너 안) 사진 1장 – 아무 키로 종료
python3 prepare_my_hand.py               #   (컨테이너 안) 사진 3장을 한 창에 – 아무 키로 종료
python3 reuse_model_webcam.py            #   (컨테이너 안) 웹캠 – q 종료
exit                                     # 나오기

cd ../02_jetson_export                   # sudo nvpmodel · jetson_clocks · jtop 은 컨테이너 밖(Jetson 터미널)에서
cp ../01_reuse_model/best.pt .           # 10.1절의 모델 가져오기
./run_docker.sh                          # 들어가기
yolo export model=best.pt format=engine half=True imgsz=416
yolo predict model=best.engine source=0 imgsz=416 show=True
python3 speed_compare.py                 # 세 형식의 속도를 재서 표로 보기
exit

cd ../03_thumbs_project                  # 학습은 Colab에서 (3절)
cp ~/Downloads/best_thumbs.pt best.pt    # Colab에서 받은 엄지 모델
./run_docker.sh                          # 들어가기 (아래는 모두 컨테이너 안)
yolo export model=best.pt format=engine half=True imgsz=640 workspace=2
python3 predict.py --webcam
exit
```
| 명령 | 입력하는 곳 | 뜻 |
|---|---|---|
| `./run_docker.sh` | Jetson 터미널 (실습 폴더) | 컨테이너에 들어가기 – 컨테이너가 없으면 만들고 들어감 |
| `exit` | 컨테이너 안 | 나오기 – 컨테이너는 남아 있어 다음에는 바로 들어감 |
| `docker rm -f ai_vision` | Jetson 터미널 | 컨테이너 지우기 – 카메라 · 화면 문제나 폴더 위치를 옮겼을 때 다시 만들기 |

`run_docker.sh` 는 30여 줄이고 위에서 아래로 읽으면 됩니다: 0) 실습 폴더 · 웹캠 확인 → 1) 화면 연결 → 2) 컨테이너 만들기(처음 한 번) → 3) 들어가기 → 4) 나온 뒤 결과 파일 소유권 되돌리기.

- 컨테이너 이름은 `ai_vision`, 이미지는 `ultralytics-jetson:gui` 입니다. `~/ai_vision_lab` 폴더가 컨테이너의 `/workspace` 로 연결됩니다.
- 컨테이너를 처음 만들 때 `~/ai_vision_lab/setup_container.sh` 가 한 번 실행되어 ONNX Runtime 교체, 결과 폴더 설정, roboflow · Jupyter Notebook 설치를 합니다(몇 분, 인터넷 필요). "설치 실패"가 나오면 컨테이너 안에서 `bash /workspace/setup_container.sh` 를 다시 실행하세요.
- 웹캠은 `/dev/video0` 을 씁니다. 번호가 다르면 `run_docker.sh` 의 `CAM` 줄을 고친 뒤 컨테이너를 지우고 다시 들어갑니다.
- 컨테이너(TensorRT 10.7)에서 만든 `.engine`은 호스트 conda 환경(TensorRT 10.3, 교재 부록 C)에서 쓸 수 없습니다. 실행할 쪽에서 변환하세요.
- 예전 스크립트로 만든 컨테이너(`unit3`)가 남아 있으면 `docker rm -f unit3` 로 지워도 됩니다.

---

## 3. 03_thumbs_project — 9장과 같은 방법으로 학습하고 Jetson에서 예측 (교재 10.5)
| STEP | 하는 곳 | 하는 일 |
|---|---|---|
| 1 ~ 8 | Colab (T4 GPU) | `Thumbs_finetuning_step_by_step.ipynb` — 9장 노트북과 STEP · 셀 번호가 같음 → `best_thumbs.pt` 내려받기 |
| 9 | Jetson (Docker) | `best_thumbs.pt` 를 이 폴더에 `best.pt` 로 복사 → TensorRT 변환 (`imgsz=640`) |
| 10 | Jetson (Docker) | `predict.py` 로 사진 · 웹캠 예측 (웹캠은 실시간 FPS 표시) |

STEP 9 · 10의 명령은 `run_examples.sh` 에 모아 두었습니다.

- 노트북에는 Colab(T4)에서 실행한 결과가 저장되어 있습니다(20 epoch, 검증 mAP50 0.978 · mAP50-95 0.720). 내 결과와 비교해 보세요.
- 이 폴더의 `best.pt` 는 미리 학습해 둔 엄지 모델입니다. 직접 학습한 `best_thumbs.pt` 가 있으면 덮어쓰고, 없으면 그대로 STEP 9의 변환부터 하면 됩니다.
- 예측할 손 사진 `my_photo.jpg` 는 예시(👍 1장)가 들어 있습니다. 직접 찍은 사진으로 해 보려면 같은 이름으로 덮어쓰세요.
- `predict.py`는 모델을 지정하지 않으면 `best.engine → best.onnx → best.pt` 순서로 찾아 쓰고, 고른 파일을 첫 줄에 보여 줍니다.
- `predict.py --webcam` 은 화면 왼쪽 위에 실시간 FPS를 표시합니다. 프레임 사이의 실제 시간으로 잰 값이라 웹캠 속도(보통 30 FPS)를 크게 넘지 않습니다. 모델만의 속도는 `02_jetson_export/speed_compare.py` 로 비교하세요.
- 신뢰도 기준은 기본 0.25입니다. 놓치는 손이 많으면 `--conf 0.15` 로 낮추고, 엉뚱한 것을 잡으면 `--conf 0.7` 로 높입니다.
- `.engine` 파일은 **변환한 그 Jetson · 그 환경 전용**입니다. `best.pt`를 바꾸면 다시 변환하세요.
- 데이터셋: Roboflow Universe `mendeteksi-thumbs-up-thumbs-down / thumbs-up-thumbs-down-zobmd` version 3 (CC BY 4.0)

### (선택) Jetson에서 직접 학습하기
메모리(8GB)가 빠듯하고 Colab보다 오래 걸립니다. 컨테이너 안에서 실행합니다.
```bash
export ROBOFLOW_API_KEY=내키
python3 download_dataset.py                # dataset/ 폴더 받기
jupyter notebook                           # Jetson 브라우저 http://localhost:8888 → train.ipynb (종료 Ctrl+C)
python3 predict.py --webcam
```
- 노트북 마지막 셀이 `best.onnx` · `best.engine` 을 이 폴더로 복사합니다.
- 호스트 conda 환경(교재 부록 C)에서 할 때만 `pip install -r requirements.txt` 를 먼저 실행합니다. 컨테이너에서는 실행하지 마세요.

---

**다음 단계** → [`../unit4_pose_basics/`](../unit4_pose_basics/) · 11장 자세 추정(Pose) 기초 실습 (PC)
