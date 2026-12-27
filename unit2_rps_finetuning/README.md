# 📘 9장 · 내 데이터로 YOLO 학습하기 — 가위 · 바위 · 보

> 교재 9.2 (9.2.1~9.2.4) | 실행 환경: Google Colab (T4 GPU) · (보충) Jetson Orin Nano (Docker)

---

## 1. 실행 방법 (Google Colab)
1. colab.research.google.com → **파일 → 노트북 업로드** → `RPS_finetuning_step_by_step.ipynb`
2. **런타임 → 런타임 유형 변경 → T4 GPU** (STEP 1)
3. 왼쪽 🔑 **보안 비밀** 에 `ROBOFLOW_API_KEY` 추가 + 노트북 액세스 켜기 (Roboflow 가입: 교재 9.1.3, 키 발급: 9.2.2 STEP 2-3)
4. 셀 ①부터 차례로 실행 (학습 셀 ⑦은 T4 기준 약 30~35분)
5. 셀 ⑭에서 `best.pt`를 내려받아 10장에서 사용

| 파일 | 내용 |
|---|---|
| `RPS_finetuning_step_by_step.ipynb` | STEP 1~8, 셀 ①~⑭ (교재 9.2와 같은 번호, 설명 포함) |
| `RPS_finetuning_full.ipynb` | 9.2 STEP 1~8을 한 노트북으로 합친 버전 – 한 번에 다시 실행할 때 |

- 데이터셋: Roboflow Universe `roboflow-58fyf / rock-paper-scissors-sxsw` version 14 (노트북이 자동으로 내려받음)
- 셀 ①이 안 되면 셀 ② (대안: 다운로드 링크 + curl)을 사용합니다.
- 학습 뒤 런타임이 다시 시작되면 STEP 7의 「모델 다시 불러오기」 셀을 먼저 실행하세요.

---

## 2. (보충) Jetson에서 실시간 앱으로 실행하기 (Docker)
교재 10.4 ④ 「실측 사례」처럼 PyTorch · ONNX · TensorRT의 실시간 속도(FPS)를 비교해 보는 세 앱입니다. 세 앱 모두 입력 크기는 416×416입니다(`app_pt.py` 는 코드에서 `imgsz=416, rect=False` 지정). 변환 규칙은 교재 10.3.3 · 10.4 ③과 같습니다(`imgsz=416`, FP16, 파일 이름 `best.onnx` · `best.engine`).
Colab에서 내려받은 `best.pt`를 이 폴더에 넣고, USB 카메라를 연결한 뒤 이 폴더에서 실행합니다.

```bash
cd ~/ai_vision_lab/unit2_rps_finetuning
./run_docker.sh           # 컨테이너에 들어가기 → 프롬프트가 root@… 로 바뀌면 성공

# 아래는 모두 컨테이너 안에서
python3 export_trt.py     # ① TensorRT 엔진 만들기 (약 8~10분, 처음 한 번) → best.onnx · best.engine
python3 app_pt.py         # PyTorch 모델(best.pt)로 실시간 추론
python3 app_onnx.py       # ONNX 모델로 실시간 추론
python3 app_trt.py        # TensorRT 엔진으로 실시간 추론 (가장 빠름)
exit                      # 나오기
```

| 명령 | 내용 |
|---|---|
| `./run_docker.sh` | 컨테이너에 들어가기 (없으면 만들고 들어감) |
| `python3 export_trt.py` | `best.pt` → `best.onnx` · `best.engine` (FP16, imgsz 416) |
| `python3 app_pt.py` | `best.pt` 로 추론 (입력 416×416) |
| `python3 app_onnx.py` | `best.onnx` 로 추론 |
| `python3 app_trt.py` | `best.engine` 으로 추론 |

**속도 측정 결과** (Jetson Orin Nano, MAXN_SUPER, 컨테이너 안, 2026-12-27 · 같은 웹캠 사진 1장, 입력 416×416, 모델당 80번 × 3회 평균)

| 모델 | 추론 | 전처리 · 후처리 포함 | 환산 FPS | PyTorch 대비 |
|---|---|---|---|---|
| `best.pt` (PyTorch) | 24.6 ms | 27.4 ms | 약 36 | 1.0배 |
| `best.onnx` (ONNX) | 12.8 ms | 15.3 ms | 약 65 | 1.8배 |
| `best.engine` (TensorRT, FP16) | 3.3 ms | 6.7 ms | 약 150 | 4.1배 |

- 환산 FPS = 1000 ÷ 전체 시간(ms). 웹캠 읽기와 화면 표시 시간은 뺀 값입니다.
- 앱 화면의 FPS는 웹캠 속도(최대 30 FPS)를 넘지 못합니다. 밝은 조명에서 잰 앱 FPS는 세 앱 모두 약 30, 조명을 밝게 하기 전에는 모두 약 15였습니다. 앱 FPS가 낮으면 먼저 조명을 밝게 해 보고, 모델 속도는 위 표의 ms로 비교하세요.
- `best.pt` 는 `app_pt.py` 와 같이 `rect=False` 로 입력을 416×416에 맞춰 쟀습니다. 지정하지 않으면 640×480 웹캠 화면을 416×320으로 추론하며, 이때도 추론 시간은 24.3 ms로 거의 같았습니다.
- 사진 1장으로 잰 속도 비교이며, 정확도는 비교하지 않았습니다. `best.pt` 는 기본 정밀도(FP32)로 실행했습니다.

- 10 · 12 · 13장과 **같은 컨테이너(`ai_vision`) · 같은 스크립트**입니다. 처음 준비와 자세한 설명은 [`../unit3_deploy_jetson/README.md`](../unit3_deploy_jetson/README.md) 2절을 보세요.
- 추론 창은 **q** 키로 닫습니다 (교재의 다른 웹캠 실습과 같음).
- `ai_vision_lab` 폴더의 위치를 옮겼다면 `docker rm -f ai_vision` 으로 지운 뒤 다시 실행하세요 (폴더 연결은 컨테이너를 만들 때 정해집니다).
- 예전 스크립트로 만든 컨테이너(`rps`)가 남아 있으면 `docker rm -f rps` 로 지워도 됩니다.
- 예전 규칙(imgsz 480)으로 만든 `best.onnx` · `best_.engine` 이 남아 있다면 지우고 컨테이너 안에서 `python3 export_trt.py` 를 다시 실행하세요.
- `.engine` 파일은 만든 환경의 TensorRT 버전에서만 동작합니다 (컨테이너 10.7, 호스트 conda 환경 10.3). 그래서 `app_trt.py` 를 실행하기 전에 같은 컨테이너에서 `export_trt.py` 로 엔진을 만들어야 합니다.
- 창이 뜨지 않으면 호스트에서 `xhost +SI:localuser:root` 를 실행하세요 (스크립트가 매번 자동 실행합니다).

---

**다음 단계** → [`../unit3_deploy_jetson/`](../unit3_deploy_jetson/) · 10장 학습한 모델을 Jetson에 배포하기
