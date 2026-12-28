# 9장 · 내 데이터로 YOLO 학습하기 (가위 · 바위 · 보)

← 이전: [8장](../unit1_yolo11_basics/) | [처음 화면](../README.md) | 다음: [10장](../unit3_deploy_jetson/) →

가위 · 바위 · 보 손 사진으로 YOLO11을 학습시켜 나만의 모델 `best.pt` 를 만듭니다.

| 교재 | 실행하는 곳 | 준비물 | 걸리는 시간 |
|:---:|---|---|---|
| 9.2절 | Google Colab (T4 GPU) | Google 계정 · Roboflow 계정(무료) | 학습 약 30 ~ 35분 |

[Colab에서 학습하기](#colab에서-학습하기) · [파일](#파일) · [(보충) Jetson 앱](#보충-jetson에서-실시간-앱-실행하기) · [잘 안 될 때](#잘-안-될-때)

---

## Colab에서 학습하기

1. **노트북 열기** — [RPS_finetuning_step_by_step.ipynb를 Colab에서 열기](https://colab.research.google.com/github/Silla-UNIV-Edge-AI/ai_vision_lab/blob/main/unit2_rps_finetuning/RPS_finetuning_step_by_step.ipynb)
2. **GPU 켜기** — 런타임 → 런타임 유형 변경 → **T4 GPU**
3. **키 등록하기** — 왼쪽 열쇠 아이콘 **보안 비밀**에 `ROBOFLOW_API_KEY` 를 추가하고 노트북 액세스를 켭니다. 가입은 교재 9.1.3절, 키 발급은 9.2.2절 STEP 2-3에 있습니다.
4. **셀 실행하기** — 셀 ①부터 위에서 아래로 **하나씩** 실행합니다. **모두 실행**은 누르지 않습니다.
5. **모델 받기** — 셀 ⑭에서 `best.pt` 를 내려받습니다. 10장에서 씁니다.

> [!NOTE]
> 셀 ②는 셀 ①이 안 될 때만 쓰는 대안입니다. 평소에는 건너뜁니다.

학습 사진은 Roboflow Universe의 `roboflow-58fyf / rock-paper-scissors-sxsw` 버전 14이며, 노트북이 자동으로 내려받습니다.

---

## 파일

| 파일 | 내용 | 쓰는 곳 |
|---|---|---|
| `RPS_finetuning_step_by_step.ipynb` | STEP 1 ~ 8, 셀 ① ~ ⑭ (교재 9.2절과 같은 번호) | Colab |
| `RPS_finetuning_full.ipynb` | 같은 과정을 짧게 합친 노트북 (한 번에 다시 실행할 때) | Colab |
| `best.pt` | 미리 학습해 둔 예시 모델 | Jetson |
| `export_trt.py` | `best.pt` 를 TensorRT 엔진으로 변환 | Jetson |
| `app_pt.py` · `app_onnx.py` · `app_trt.py` | PyTorch · ONNX · TensorRT 모델의 웹캠 앱 | Jetson |
| `run_docker.sh` | 실습용 컨테이너에 들어가기 (10장과 같은 파일) | Jetson |

---

## (보충) Jetson에서 실시간 앱 실행하기

세 가지 모델 형식의 속도를 웹캠 앱으로 비교합니다(교재 10.4절 ④). **10장의 Docker 준비를 먼저** 마쳐야 합니다 → [Docker 설치와 이미지 만들기](../unit3_deploy_jetson/README.md#docker-설치와-이미지-만들기)

USB 웹캠을 꽂은 뒤 실행합니다.

```bash
cd ~/ai_vision_lab/unit2_rps_finetuning
./run_docker.sh           # 컨테이너에 들어가기 → 프롬프트가 root@… 로 바뀜

# 아래는 컨테이너 안에서
python3 export_trt.py     # 처음 한 번 (약 8 ~ 10분) → best.onnx · best.engine
python3 app_pt.py         # PyTorch (q 키로 종료)
python3 app_onnx.py       # ONNX
python3 app_trt.py        # TensorRT – 가장 빠름
exit                      # 나오기
```

내가 학습한 모델로 해 보려면 이 폴더의 `best.pt` 를 내 파일로 바꾸고 `export_trt.py` 를 다시 실행합니다.

### 속도 측정 결과

| 모델 | 추론 | 전처리 · 후처리 포함 | 환산 FPS | PyTorch 대비 |
|---|:---:|:---:|:---:|:---:|
| `best.pt` (PyTorch) | 24.6 ms | 27.4 ms | 약 36 | 1.0배 |
| `best.onnx` (ONNX) | 12.8 ms | 15.3 ms | 약 65 | 1.8배 |
| `best.engine` (TensorRT, FP16) | 3.3 ms | 6.7 ms | 약 150 | 4.1배 |

**앱 화면의 FPS는 이 표와 다릅니다.** 화면의 FPS는 웹캠 속도(최대 약 30)를 넘지 못합니다. 모델의 속도는 위 표의 ms로 비교합니다.

<details>
<summary><b>어떻게 쟀나요?</b></summary>

<br>

- **조건** — Jetson Orin Nano, MAXN SUPER 모드, 컨테이너 안, 2026-12-27. 같은 웹캠 사진 1장을 모델마다 80번씩 3회 계산한 평균입니다.
- **환산 FPS** — 1000 ÷ 전체 시간(ms). 웹캠 읽기와 화면 표시 시간은 뺀 값입니다.
- **입력 크기** — 세 모델 모두 416×416입니다. `app_pt.py` 는 코드에서 `imgsz=416, rect=False` 로 맞춥니다. 지정하지 않으면 640×480 웹캠 화면을 416×320으로 추론하며, 이때도 추론 시간은 24.3 ms로 거의 같았습니다.
- **정밀도** — `best.pt` 는 기본 정밀도(FP32)로 실행했습니다. 정확도는 비교하지 않았습니다.
- **조명** — 앱 화면의 FPS는 밝은 조명에서 세 앱 모두 약 30, 조명을 밝게 하기 전에는 모두 약 15였습니다.

</details>

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| 셀 ①에서 보안 비밀 오류가 남 | `ROBOFLOW_API_KEY` 의 **노트북 액세스**가 켜져 있는지 확인합니다 |
| `model` 이 없다는 오류가 남 | 런타임이 다시 시작된 것입니다. STEP 7의 「모델 다시 불러오기」 셀을 먼저 실행합니다 |
| 앱 화면의 FPS가 낮음 | 먼저 조명을 밝게 해 봅니다 |
| `best.engine` 이 열리지 않음 | 엔진은 만든 환경에서만 열립니다. 같은 컨테이너에서 `python3 export_trt.py` 를 다시 실행합니다 |
| 앱 창이 뜨지 않음 | Jetson 터미널에서 `xhost +SI:localuser:root` 를 실행한 뒤 다시 들어갑니다 |

Docker와 웹캠 문제는 [10장의 잘 안 될 때](../unit3_deploy_jetson/README.md#잘-안-될-때)를 봅니다.

<details>
<summary><b>예전 파일이 남아 있을 때</b></summary>

<br>

- 예전 규칙(imgsz 480)으로 만든 `best.onnx` · `best_.engine` 은 지우고 `python3 export_trt.py` 를 다시 실행합니다.
- 예전 스크립트로 만든 컨테이너 `rps` 는 `docker rm -f rps` 로 지워도 됩니다.

</details>

---

← 이전: [8장](../unit1_yolo11_basics/) | [처음 화면](../README.md) | 다음: [10장 · 학습한 모델을 Jetson에서 실행하기](../unit3_deploy_jetson/) →
