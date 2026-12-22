# 📘 8장 · 객체 탐지와 YOLO 첫걸음

> 교재 8.3 · 8.4 | 실행 환경: PC 또는 Jetson Orin Nano · conda `yolo11_env`

---

## 1. 준비 (8.3.1 · 8.3.2 Anaconda 설치, 8.3.3 STEP 1)
```bash
conda create -n yolo11_env python=3.10 -y  # 가상환경 yolo11_env 만들기 (처음 한 번만)
conda activate yolo11_env                    # 켜기 → 프롬프트 앞에 (yolo11_env) 표시
pip install ultralytics                      # (yolo11_env) 안에 Ultralytics 설치

cd ai_vision_lab/unit1_yolo11_basics   # 실습 폴더로 이동 (터미널을 열면 홈 폴더에서 시작)
```
터미널을 새로 열 때마다 `conda activate yolo11_env`를 먼저 실행합니다. 이 폴더에서 아래 순서대로 `python 파일이름.py`로 실행합니다. 실습 사진 4장은 `test_image_dir/` 폴더에 들어 있습니다. 폴더가 없으면 `yolo11_pretrained_full.py`를 먼저 실행하세요. `test_image_dir.zip`을 자동으로 풉니다.

---

## 2. 실습 파일

| 순서 | 파일 | 하는 일 | 교재 |
|---|---|---|---|
| ① | `lab1_detect.py` 🖥️ | `yolo11n.pt` 불러오기 → 4장 한 번에 예측 → 첫 번째 사진의 물체 수 · 클래스 번호 · 신뢰도 출력, 결과를 창으로 보기 (파일 저장 안 함) | 8.3.3 STEP 2 |
| ①-1 | `lab1_detect_simple.py` 🖥️ | 사진 한 장(test1.jpg)만 예측 → 물체마다 이름 · 신뢰도 · 좌표 출력, 결과를 창으로 보기 | – |
| – | (파일 없음) | 결과 사진 읽기 – 박스 · 클래스 · 신뢰도 (결과 사진은 `yolo11_pretrained_full.py`가 저장) | 8.3.3 STEP 3 |
| ② | `lab2_analyze.py` | 사진별 {이름: 개수}, 박스의 신뢰도 · 좌표 꺼내기 | 8.3.3 STEP 4 |
| ③ | `lab3_options.py` | `classes` · `conf` · `imgsz` 옵션 비교 (박스 수 출력) | 8.4.1 |
| ③-1 | `lab3_options_img.py` 🖥️ | ③의 결과 사진을 창으로 하나씩 보기 (터미널에서 Enter → 다음 사진, Windows에서는 실행 안 됨) | 8.4.1 |
| ④ | `lab4_sources.py` 🖥️ | 인터넷 사진(강의 예제 zidane.jpg) / `webcam` 인자를 주면 웹캠 실시간 탐지 | 8.4.2 |
| CLI | `terminal_commands.sh` | 설치 · 실행 순서 · CLI · 분할 모델 명령 모음 | 8.3.3 STEP 1, 8.4.3, 8.4.4 |
| 한 번에 | `yolo11_pretrained_full.py` | STEP 2~4를 한 파일로 : 압축 풀기 → 4장 예측 · 결과 사진 저장 → 사진별 개수 · 박스 정보 출력 | 8.3.3 |

🖥️ 결과를 창으로 보여 주므로 모니터가 필요합니다. 화면 없이 SSH로 접속했다면 결과를 파일로 저장하는 `yolo11_pretrained_full.py`를 사용하세요.

결과 사진은 `runs/detect/predict` 폴더에 저장되고, 다시 실행하면 `predict-2`처럼 번호가 붙은 새 폴더가 생깁니다. 정확한 위치는 실행할 때 출력됩니다.

```bash
python lab4_sources.py           # 인터넷 사진 (인터넷 연결 · 모니터 필요)
python lab4_sources.py webcam    # 웹캠 (카메라 · 모니터 필요, 결과 창에서 q 키로 종료)
```

---

## 3. 기대 결과
**lab1_detect.py** (예측 로그 제외, GPU가 없으면 `device='cuda:0'`은 표시되지 않음)
```
type <class 'list'>
len 4
path test1.jpg
cls tensor([63., 64., 66., 67.], device='cuda:0')
conf tensor([0.9577, 0.9055, 0.8709, 0.6828], device='cuda:0')
```
**lab2_analyze.py**
```
test1.jpg {'laptop': 1, 'mouse': 1, 'keyboard': 1, 'cell phone': 1}
test2.jpg {'giraffe': 1, 'zebra': 4}
test3.jpg {'sandwich': 2, 'dining table': 1, 'cup': 2, 'bowl': 1}
test4.jpg {'person': 2, 'horse': 1, 'truck': 1}

[test1.jpg 박스]
laptop     0.96  (148, 19) - (548, 336)
...
```
**lab3_options.py** : test4 사람만 conf=0.25 → 2명, conf=0.5 → 1명 / test2 imgsz=640 → 박스 5개, imgsz=1280 → 7개

신뢰도 숫자는 버전 · 장치에 따라 소수점 둘째 자리에서 조금 다를 수 있고, 박스 수도 달라질 수 있습니다 (Ultralytics 8.4.250, Jetson Orin Nano 기준).

---

**다음 단계** → [`../unit2_rps_finetuning/`](../unit2_rps_finetuning/) · 9장 내 데이터로 YOLO 학습하기 (Colab)
