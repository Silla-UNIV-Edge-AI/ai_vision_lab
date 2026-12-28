# 11장 · 사람의 관절 찾기 (PC 기초 실습)

← 이전: [10장](../unit3_deploy_jetson/) | [처음 화면](../README.md) | 다음: [12 · 13장](../unit5_6_pose_lab/) →

사진 속 사람의 관절 17개를 찾고, 좌표를 읽어 손을 들었는지 판단합니다.

| 교재 | 실행하는 곳 | 환경 | 준비물 |
|:---:|---|---|---|
| 11.8절 | PC | 8장에서 만든 conda `yolo11_env` | 모니터 · 인터넷 (모델을 처음 받을 때) |

[바로 시작하기](#바로-시작하기) · [실습 파일](#실습-파일) · [기대 결과](#기대-결과) · [잘 안 될 때](#잘-안-될-때)

---

## 바로 시작하기

새로 설치할 것은 없습니다. 환경이 없다면 [8장의 바로 시작하기](../unit1_yolo11_basics/README.md#바로-시작하기)를 먼저 합니다.

```bash
conda activate yolo11_env            # 프롬프트 앞에 (yolo11_env) 표시
cd ai_vision_lab/unit4_pose_basics   # 실습 폴더로 이동

python lab1_first_pose.py            # 실습 1
python lab1_first_pose_cv.py         # 실습 1-CV
python lab2_keypoints.py             # 실습 2
python lab2_keypoints_cv.py          # 실습 2-CV
python lab2b_pose_logic.py           # 실습 2-B
python lab2b_pose_logic_cv.py        # 실습 2-B CV
```

이름에 `_cv` 가 있는 파일은 결과를 창으로 보여 줍니다. 창을 클릭하고 **아무 키나** 누르면 끝납니다.

---

## 실습 파일

### 교재 실습

| 실습 | 파일 | 하는 일 | 결과 | 교재 |
|:---:|---|---|---|:---:|
| **1** | `lab1_first_pose.py` | 물체 탐지와 관절 찾기 비교 | `detect.jpg` · `pose.jpg` | 11.8.2 |
| **1-CV** | `lab1_first_pose_cv.py` | 결과를 파일 대신 창으로 보기 | 창 | 11.8.3 |
| **2** | `lab2_keypoints.py` | 관절 17개의 번호 · 좌표 · 신뢰도 읽기 | `numbers.jpg` | 11.8.4 |
| **2-CV** | `lab2_keypoints_cv.py` | 모든 사람의 점과 뼈대를 직접 그리기 | 창 | 11.8.5 |
| **2-B** | `lab2b_pose_logic.py` | 좌표로 오른손을 들었는지 판단 | 터미널 출력 | 11.8.6 |
| **2-B CV** | `lab2b_pose_logic_cv.py` | 판단 결과를 사진 위에 그리기 | 창 | 11.8.7 |

### 바꿔 본 결과

교재의 「직접 바꿔 보기」를 마친 뒤 비교해 봅니다.

| 파일 | 바뀐 점 | 교재 |
|---|---|:---:|
| `lab2_keypoints_cv_modify.py` | 몸통에 X자 선(5-12, 6-11)을 자홍색으로 추가 | 11.8.5 |
| `lab2b_pose_logic_cv_modify.py` | 가운데 사람의 양손을 판단 (UP 초록 · DOWN 빨강) | 11.8.7 |

---

## 기대 결과

| 실습 1 `detect.jpg` | 실습 1 `pose.jpg` | 실습 2 `numbers.jpg` |
|:---:|:---:|:---:|
| <img src="expected_results/detect.jpg" width="220" alt="버스와 사람에 박스를 그린 탐지 결과"> | <img src="expected_results/pose.jpg" width="220" alt="관절 점과 뼈대를 그린 자세 추정 결과"> | <img src="expected_results/numbers.jpg" width="220" alt="첫 번째 사람의 관절에 번호를 적은 결과"> |

**`lab1_first_pose.py`**

```text
[객체 탐지] 찾은 물체: ['bus', 'person', 'person', 'person', 'person']
[키포인트]  찾은 사람: 4 명
[키포인트]  관절 좌표 모양: (4, 17, 2)
```

**`lab2b_pose_logic.py`**

```text
코 y = 442 / 오른발목 y = 858
믿기 어려운 점: 3 번, 신뢰도 0.43
오른손목 y = 534 / 오른어깨 y = 499
오른손을 내렸습니다
```

창 제목에는 `keypoints | yolo11n-pose.pt (PyTorch) | 32 FPS` 처럼 모델 이름과 FPS가 나옵니다. FPS는 두 번째 추론의 전처리 + 추론 + 후처리 시간으로 계산하며, PC 성능에 따라 다릅니다.

---

## 잘 안 될 때

| 증상 | 해결 방법 |
|---|---|
| `ModuleNotFoundError: No module named 'ultralytics'` | `conda activate yolo11_env` 를 먼저 실행합니다 |
| `bus.jpg` 를 찾을 수 없음 | `unit4_pose_basics` 폴더에서 실행합니다 |
| 모델을 내려받지 못함 | 인터넷 연결을 확인합니다. `yolo11n-pose.pt` 는 처음 한 번 자동으로 내려받습니다 |
| 창이 뜨지 않음 | 모니터가 연결된 PC에서 실행합니다 |

---

← 이전: [10장](../unit3_deploy_jetson/) | [처음 화면](../README.md) | 다음: [12 · 13장 · 웹캠으로 동작 분석하기](../unit5_6_pose_lab/) →
