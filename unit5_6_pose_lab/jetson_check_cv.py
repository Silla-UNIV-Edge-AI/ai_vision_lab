"""
[12.2.2] Jetson 첫 실행 – GPU 확인과 추론 시간 재기 (결과를 화면 창으로 보기)
교재: 12장 12.2.2

▶ 준비 : Docker 컨테이너 안에서 실행 (./run_docker.sh 로 들어감) – 교재 12.1.2, bus.jpg
▶ 실행 : python3 jetson_check_cv.py
▶ 결과 : GPU 사용 여부 · 회차별 추론 시간 출력, 결과 창 (창을 클릭하고 아무 키나 누르면 종료)
"""
import cv2
import torch
from ultralytics import YOLO

# 1) GPU를 쓸 수 있는지 확인 (Jetson 컨테이너에서는 True)
print("GPU 사용 가능:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 이름:", torch.cuda.get_device_name(0))

# 2) 같은 사진을 5번 추론하며 시간 재기
model = YOLO("yolo11n-pose.pt")
times = []                                            # 회차별 처리 시간 (ms)
for i in range(5):
    result = model("bus.jpg", verbose=False)[0]
    print(f"{i + 1}회차 추론 시간: {result.speed['inference']:.1f} ms")
    times.append(sum(result.speed.values()))          # 전처리 + 모델 추론 + 후처리

# 3) 결과를 화면에 보여 주기 – 11장 PC 결과(사람 4명)와 같은지 확인
print("찾은 사람 수:", len(result.boxes), "명")
cv2.imshow("Jetson Pose", result.plot(boxes=False))   # 관절 점 + 뼈대만 (박스 없음)
fps = 3000 / sum(times[2:])                           # 3~5회차 평균 (1~2회차는 준비 시간이 들어가 뺌)
cv2.setWindowTitle("Jetson Pose", f"Jetson Pose | yolo11n-pose.pt (PyTorch) | {fps:.0f} FPS")
cv2.waitKey(0)                                        # 키를 누를 때까지 기다림
