"""
[실습 1-CV] 키포인트 결과를 창으로 보기
교재: 11장 11.8.3
▶ 실행 : python lab1_first_pose_cv.py   (아무 키나 누르면 종료)
"""
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")
model("bus.jpg", verbose=False)              # 첫 추론은 준비 시간이 들어가 느리므로 FPS 계산에서 뺌
pose = model("bus.jpg", verbose=False)[0]

cv2.imshow("pose", pose.plot(boxes=False))   # 관절 점 + 뼈대만 (박스 없음)
fps = 1000 / sum(pose.speed.values())     # 전처리 + 모델 추론 + 후처리 (ms) → FPS
cv2.setWindowTitle("pose", f"pose | yolo11n-pose.pt (PyTorch) | {fps:.0f} FPS")
cv2.waitKey(0)
cv2.destroyAllWindows()
