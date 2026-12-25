"""
[실습 1-CV] 키포인트 결과를 창으로 보기
교재: 11장 11.8.3
▶ 실행 : python lab1_first_pose_cv.py   (아무 키나 누르면 종료)
"""
import cv2
from ultralytics import YOLO

pose = YOLO("yolo11n-pose.pt")("bus.jpg", verbose=False)[0]

cv2.imshow("pose", pose.plot(boxes=False))   # 관절 점 + 뼈대만 (박스 없음)
cv2.waitKey(0)
cv2.destroyAllWindows()
