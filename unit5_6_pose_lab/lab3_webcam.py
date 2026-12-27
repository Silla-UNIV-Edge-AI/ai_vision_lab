"""
[실습 3] 웹캠으로 실시간 포즈 추정
교재: 12장 12.3

▶ 준비 : Docker 컨테이너 안에서 실행 (./run_docker.sh 로 들어감) – 교재 12.1.2
▶ 실행 : python3 lab3_webcam.py
▶ 결과 : 웹캠 화면에 점과 뼈대 (q 키로 종료)
"""
# 실습 3. 웹캠으로 실시간 포즈 추정
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(0)                    # 0번 카메라(웹캠) 열기
times = []                                   # 최근 15프레임의 처리 시간 (ms)
fps = 0

while True:
    ok, frame = cap.read()                   # 1) 카메라에서 사진 한 장 받기
    if not ok:
        break
    result = model(frame, verbose=False)[0]  # 2) AI로 관절 찾기
    image = result.plot(boxes=False)         # 3) 점과 뼈대만 그리기 (박스 없음)

    times.append(sum(result.speed.values())) # 전처리 + 모델 추론 + 후처리 (ms)
    if len(times) == 15:                     # 15프레임(약 0.5초)마다 FPS 새로 고침
        fps = 15000 / sum(times)
        times = []
    cv2.putText(image, f"FPS {fps:.1f}", (10, 30),       # 화면 왼쪽 위 : 실시간 FPS
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Pose | yolo11n-pose.pt (PyTorch)", image)   # 4) 화면에 보여주기

    if cv2.waitKey(1) == ord("q"):           # q 키를 누르면 끝
        break

cap.release()
cv2.destroyAllWindows()
