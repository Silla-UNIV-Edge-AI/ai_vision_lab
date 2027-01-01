"""
[7.5.2] 동영상을 한 장면씩 직접 처리하기 – OpenCV와 함께
교재: 7장 7.5.2

▶ 준비 : 같은 폴더에 동영상 video.mp4 (휴대폰으로 찍은 영상), 모니터
▶ 실행 : python lab5_video_save.py   (결과 창에서 q 키로 종료)
▶ 결과 : 박스를 그린 장면을 창으로 보여 주고 output.mp4로 저장
"""
import cv2
from ultralytics import YOLO
 
model = YOLO('yolo11n.pt')
 
# ① 입력 동영상 열기 (웹캠은 'video.mp4' 대신 0)
cap = cv2.VideoCapture('video.mp4')
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30            # 값을 못 읽으면 30
 
# ② 결과를 저장할 동영상 만들기 (입력과 같은 크기 · 속도)
out = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
 
# ③ 한 장 읽기 → 탐지 → 그리기 → 저장 · 표시를 반복
while True:
    ok, frame = cap.read()
    if not ok:                                   # 더 읽을 장면이 없으면 끝
        break
    r = model(frame, verbose=False)[0]
    view = r.plot()                              # 박스를 그린 장면
    out.write(view)
    cv2.imshow('YOLO11', view)
    if cv2.waitKey(1) & 0xFF == ord('q'):        # q 키를 누르면 끝
        break
 
# ④ 정리
cap.release()
out.release()
cv2.destroyAllWindows()
