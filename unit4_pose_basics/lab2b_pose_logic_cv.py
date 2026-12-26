"""
[실습 2-B CV] 한 사람(첫 번째)만 자세 판단 + 창으로 보기
교재: 11장 11.8.7
▶ 실행 : python lab2b_pose_logic_cv.py   (아무 키나 누르면 종료)
"""
import cv2
from ultralytics import YOLO

SKELETON = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
            (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

model = YOLO("yolo11n-pose.pt")
model("bus.jpg", verbose=False)              # 첫 추론은 준비 시간이 들어가 느리므로 FPS 계산에서 뺌
result = model("bus.jpg", verbose=False)[0]
points = result.keypoints.xy[0].tolist()         # 첫 번째 사람만
scores = result.keypoints.conf[0].tolist()

# 1) y는 아래로 갈수록 커진다
print("코 y =", round(points[0][1]), "/ 오른발목 y =", round(points[16][1]))

# 2) 신뢰도 0.5 미만은 "못 찾은 점"
for i in range(17):
    if scores[i] < 0.5:
        print("믿기 어려운 점:", i, "번, 신뢰도", round(scores[i], 2))

# 3) 오른손을 들었나? (손목이 어깨보다 위면 든 것)
wrist_y, shoulder_y = points[10][1], points[6][1]
print("오른손목 y =", round(wrist_y), "/ 오른어깨 y =", round(shoulder_y))
status = "RIGHT HAND UP" if wrist_y < shoulder_y else "RIGHT HAND DOWN"
print(status)

# 4) 첫 번째 사람만 그리기 – 뼈대 · 점 · 글자
image = result.orig_img.copy()
for a, b in SKELETON:
    if scores[a] < 0.5 or scores[b] < 0.5:
        continue
    cv2.line(image, (int(points[a][0]), int(points[a][1])),
                    (int(points[b][0]), int(points[b][1])), (0, 255, 255), 2)
for i, (x, y) in enumerate(points):
    if scores[i] < 0.5:
        continue
    radius, color = 4, (0, 0, 255)       # 보통 점 = 빨강
    if i == 6:
        radius, color = 8, (255, 255, 0)     # 오른어깨 = 하늘색 큰 점
    if i == 10:
        radius, color = 8, (255, 0, 255)     # 오른손목 = 분홍 큰 점
    cv2.circle(image, (int(x), int(y)), radius, color, -1)

text_x = int(points[0][0]) - 90      # 글자 위치 = 머리 위 (코에서 왼쪽 90, 위로 55)
text_y = int(points[0][1]) - 55
cv2.putText(image, status, (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
cv2.imshow("pose logic (person 0)", image)
fps = 1000 / sum(result.speed.values())     # 전처리 + 모델 추론 + 후처리 (ms) → FPS
cv2.setWindowTitle("pose logic (person 0)", f"pose logic (person 0) | yolo11n-pose.pt (PyTorch) | {fps:.0f} FPS")
cv2.waitKey(0)
cv2.destroyAllWindows()
