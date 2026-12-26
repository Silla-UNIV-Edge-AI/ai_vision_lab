"""
[실습 2-B CV · 수정본] 가운데 사람(인덱스 2)만 자세 판단 + 창으로 보기
교재: 11장 11.8.7 (직접 바꿔 보기)

변경점
  1) 두 곳(xy · conf)의 [0] 을 [2] 로 바꿔 '가운데(세 번째) 사람' 을 대상으로 한다.
  2) 왼손(왼어깨 5 · 왼손목 9) 도 판단해
     LEFT HAND UP / DOWN 을 발 아래 (text_x, 오른발목 y + 80) 에 표시한다.
  3) 판단에 쓰는 네 점(5·6·9·10) 은 크게/다른 색으로 강조.

▶ 실행 : python lab2b_pose_logic_cv_modify.py   (아무 키나 누르면 종료)
"""
import cv2
from ultralytics import YOLO

SKELETON = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
            (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

PERSON = 2   # 0 = 첫 번째, 2 = 세 번째(가운데) 사람

model = YOLO("yolo11n-pose.pt")
model("bus.jpg", verbose=False)              # 첫 추론은 준비 시간이 들어가 느리므로 FPS 계산에서 뺌
result = model("bus.jpg", verbose=False)[0]
points = result.keypoints.xy[PERSON].tolist()      # 가운데 사람의 관절 17개
scores = result.keypoints.conf[PERSON].tolist()

# 1) y는 아래로 갈수록 커진다
print("코 y =", round(points[0][1]), "/ 오른발목 y =", round(points[16][1]))

# 2) 신뢰도 0.5 미만은 "못 찾은 점"
for i in range(17):
    if scores[i] < 0.5:
        print("믿기 어려운 점:", i, "번, 신뢰도", round(scores[i], 2))

# 3) 오른손 / 왼손 판단 (손목이 어깨보다 위면 든 것)
r_wrist_y, r_shoulder_y = points[10][1], points[6][1]
l_wrist_y, l_shoulder_y = points[9][1],  points[5][1]

print("오른손목 y =", round(r_wrist_y), "/ 오른어깨 y =", round(r_shoulder_y))
print("왼손목  y =", round(l_wrist_y), "/ 왼어깨  y =", round(l_shoulder_y))

right_status = "RIGHT HAND UP" if r_wrist_y < r_shoulder_y else "RIGHT HAND DOWN"
left_status  = "LEFT HAND UP"  if l_wrist_y < l_shoulder_y else "LEFT HAND DOWN"
print(right_status)
print(left_status)

# 4) 가운데 사람만 그리기 – 뼈대 · 점 · 글자 (박스 없음)
image = result.orig_img.copy()

# 뼈대 선
for a, b in SKELETON:
    if scores[a] < 0.5 or scores[b] < 0.5:
        continue
    cv2.line(image, (int(points[a][0]), int(points[a][1])),
                    (int(points[b][0]), int(points[b][1])), (0, 255, 255), 2)

# 관절 점 (판단에 쓰는 4점은 강조)
HIGHLIGHT = {
    6:  (255, 255, 0),   # 오른어깨 : 시안
    10: (255, 0, 255),   # 오른손목 : 마젠타
    5:  (0, 255, 0),     # 왼어깨   : 초록
    9:  (0, 165, 255),   # 왼손목   : 주황
}
for i, (x, y) in enumerate(points):
    if scores[i] < 0.5:
        continue
    if i in HIGHLIGHT:
        radius, color = 8, HIGHLIGHT[i]
    else:
        radius, color = 4, (0, 0, 255)
    cv2.circle(image, (int(x), int(y)), radius, color, -1)

# 상태 문자열 : 오른손은 머리 위, 왼손은 발 아래
# UP = 초록, DOWN = 빨강 으로 양손 모두 색 구분
right_color = (0, 255, 0) if r_wrist_y < r_shoulder_y else (0, 0, 255)
left_color  = (0, 255, 0) if l_wrist_y < l_shoulder_y else (0, 0, 255)
text_x = int(points[0][0]) - 90                  # 글자 위치 = 머리 위 (코에서 왼쪽 90, 위로 55)
text_y = int(points[0][1]) - 55
cv2.putText(image, right_status, (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, right_color, 2)
cv2.putText(image, left_status,  (text_x, int(points[16][1]) + 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, left_color,  2)

cv2.imshow(f"pose logic (person {PERSON})", image)
fps = 1000 / sum(result.speed.values())     # 전처리 + 모델 추론 + 후처리 (ms) → FPS
cv2.setWindowTitle(f"pose logic (person {PERSON})", f"pose logic (person {PERSON}) | yolo11n-pose.pt (PyTorch) | {fps:.0f} FPS")
cv2.waitKey(0)
cv2.destroyAllWindows()
