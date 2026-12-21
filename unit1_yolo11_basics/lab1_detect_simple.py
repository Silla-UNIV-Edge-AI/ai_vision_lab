"""
사진 한 장에서 물체를 찾고, 찾은 물체 정보를 출력한 뒤 화면에 보여주는 예제

▶ 실행 : python lab1_detect_simple.py
▶ 결과 : 물체마다 이름 · 신뢰도 · 위치(좌표)를 출력하고,
          박스가 그려진 사진을 창으로 보여줌 (아무 키나 누르면 닫힘)
"""
import cv2
from ultralytics import YOLO

# 탐지할 사진 경로 (다른 사진을 쓰려면 'zidane.jpg' 로 바꿔 보기)
path = 'test_image_dir/test1.jpg'

# ① 모델 불러오기
#    yolo11n.pt = 사람·자동차·개 등 80가지 물체를 미리 배운 YOLO 모델
model = YOLO('yolo11n.pt')

# ② 예측 (= 사진 속 물체 찾기)
#    결과는 리스트로 돌아오는데, 사진이 한 장이므로 첫 번째 [0] 만 꺼냄
r = model(path)[0]
print('물체 수 :', len(r.boxes))      # r.boxes = 찾은 물체(박스) 목록

# ③ 찾은 물체를 하나씩 출력
for box in r.boxes:
    name = r.names[int(box.cls)]                  # 물체 번호 → 이름 (예: 0 → person)
    conf = float(box.conf)                        # 신뢰도 : 0~1, 1에 가까울수록 확실
    x1, y1, x2, y2 = box.xyxy[0].int().tolist()   # 박스 위치 : 왼쪽 위 (x1,y1), 오른쪽 아래 (x2,y2)
    print(f'  {name} : {conf:.2f}  ({x1}, {y1}) ~ ({x2}, {y2})')

# ④ 박스가 그려진 사진을 창으로 보여주기
cv2.imshow('YOLO11 result', r.plot())   # r.plot() = 박스를 그린 사진을 만들어 줌
cv2.waitKey(0)                          # 키를 누를 때까지 창을 띄워 둠
cv2.destroyAllWindows()                 # 창 닫기
