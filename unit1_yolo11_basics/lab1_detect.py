"""
사진 4장을 한꺼번에 탐지하고, 첫 번째 사진의 결과를 출력하고 화면에 보여주는 예제
Jetson Orin Nano에서 실행 바람

▶ 실행 : python lab1_detect.py
▶ 결과 : 물체 수 · 클래스 번호 · 신뢰도를 출력하고, 박스가 그려진 첫 번째 사진이 창으로 뜸 (아무 키나 누르면 종료)
"""
import os
import cv2
from ultralytics import YOLO

# ① 모델 불러오기
#    yolo11n.pt = 사람·자동차·개 등 80가지 물체를 미리 배운 YOLO 모델
model = YOLO('yolo11n.pt')

# ② 예측 (= 사진 속 물체 찾기)
#    '*.jpg' 는 "폴더 안의 jpg 사진 전부"라는 뜻 → 사진 4장을 한 번에 처리
#    결과는 사진마다 하나씩, 총 4개가 리스트로 돌아옴
#    save=True 로 바꾸면 박스 그린 사진을 runs/detect 폴더에 저장
results = model('test_image_dir/*.jpg', save=False)

# 첫번째 사진 처리
r = results[0]
print('type', type(results))
print('len', len(r.boxes))
print('path',os.path.basename(r.path))
print('cls',r.boxes.cls)
print('conf', r.boxes.conf)
cv2.imshow('YOLO11 result', r.plot())
cv2.waitKey(0)

# # ③ 결과를 한 장씩 확인하기
# for r in results:                  # r = 사진 한 장의 탐지 결과
#     # 사진 파일 이름과 찾은 물체 개수 출력 (r.boxes = 찾은 물체 목록)
#     print(os.path.basename(r.path), '물체 수 :', len(r.boxes))
#     cv2.imshow('YOLO11 result', r.plot())   # 박스가 그려진 사진을 창으로 보여줌
#     cv2.waitKey(0)                          # 아무 키나 누르면 다음 사진

# cv2.destroyAllWindows()                     # 창 닫기
