"""
[7장 첫 실습 전체 코드] lab1_detect.py(7.3.2)와 lab2_analyze.py(7.3.4)를 한 파일로 합친 버전
교재: 7장 7.3.2 · 7.3.4 (교재에는 전체 코드를 따로 싣지 않음)

▶ 준비 : pip install ultralytics, test_image_dir.zip을 같은 폴더에 두기
▶ 실행 : python yolo11_pretrained_full.py
▶ 결과 : runs/detect/predict 폴더의 결과 사진 4장, 사진별 물체 개수와 박스 정보 출력
"""
import os
import zipfile
from collections import Counter
from ultralytics import YOLO

# ===== STEP 2. 준비 · 모델 불러오기 · 예측 =====
# 사진 폴더가 없으면 압축 풀기
if not os.path.isdir('test_image_dir'):
    zipfile.ZipFile('test_image_dir.zip').extractall('test_image_dir')

# 모델 불러오기 (80가지 물체를 미리 학습)
model = YOLO('yolo11n.pt')
# 사진 전체 예측 → results : 사진별 결과 리스트 (save=True : 결과 사진 저장)
results = model(source='test_image_dir/*.jpg', save=True)
print('결과 폴더 :', results[0].save_dir)          # STEP 3 : 이 폴더의 첫번째 사진이 저장된 폴더 경로

# ===== STEP 4. 결과를 코드로 읽기 =====
for r in results:            # r : 사진 한 장의 결과
    # 물체 번호 → 이름 (0 → 'person')
    names = [model.names[int(c)] for c in r.boxes.cls]
    # 물체별 개수 출력 (예: {'person': 2, 'tie': 1})
    print(os.path.basename(r.path), dict(Counter(names)))
    for box in r.boxes:      # box : 물체 하나
        # 왼쪽 위 (x1, y1), 오른쪽 아래 (x2, y2)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        # 이름, 신뢰도(0~1), 좌표 출력
        print(f'   {model.names[int(box.cls)]:12s} {float(box.conf):.2f}  ({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})')
