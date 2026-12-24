"""
사전 학습 모델(yolo11n.pt)로 사진 4장을 한 번에 탐지하고 결과 사진을 저장하는 예제 (교재 8.3.4 STEP 2)

▶ 준비 : 같은 폴더에 test_image_dir(실습 사진 4장) 또는 test_image_dir.zip이 있어야 함
▶ 실행 : python lab1_detect.py
▶ 결과 : 박스가 그려진 사진 4장이 runs/detect/predict 폴더에 저장됨 (마지막 줄에 폴더 경로 출력)
"""
import os
import zipfile
from ultralytics import YOLO

# ① 실습 사진 준비 : test_image_dir.zip → test_image_dir 폴더
if not os.path.isdir('test_image_dir'):
    zipfile.ZipFile('test_image_dir.zip').extractall('test_image_dir')
print('사진 :', sorted(os.listdir('test_image_dir')))

# ② 사전 학습 모델 불러오기 (처음 실행 때 yolo11n.pt 자동 다운로드)
model = YOLO('yolo11n.pt')
print('클래스 수 :', len(model.names))                    # 80 (COCO)
print('0번, 63번 :', model.names[0], model.names[63])     # 번호 → 이름

# ③ 예측 – 핵심은 이 한 줄!
results = model(source='test_image_dir/*.jpg', save=True)
print('결과 폴더 :', results[0].save_dir)
