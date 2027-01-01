"""
[7.5.4] 다섯 가지 작업 – 모델 파일만 바꾸기 (분류 · 탐지 · 분할 · 자세 추정 · 회전 객체 탐지)
교재: 7장 7.5.4

▶ 준비 : 같은 폴더에 test_image_dir, 인터넷 연결 (모델과 항공 사진을 처음 한 번 내려받음)
▶ 실행 : python lab5_five_tasks.py
▶ 결과 : 작업별 결과 출력, 결과 사진은 runs/classify · detect · segment · pose · obb 폴더에 저장
"""
from ultralytics import YOLO
 
# ① 같은 사진, 네 가지 작업 : 모델 파일 이름만 바꾸기
photo = 'test_image_dir/test4.jpg'
for name in ('yolo11n-cls.pt', 'yolo11n.pt', 'yolo11n-seg.pt', 'yolo11n-pose.pt'):
    r = YOLO(name)(photo, save=True, verbose=False)[0]
    print(f'{name:16s} → {r.verbose()}')
 
# ② 회전 객체 탐지 : 위에서 내려다본 항공 사진용
photo = 'https://ultralytics.com/images/boats.jpg'
r = YOLO('yolo11n-obb.pt')(photo, save=True, verbose=False)[0]
print(f'yolo11n-obb.pt   → {r.verbose()}')
