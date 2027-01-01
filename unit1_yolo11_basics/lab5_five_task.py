# lab5_five_tasks.py ▶ 실행: python lab5_five_tasks.py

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
