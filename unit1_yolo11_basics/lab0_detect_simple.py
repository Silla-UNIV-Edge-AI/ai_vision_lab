from ultralytics import YOLO                    # 준비: Ultralytics 가져오기
model = YOLO('yolo11n.pt')                      # ① 모델 불러오기
results = model('test_image_dir/test1.jpg')     # ② 사진 넣기
results[0].show()
