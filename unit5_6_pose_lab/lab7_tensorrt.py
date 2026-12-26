"""
[실습 7] TensorRT로 속도 높이기 (Jetson 전용)
교재: 13장 13.4

▶ 준비 : Docker 컨테이너 안에서 실행 (./run_docker.sh 로 들어감) – 교재 12.1.2
▶ 실행 : python3 lab7_tensorrt.py
▶ 결과 : yolo11n-pose.engine 생성 후 웹캠 실행 (q 키로 종료)
"""
# 실습 7. TensorRT로 속도 올리기 (Jetson에서 실행)
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")
model.export(format="engine", half=True)      # .pt -> .engine (몇 분 걸림)

fast_model = YOLO("yolo11n-pose.engine")      # 변환된 엔진 불러오기
# 웹캠으로 실행 (q 키로 종료) – stream=True: 지난 장면을 메모리에 쌓지 않음
for result in fast_model.predict(source=0, show=True, show_boxes=False, stream=True):
    pass                                      # 창에 점과 뼈대만 보여 줌 (박스 없음)
