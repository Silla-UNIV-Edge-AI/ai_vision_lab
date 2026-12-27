"""
[실습 7] TensorRT로 속도 높이기 (Jetson 전용)
교재: 13장 13.4

▶ 준비 : Docker 컨테이너 안에서 실행 (./run_docker.sh 로 들어감) – 교재 12.1.2
▶ 실행 : python3 lab7_tensorrt.py
▶ 결과 : yolo11n-pose.engine 생성 후 웹캠 실행 (q 키로 종료)
"""
# 실습 7. TensorRT로 속도 올리기 (Jetson에서 실행)
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")
model.export(format="engine", half=True)      # .pt -> .engine (몇 분 걸림)

fast_model = YOLO("yolo11n-pose.engine")      # 변환된 엔진 불러오기
# 웹캠으로 실행 (q 키로 종료) – stream=True: 지난 장면을 메모리에 쌓지 않음
recent = fps = 0                              # recent = 최근 15프레임의 처리 시간 합 (ms)
for i, result in enumerate(fast_model.predict(source=0, stream=True)):
    recent += sum(result.speed.values())      # 전처리 + 모델 추론 + 후처리 (ms)
    if (i + 1) % 15 == 0:                     # 15프레임(약 0.5초)마다 FPS 새로 고침
        fps = 15000 / recent
        recent = 0
    image = result.plot(boxes=False)          # 점과 뼈대만 그리기 (박스 없음)
    cv2.putText(image, f"FPS {fps:.1f}", (10, 30),   # 화면 왼쪽 위 : 실시간 FPS
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("yolo11n-pose.engine (TensorRT)", image)
    if cv2.waitKey(1) == ord("q"):            # q 키를 누르면 끝
        break

cv2.destroyAllWindows()
