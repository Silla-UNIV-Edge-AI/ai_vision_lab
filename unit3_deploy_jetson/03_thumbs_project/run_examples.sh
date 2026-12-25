#!/bin/bash
# [10.5.5] STEP 9 · 10 명령 모음 – 모델 옮기기 → 변환 → 예측 (교재의 상자와 같은 내용)
# ※ 한꺼번에 실행하는 스크립트가 아닙니다. 필요한 줄만 복사해서 실행하세요.
echo "한 줄씩 복사해서 실행하세요: cat $0"
exit 0

# STEP 9-1. 모델과 사진 옮기기 – Jetson 터미널에서
cd ~/ai_vision_lab/unit3_deploy_jetson/03_thumbs_project
cp ~/Downloads/best_thumbs.pt best.pt       # Colab에서 받은 모델 → 이름을 best.pt 로
cp ~/Downloads/my_photo.jpg .               # 내 손 사진
ls -lh best.pt my_photo.jpg
ls /dev/video*                              # USB 웹캠 연결 확인

# STEP 9-2. 변환하기 전에 best.pt 로 확인
./run_docker.sh                             # 들어가기 (아래는 모두 컨테이너 안에서)
python3 predict.py my_photo.jpg --model best.pt --show

# STEP 9-3. TensorRT 엔진으로 변환 (10분 이상, 처음 한 번) – imgsz 는 학습과 같은 640
yolo export model=best.pt format=engine half=True imgsz=640 workspace=2
ls -lh best.*

# STEP 10. 예측 (모델: best.engine 자동 선택)
python3 predict.py my_photo.jpg --show       # 사진 → my_photo_result.jpg
python3 predict.py --webcam                  # 웹캠 실시간 (q 종료, FPS 표시)
python3 predict.py --webcam --conf 0.3       # 놓치는 손이 많을 때
python3 predict.py --webcam --conf 0.7       # 엉뚱한 것을 잡을 때
# CPU 추론 (.engine 은 GPU 전용)
python3 predict.py my_photo.jpg --model best.onnx --device cpu
exit                                         # 나오기

# 참고: 다른 카메라 번호(--cam 1)를 쓰려면 run_docker.sh 의 CAM 줄을 고치고
#       docker rm -f ai_vision 으로 컨테이너를 지운 뒤 다시 들어갑니다.
