# 실습용 Docker 이미지(ultralytics-jetson:gui) 만들기 – JetPack 6 · Jetson 에서 처음 한 번
#   만들기 : cd ~/ai_vision_lab  →  docker build -t ultralytics-jetson:gui - < Dockerfile
#   확인   : docker images ultralytics-jetson
#   그다음 : 실습 폴더에서 ./run_docker.sh

# 1) 바탕 – Ultralytics 공식 JetPack 6 이미지 (PyTorch · TensorRT 10.7 · YOLO 포함, 내려받기 약 7.6GB)
FROM ultralytics/ultralytics:8.4.254-jetson-jetpack6

# 2) 창을 띄우는 데 필요한 시스템 라이브러리
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libice6 libx11-6 libxcb1 libxext6 && \
    rm -rf /var/lib/apt/lists/*

# 3) OpenCV 교체 – 공식 이미지의 headless 버전은 cv2.imshow 창이 안 뜨므로 창이 뜨는 버전으로 바꿈
RUN python3 -m pip uninstall -y opencv-python-headless opencv-python && \
    python3 -m pip install --no-cache-dir --no-deps opencv-python==4.14.0.94

# 4) 확인 – 창을 띄울 수 있는 OpenCV(QT)가 아니면 여기서 멈춤
RUN python3 -c "import cv2; print('OpenCV', cv2.__version__); assert 'QT' in cv2.currentUIFramework()"
