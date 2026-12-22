"""
[8.4.1] 예측 옵션 바꿔 보기 – classes · conf · imgsz (결과 사진을 화면으로 확인)
교재: 8장 8.4.1

▶ 준비 : 같은 폴더에 test_image_dir(실습 사진 4장)가 있어야 함
▶ 실행 : python lab3_options_img.py
▶ 결과 : 옵션에 따라 달라지는 박스 수 출력 + 결과 사진을 창으로 하나씩 보기 (터미널에서 Enter를 누르면 다음 사진)
"""
import sys, select
import cv2
from ultralytics import YOLO

model = YOLO('yolo11n.pt')   # 사전 학습된 YOLO11n 모델 불러오기


def show(title, img):
    """사진 창 띄우기 → 터미널에서 Enter를 누르면 창을 닫고 다음으로"""
    cv2.imshow(title, img)
    print('   → 터미널에서 Enter : 다음 사진')
    while not select.select([sys.stdin], [], [], 0)[0]:   # Enter가 들어올 때까지
        cv2.waitKey(100)                                  # 그동안 창이 계속 그려지도록
    sys.stdin.readline()                                  # 입력한 Enter 읽어 버리기
    cv2.destroyAllWindows()                               # 본 창은 닫기

# ① 사람(0번)만, 신뢰도 0.5 이상 → 멀리 있는 작은 사람(0.38)은?
#    classes=[0] : 0번 클래스(person)만 찾기
#    conf        : 신뢰도가 이 값보다 낮은 박스는 버림 (기본값 0.25)
for conf in (0.25, 0.5):
    r = model('test_image_dir/test4.jpg', classes=[0], conf=conf, verbose=False)[0]   # [0] : 사진 1장의 결과
    print(f'test4  사람만 conf={conf} : {len(r.boxes)}명')                              # 박스 수 = 찾은 사람 수
    show(f'test4 conf={conf}', r.plot())   # 박스를 그린 사진을 창으로 보기

# ② 입력 크기 키우기 → 뒤편의 작은 얼룩말이 더 잡힐까?
#    imgsz : 모델에 넣기 전 사진을 줄이는 크기 (기본값 640)
#            크게 하면 작은 물체를 더 잘 찾지만 그만큼 느려짐
for size in (640, 1280):
    r = model('test_image_dir/test2.jpg', imgsz=size, verbose=False)[0]
    print(f'test2  imgsz={size} : 박스 {len(r.boxes)}개')
    show(f'test2 imgsz={size}', r.plot())
