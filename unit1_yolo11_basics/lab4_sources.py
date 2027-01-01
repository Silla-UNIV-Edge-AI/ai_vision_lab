"""
[7.5.2] 입력 소스 바꾸기 – 인터넷 사진(강의 예제 zidane.jpg)과 웹캠
교재: 7장 7.5.2

▶ 준비 : 인터넷 연결, (웹캠) 카메라와 모니터
▶ 실행 : python lab4_sources.py          → 인터넷 사진
         python lab4_sources.py webcam   → 웹캠 실시간 탐지 (결과 창에서 q 키로 종료)
▶ 결과 : 사람 · 넥타이가 탐지된 결과 창, 웹캠 화면 위 실시간 박스
"""
import sys                               # 명령줄 인자(sys.argv) 읽기
import cv2
from ultralytics import YOLO

model = YOLO('yolo11n.pt')

if 'webcam' not in sys.argv:
    # ① 인터넷 사진 : source에 주소(URL)를 넣으면 내려받아 바로 탐지
    results = model('https://ultralytics.com/images/zidane.jpg', save=True)
    results[0].show()                    # 박스가 그려진 결과 창
else:
    # ② 웹캠 : source=0(첫 번째 카메라), stream=True로 프레임을 하나씩 처리
    #    stream=True  : 결과를 한꺼번에 모으지 않고 프레임마다 꺼내 씀 (메모리 절약)
    #    창은 직접 띄워야 q 키 종료를 감지할 수 있음 (Ultralytics의 show=True는 키 입력을 처리하지 않음)
    for r in model(0, stream=True, verbose=False):
        cv2.imshow('webcam', r.plot())                  # 박스를 그린 프레임을 창으로 보여 줌
        print(f'{len(r.boxes)}개 탐지', end='\r')        # end='\r' : 줄을 바꾸지 않고 같은 줄에 덮어쓰기
        if cv2.waitKey(1) & 0xFF == ord('q'):           # 창 포커스에서 q → 종료
            break
    cv2.destroyAllWindows()
