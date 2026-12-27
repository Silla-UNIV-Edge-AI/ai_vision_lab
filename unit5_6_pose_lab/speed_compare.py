"""
[실습 7] pose 모델의 속도(.pt · .engine)를 재서 표로 보기
교재: 13장 13.4 (10.4 ③의 speed_compare.py 에서 모델 이름 · task · imgsz · show_boxes 를 바꾼 코드)

▶ 준비 : lab7_tensorrt.py 를 먼저 실행해 yolo11n-pose.engine 을 만들어 둠
▶ 실행 : python3 speed_compare.py   (컨테이너 안)
▶ 결과 : .pt 창은 다 재면 저절로 닫히고, .engine 창은 q 키를 누를 때까지 계속 나옴 → 닫으면 표 출력
"""
import os

import cv2
from ultralytics import YOLO

SKIP, COUNT = 30, 200   # 처음 30프레임(준비 구간)은 빼고, 다음 200프레임의 평균을 냄
REFRESH = 15            # 화면의 FPS 는 15프레임(약 0.5초)마다 새로 고침

rows = []
for name in ['yolo11n-pose.pt', 'yolo11n-pose.engine']:
    if not os.path.exists(name):
        print(name, '파일이 없어 건너뜁니다')
        continue
    print(name, '측정 중 ...')
    engine = 'TensorRT' if name.endswith('.engine') else 'PyTorch'
    infer = total = n = 0               # n = 잰 프레임 수
    recent = fps = 0                    # recent = 최근 15프레임의 처리 시간 합 (ms)
    results = YOLO(name, task='pose')(
        0,                              # 첫 번째 웹캠
        imgsz=640, rect=False,          # 모든 모델을 640x640 으로 똑같이 계산
        stream=True, verbose=False)
    for i, r in enumerate(results):
        recent += sum(r.speed.values())
        if (i + 1) % REFRESH == 0:
            fps = 1000 * REFRESH / recent
            recent = 0
        frame = r.plot(boxes=False)     # 창에는 점과 뼈대만 (박스 없음)
        cv2.putText(frame, f'FPS {fps:.1f}', (10, 30),   # 화면 왼쪽 위 : 실시간 FPS
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow(f'{name} ({engine})', frame)
        if SKIP <= i < SKIP + COUNT:
            infer += r.speed['inference']     # 모델 추론 시간 (ms)
            total += sum(r.speed.values())    # 전처리 + 모델 추론 + 후처리 (ms)
            n += 1
            if n == COUNT and engine == 'TensorRT':
                print('측정 끝 – 창에서 q 키를 누르면 표가 나옵니다')
        if cv2.waitKey(1) == ord('q') or (n == COUNT and engine == 'PyTorch'):   # .engine 창은 q 로만 닫음
            break
    results.close()                     # 웹캠과 창을 닫고 다음 모델로
    cv2.destroyAllWindows()
    if n:                               # q 로 일찍 닫으면 그때까지 잰 만큼만 평균
        rows.append((name, infer / n, total / n))

print(f"\n{'model':<20}{'inference':>12}{'total':>12}{'FPS':>8}{'speedup':>10}")
for name, infer, total in rows:
    speedup = rows[0][2] / total        # 첫 줄(yolo11n-pose.pt)보다 전체 시간이 몇 배 빠른가
    print(f'{name:<20}{infer:>9.1f} ms{total:>9.1f} ms{1000 / total:>8.0f}{speedup:>9.1f}x')
