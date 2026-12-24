"""
[10.4 ③] 세 형식(.pt · .onnx · .engine)의 속도를 재서 표로 보기

▶ 실행 : python3 speed_compare.py   (컨테이너 안, best.* 세 파일이 있는 폴더에서)
"""
import os

from ultralytics import YOLO

SKIP, COUNT = 30, 200   # 처음 30프레임(준비 구간)은 빼고, 다음 200프레임의 평균을 냄

rows = []
for name in ['best.pt', 'best.onnx', 'best.engine']:
    if not os.path.exists(name):
        print(name, '파일이 없어 건너뜁니다')
        continue
    print(name, '측정 중 ...')
    infer = total = n = 0               # n = 잰 프레임 수
    results = YOLO(name, task='detect')(
        0,                              # 첫 번째 웹캠
        imgsz=416, rect=False,          # 세 형식 모두 416x416 으로 똑같이 계산
        stream=True, verbose=False, show=True)
    for i, r in enumerate(results):
        if i >= SKIP:
            infer += r.speed['inference']     # 모델 추론 시간 (ms)
            total += sum(r.speed.values())    # 전처리 + 모델 추론 + 후처리 (ms)
            n += 1
        if n == COUNT:
            break
    results.close()                     # 웹캠을 닫고 다음 모델로
    if n:                               # q 로 일찍 닫으면 그때까지 잰 만큼만 평균
        rows.append((name, infer / n, total / n))

print(f"\n{'model':<12}{'inference':>12}{'total':>12}{'FPS':>8}{'speedup':>10}")
for name, infer, total in rows:
    speedup = rows[0][2] / total        # 첫 줄(best.pt)보다 전체 시간이 몇 배 빠른가
    print(f'{name:<12}{infer:>9.1f} ms{total:>9.1f} ms{1000 / total:>8.0f}{speedup:>9.1f}x')
