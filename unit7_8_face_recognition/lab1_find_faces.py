"""
[실습 1] 얼굴 찾기 – 사진 속에 몇 명이 있을까?
교재: 14장 14.4

▶ 준비 : img/groups/team2.jpg  (단체 사진 – 11명)
▶ 실행 : python lab1_find_faces.py
▶ 결과 : 얼굴 좌표 목록과 사람 수가 출력되고, 얼굴마다 네모와 번호가 표시된 창이 뜸 (아무 키나 누르면 종료)
"""
import cv2
import face_recognition

# 1) 단체 사진 불러오기
image = face_recognition.load_image_file('./img/groups/team2.jpg')

# 2) 사진 속 모든 얼굴의 위치 찾기 → [(top, right, bottom, left), ...]
face_locations = face_recognition.face_locations(image)

# 3) 결과 출력
print(face_locations)
print(f'이 사진에는 {len(face_locations)}명이 있어요!')

# 4) 얼굴마다 초록 사각형 + 번호 표시 후 창으로 보기
display = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
for i, (top, right, bottom, left) in enumerate(face_locations, start=1):
    cv2.rectangle(display, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(display, str(i), (left, top - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

cv2.imshow('faces', display)
cv2.waitKey(0)
cv2.destroyAllWindows()
