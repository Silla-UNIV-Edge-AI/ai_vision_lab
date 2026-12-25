"""
[10.5 · 선택] Jetson에서 직접 학습할 때만 사용 – Thumbs-up / Thumbs-down 데이터셋 내려받기 (Roboflow Universe, CC BY 4.0)
교재: 10장 10.5.5의 선택 상자 (기본 실습은 Colab 노트북 Thumbs_finetuning_step_by_step.ipynb 에서 데이터를 받음)

▶ 준비 : pip install roboflow, 환경 변수 ROBOFLOW_API_KEY 설정 (교재 9.1.3 · 9.2.2 STEP 2-3)
         Linux/Jetson: export ROBOFLOW_API_KEY=내키   /  Windows: set ROBOFLOW_API_KEY=내키
▶ 실행 : python download_dataset.py
▶ 결과 : dataset/ 폴더 (data.yaml, train/valid/test)
"""
import os
from roboflow import Roboflow

api_key = os.environ.get("ROBOFLOW_API_KEY")
if not api_key:
    raise SystemExit("ROBOFLOW_API_KEY 가 없습니다. 먼저 export ROBOFLOW_API_KEY=내키 (Windows: set ROBOFLOW_API_KEY=내키)")

rf = Roboflow(api_key=api_key)
project = rf.workspace("mendeteksi-thumbs-up-thumbs-down").project("thumbs-up-thumbs-down-zobmd")
dataset = project.version(3).download("yolov11", location="dataset")
print("저장 위치:", dataset.location)
print(open(os.path.join("dataset", "data.yaml"), encoding="utf-8").read())   # nc: 2, names 순서 확인
