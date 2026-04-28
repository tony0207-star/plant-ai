# Session Resume Notes (2026-04-01)

## 완료된 것
- PlantVillage 데이터 EDA 완료
  - 고유 이미지: 20,638
  - 클래스: 15
  - train/val 분할: 16,516 / 4,122
- species 학습용 CSV 생성
  - 경로: data/processed/plantvillage/species_split.csv
  - 컬럼: image_path, label, species, split
- config 반영 완료
  - configs/species_train.yaml
    - format=csv
    - label_col=species
    - num_classes=3
    - pretrained=false
    - num_workers=0
    - epochs=2 (빠른 MVP 러닝용)
  - configs/disease_train.yaml
    - train/val -> data/processed/plantvillage
    - num_classes=15
    - weighted_sampler=true
    - pretrained=false
    - num_workers=0
    - epochs=2
- 학습 코드 보강
  - src/training/train_classifier.py
    - WeightedRandomSampler 지원
    - device가 cpu면 pin_memory=false
- 평가 코드 추가
  - src/training/evaluate_classifier.py

## 중단 시점
- species 학습 실행 중 사용자 중단됨
- 현재 models/species, models/disease에 체크포인트 없음

## 다음에 바로 실행할 명령
1) species 학습
   C:\Users\tony_\anaconda3\python.exe -m src.training.train_species --config configs/species_train.yaml

2) disease 학습
   C:\Users\tony_\anaconda3\python.exe -m src.training.train_disease --config configs/disease_train.yaml

3) 평가 리포트 생성
   C:\Users\tony_\anaconda3\python.exe -m src.training.evaluate_classifier --config configs/species_train.yaml --checkpoint models/species/best.pt --output_dir reports/species_eval
   C:\Users\tony_\anaconda3\python.exe -m src.training.evaluate_classifier --config configs/disease_train.yaml --checkpoint models/disease/best.pt --output_dir reports/disease_eval

4) 서비스 실행
   C:\Users\tony_\anaconda3\python.exe -m streamlit run app/streamlit_app.py

## 참고
- CPU 환경(torch 2.11.0+cpu, cuda=False)
- pretrained=true면 외부 다운로드가 필요해 네트워크 제약에서 실패하므로 현재는 pretrained=false로 설정해둠
