# Data Intro Update for Proposal Slides

## Slide 6 (데이터셋 및 수집/정제 계획) - 수정안
- 본 프로젝트는 두 데이터셋을 분리 활용
  - **PlantNet-300K**: 종 분류(species classifier) 학습용
  - **PlantVillage**: 질병/건강 상태(disease classifier) 학습용
- PlantNet-300K EDA 핵심
  - 이미지: 306,146장
  - 클래스(종): 1,081종
  - split: train 243,916 / val 31,118 / test 31,112
- PlantVillage EDA 핵심
  - 이미지: 20,638장
  - 클래스: 15 (healthy 포함)
  - split: train 16,516 / val 4,122
- 정제/검증 계획
  - split 누수 방지(train/val/test 고정)
  - 라벨 매핑 파일(class_to_idx) 버전 관리
  - 클래스 불균형 대응(weighted sampler, weighted/focal loss)

## Slide 7 (EDA 결과) - 수정안
- PlantNet-300K long-tail 확인
  - 종별 최소 4장 / 중앙값 27장 / 최대 9,012장
  - max/min 불균형 비율: 2,253배
  - 10장 미만 종 291개, 20장 미만 종 474개
- PlantNet organ 분포
  - flower 176,531 / leaf 110,784 / fruit 11,277
- PlantVillage 불균형 확인
  - 클래스 max/min 비율 약 21.11배
- 학습 반영 포인트
  - species: 장꼬리(long-tail) 완화 전략 필수
  - disease: 클래스 가중치 + 오분류 상위 클래스 중심 개선

## 시각자료 제안
- 그래프 1: PlantNet split 분포(train/val/test)
- 그래프 2: PlantNet 종별 샘플수 히스토그램(로그축)
- 그래프 3: PlantVillage 클래스별 샘플수 bar chart
- 이미지: PlantNet 종 예시 3장 + PlantVillage 질병 예시 3장

## 근거 파일
- EDA 리포트: `EDA_PlantNet300K.md`, `EDA_PlantVillage.md`
- CSV: `reports_plantnet300k_species_counts.csv`, `reports_plantnet300k_split_counts.csv`, `reports_plantnet300k_organ_counts.csv`, `reports_class_distribution.csv`
