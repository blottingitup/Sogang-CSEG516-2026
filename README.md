# 실제 소매 판매 데이터를 활용한 강화학습 기반 동적 재고 관리 최적화
[![Python](https://img.shields.io/badge/Python%203.10-3776AB?logo=python&logoColor=white)](https://docs.python.org/3.10/)

### `Results/` 디렉토리에 대하여
- `Results/` 디렉토리는 보고서에 사용된 실험의 결과들을 그대로 담고 있음
- `trajectories.csv`는 원본 데이터의 일부를 포함하므로 업로드하지 않음
- 실제 실행을 위해서는 `Results/` 디렉토리를 제외하고 `Project/` 디렉토리만 별개로 분리해서 사용

---
### 실행 전
- 실행 환경: Python 3.10
- 패키지 설치: `requirements.txt`
- 가상환경 사용 권장
```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

---
### 데이터 다운로드 및 전처리
- 데이터: M5 Walmart Sales Data
- 수동 다운로드(권장):
  - [HuggingFace](https://huggingface.co/datasets/kashif/M5/tree/main)(권장)
  - [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
  - `calendar.csv`와 `sales_train_evaluation.csv`만 있으면 됨
  - 다운로드 이후에 `data/raw` 디렉토리에 저장
```text
.
├── data/
│    └── raw/
│        ├── calendar.csv
│        └── sales_train_evaluation.csv
├── check_data.py
├── experiments.py
├── inventory.py
├── preprocess.py
├── requirements.txt
├── smoke_demo.py
└── test_inventory.py
```
- 수동 다운로드 후 전처리
```bash
python preprocess.py --offline
```

- 혹은 CLI로 다운로드 및 전처리(수동 다운로드 권장):
```bash
kaggle auth login
python preprocess.py
```

- 전처리 완료 후 `data/`에 다음과 같이 2개의 파일이 생성됨
```text
data/
├── raw/
│    └── calendar.csv
│    └── sales_train_evaluation.csv
├── processed.csv  
└── processed.json
```


(권장 X)
> 다른 매장·상품을 지정하려면 `--store`, `--item`, 경로 변경은 `--raw-dir` 옵션을 사용 가능  
> 예: `python preprocess.py --store TX_1 --offline`

---
### 본 실험
```bash
python experiments.py --episodes 2000 --seeds 0 1 2 3 4 --extended --out results
```

> `--out` 옵션의 저장 디렉토리는 비어있어야 함  
> 결과를 덮어쓰지 않으려면 `--out` 옵션에서 새로운 디렉토리를 지정해야 함

---
### 결과 파일
최종 실험 후 `results/`에 생성되는 파일 목록

| 파일 | 용도 |
|---|---|
| `run_config.json` | 날짜, SKU, seed, 학습 설정 |
| `data_stats.csv` | Train/Val/Test 기술통계 (빠른 실험은 Test 제외) |
| `metrics.csv`, `summary.csv` | 개별 seed 결과 및 평균/95% CI 반폭 |
| `learning.csv` | 학습 에피소드별 평균 일일 보상 |
| `baseline_params.csv` | Validation에서 선택한 규칙 파라미터 |
| `trajectories.csv` | 첫 seed의 main 정상 수요 일별 주문/판매/재고/비용 |
| `coverage.csv` | 상태/행동 방문 비율 및 업데이트 횟수 |
| `paired_state_ablation.csv` | 같은 seed의 상태 비교 비용 차이 및 CI |
| `q_tables/` | Q-table 및 방문 횟수 NPY |
| `figures/` | 아래 결과 그래프 |

| 그래프 | 해석 |
|---|---|
| `01_demand.png` | 판매량 기반 수요 시계열, 날짜 분할 |
| `02_learning.png` | 50 episode 이동평균 보상 및 seed CI (Full State) |
| `03_cost.png` | 주요 정책의 평균 일일 비용 |
| `04_breakdown.png` | 비용 구성 비교 |
| `05_policy.png` | 대표 첫 seed Q-Learning Full 정책 heatmap, 미방문 상태 공백 |
| `06_state_ablation.png` | Inventory-only / Full 비교 |
| `07_penalty.png` | 품절 비용에 따른 재고·수요 충족률 (`--extended`) |
| `08_alpha.png` | 학습률별 Validation 비용 (`--extended`) |
| `09_gamma.png` | 할인율별 Validation 비용 (`--extended`) |
| `10_robustness.png` | 수요 배수별 main 정책 fill rate |

---
### 전처리 검증 및 빠른 실험 (본 실험 X) (선택)
- `data/data_stats.csv` 생성
```bash
python check_data.py
python experiments.py --episodes 100 --seeds 0 1 --validation-only --out results_quick
```

---
### 실제 데이터 없이 코드만 검증 (선택)
```bash
python smoke_demo.py
python check_data.py --data demo/synthetic_processed.csv --out demo/data_stats.csv
python experiments.py --data demo/synthetic_processed.csv --out demo/results --episodes 20 --seeds 0 1 --extended
```

> 실제 데이터가 아니라 합성 데이터로 코드 검증이 이루어짐  
> 데이터와 결과는 `demo/`에 분리해서 저장됨
