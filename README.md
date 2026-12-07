# Component 4: Gap Analysis

Builds the regional skill-gap index (demand share minus supply share) for each skill, skill group and region. It then flags emerging and declining skills with the Mann-Kendall test and k-means clustering, and forecasts 12 months of demand with naive, Holt and ARIMA models scored by rolling-origin validation.

**Owner:** Ighodaro Benjamin Osadebamwen
**Input:** `../Skill-Extraction/output/skill_demand.csv` and `../Curriculum-Skills/output/skill_supply.csv`
**Output:** `output/gap_index.csv`

If the input above is missing, the component uses `sample_data/` instead so it can run on its own.

---

## 1. Create and activate a virtual environment

Windows:

```
python -m venv .venv
.venv\Scripts\activate.bat
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install libraries

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Run the tests

```
python -m pytest
```

Each test prints its own result, and a summary line appears at the end.

## 4. Run

```
python run_gap_analysis.py
python make_reports.py
```

`make_reports.py` saves the charts (300 dpi PNG), results tables and test results for the dissertation to `reports/`. Charts built on sample or placeholder data carry a red note saying so.

## 5. One-step setup (optional)

Windows: `setup_and_run.bat`
macOS / Linux: `bash setup_and_run.sh`

These scripts create the environment, install the libraries, run the tests, run the component and write the reports.

## Folder structure

```
Gap-Analysis/
├── README.md
├── requirements.txt
├── setup_and_run.bat
├── setup_and_run.sh
├── run_gap_analysis.py    entry point: gap index, trends, clustering and forecasts
├── gap.py                 demand and supply shares, gap index by skill, skill group and year, small-cell flags
├── trends.py              monthly shares, moving-average smoothing, Mann-Kendall test, k-means trajectory clusters
├── forecast.py            naive, Holt and ARIMA forecasts with MAE, RMSE, MAPE and SMAPE
├── config.yaml            thresholds, smoothing window and forecast settings
├── sample_data/           fallback inputs: demand and supply tables from the sample runs
├── make_reports.py      writes charts, tables and test results to reports/
├── report_style.py      shared chart style (warm palette, 300 dpi)
├── reports/             charts, tables and test results for the dissertation
├── output/                files this component produces
└── tests/
    ├── conftest.py
    └── test_gap.py
```

## Outputs

| File | Description |
|---|---|
| `output/gap_index.csv` | gap per skill and region, including All Scotland, with rank and small-cell flag |
| `output/gap_index_by_group.csv` | gap per skill group and region |
| `output/gap_by_year.csv` | gap per skill, region and year, with supply held constant within each year |
| `output/trends.csv` | Mann-Kendall tau, p-value, trend label and trajectory cluster per skill and region |
| `output/monthly_demand.csv` | monthly adverts and share per skill and region |
| `output/forecasts.csv` | observed series and 12-month forecast with 95% interval for the top skills |
| `output/forecast_metrics.csv` | rolling-origin MAE, RMSE, MAPE and SMAPE per model and skill |

| `reports/reports_index.csv` | list of every chart and table in `reports/`, with what it shows and whether it uses real or sample data |
| `reports/test_results.txt` | full test output; `test_summary.csv` and `test_cases.csv` summarise it |

## Run order

This component runs after **Curriculum Skills (Component 3)** and before **Dashboard (Component 5)**.

## Notes

- Months come from each advert's posting date. With a single snapshot, older months contain only adverts still live on the collection day, so demand appears to rise towards the snapshot date. Trends and forecasts become meaningful once Component 1 has collected weekly snapshots.
- An LSTM is not included, to keep installation light; add it as a fourth model in `forecast.py` if needed.

## Troubleshooting

- **"Fatal error in launcher"** or **"cannot import name"** from pip: delete `.venv`, create it again, and always use `python -m pip`.
- **Input not found:** run the previous component first, or the sample data will be used.
- **Access denied** when deleting `.venv`: close the editor, or move the project out of OneDrive.
