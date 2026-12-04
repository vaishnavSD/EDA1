# E-commerce EDA Capstone

An end-to-end exploratory data analysis project for the supplied e-commerce transaction dataset. It preserves the raw data, cleans it reproducibly in chunks, and generates analysis charts and PDF reports.

**GitHub repository:** [vaishnavSD/EDA1](https://github.com/vaishnavSD/EDA1)

## Project structure

```text
EDA1/
├── data/
│   ├── raw/              # Original source CSV (not modified by the pipeline)
│   └── processed/        # Generated cleaned CSV and preserved legacy clean.csv
├── notebooks/
│   └── capstone-eda.ipynb
├── reports/              # PDF reports and machine-readable audit/metrics JSON
├── scripts/
│   ├── data_cleaning.py
│   └── generate_reports.py
├── tests/
│   └── test_data_cleaning.py
├── visualizations/       # Generated PNG charts
├── EDA1.ipynb            # Original analysis, retained as the working foundation
├── requirements.txt
└── README.md
```

The original notebook is retained at the project root and copied to `notebooks/capstone-eda.ipynb`. The previous `clean.csv` is preserved as `data/processed/legacy-clean.csv`; it is not treated as the newly validated output.

## Requirements and setup

- Python 3.10 or later
- The source CSV at `data/raw/ecommerce-transactions-raw.csv`
- Sufficient disk space for the raw and generated CSVs, reports, and charts

From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the project

Run the focused cleaning tests:

```powershell
python -m unittest discover -s tests -v
```

Clean the source CSV and write an audit summary:

```powershell
python scripts\data_cleaning.py
```

The cleaner reads and writes in chunks. Optional arguments:

```powershell
python scripts\data_cleaning.py --input data\raw\ecommerce-transactions-raw.csv --output data\processed\ecommerce-transactions-cleaned.csv --summary reports\data-cleaning-summary.json --chunksize 100000
```

Generate charts, the cleaning report, the EDA report, and the executive summary:

```powershell
python scripts\generate_reports.py
```

Open `notebooks/capstone-eda.ipynb` in Jupyter or VS Code to explore the question-by-question analysis. It loads the raw source CSV and preserves the earlier labeled A1–H5 analysis and charts.

## Generated deliverables

- `data/processed/ecommerce-transactions-cleaned.csv`
- `reports/data-cleaning-summary.json`
- `reports/data-cleaning-report.pdf` (3 pages)
- `reports/eda-report.pdf` (6 pages)
- `reports/executive-summary.pdf` (1 page)
- `reports/eda-metrics.json`
- PNG charts under `visualizations/`

## Calculation rules and limitations

- Revenue for this analysis follows the requested formula: `final_price * quantity * 1.18`. This is a billed-revenue estimate using an assumed 18% GST uplift; it is not profit or a tax determination.
- The cleaner preserves supplied `final_price` and `gst_amount`, reports GST mismatches, recalculates delivery duration from valid dates, and retains negative shipping values for review.
- Exact duplicate source rows are removed, keeping the final occurrence. Invalid dates become missing; dates before the transaction date are removed. Discounts outside 0–100 are reset to zero without reconstructing the supplied final price.
- Return-rate denominators include rows with a valid return flag. Invalid flags are excluded rather than silently treated as non-returns.
- CLV is total billed spend per user across the observed years; segment-level CLV includes only users with a consistent segment label.
- COD savings and other executive-summary impacts are explicitly labeled scenarios based on stated assumptions, not realized savings or forecasts.
- The dataset does not provide cost of goods sold, promised delivery/SLA dates, geographic distance, urban/rural mapping, market population, or acquisition costs. Profit margin, on-time delivery, causal relationships, and market penetration therefore cannot be reliably measured.

Large raw and processed CSV files are excluded from Git by `.gitignore`. Keep a secure backup of the supplied source dataset; the project does not delete or overwrite it.
