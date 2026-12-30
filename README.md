# Superstore Giant — Business Intelligence & Leakage-Free ML Regression

End-to-end exploratory data analysis, statistical hypothesis testing, customer RFM+profit segmentation, **leakage-free multi-track ML regression** (`Sales` and `Profit`), **exact TreeSHAP explainability**, **Conformalized Quantile Regression (CQR)** uncertainty intervals, and a **counterfactual profit optimization simulator** on the [Superstore Dataset Final (Kaggle)](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final).

---

## Repository Contents

| File | Description |
|---|---|
| `Superstore_ML_Regression_and_Business_Insights.ipynb` | Executed Jupyter notebook (29 cells, 14 high-resolution plots, full code + outputs) |
| `Superstore_ML_Regression_and_Business_Insights.pdf` | Complete 45-page project report PDF containing all code, tables, charts, and results |
| `archive (1)/Sample - Superstore.csv` | Raw Superstore dataset (`9,994` line items across `5,009` orders, 2014–2017) |
| `requirements.txt` | Python dependencies required to reproduce the notebook |

---

## Key Business Insights (2014–2017)

- **Overall Scale:** `$2,296,919` revenue and `$286,409` net profit (`12.47%` net margin), with `1,870` losing line items (`18.71%`).
- **The 30% Discount Cliff:** Orders at `0%` discount have a **`0.00%` loss rate** (`mean +$66.90`), `20%` discount has `13.73%` losses, **`30%` discount jumps to `91.59%` losses** (`mean -$45.83`), and **`>=45%` discounts lose money `100%` of the time**.
- **Root Cause of State Losses ("Bleeding-10" States):** Every bottom-10 state (`TX, OH, PA, IL, NC, CO, TN, AZ, FL, OR`) has **`0.0%` zero-discount orders** (`Min_Discount = 20%`, up to `70%–80%`), whereas top-margin states (`VA, IN, GA, KY, MN`) operate at `0%` discount.
- **Category & Product Strategy:**
  - **Expand / Target:** `Copiers` (`+$55.6K`, `37.2%` margin, `0%` losses), `Phones` (`+$44.5K`), `Accessories` (`+$41.9K`), and `Paper` (`+$34.1K`, `43.4%` margin, `0%` losses). Top `20%` of profitable SKUs drive `77.8%` of positive profit.
  - **Reprice / Restrict Promos:** `Tables` (`-$17.7K`, `-8.6%` margin, `63.6%` loss rate), `Bookcases` (`-$3.5K`), and `Supplies` (`-$1.2K`).
- **Customer Segments & RFM Clustering:** `Home Office` achieves the highest net margin (`14.05%`) vs. `Corporate` (`13.03%`) and `Consumer` (`11.55%`). K-Means clustering across `793` customers identifies `155` lifetime-unprofitable buyers concentrated in the `Discount-Subsidized Bleeders` cluster (`27%` avg discount).

---

## Leakage-Free ML Regression Results (2017 Chronological Holdout)

All models were trained strictly on `2014–2016` (`6,681` rows) with `4-fold GroupKFold(Order ID)` cross-validation and an empirical-Bayes out-of-fold catalog encoder (`OOFHierarchyCatalogEncoder`), then evaluated on unseen `2017` transactions (`3,312` rows, including `107` cold-start SKUs):

| Track | Best Model | 2017 Test R² | RMSE | MAE | MedAE | Additional Metric |
|---|---|---|---|---|---|---|
| **Track 1: `Sales` (Revenue)** | `Ridge (OOF SKU, Raw Target)` | `0.8519` | `$225.20` | `$77.85` | `$36.65` | `ExtraTrees (Log1p+Smear)`: `Log-R² = 0.9505`, `RMSLE = 0.3502` |
| **Track 2A: `Profit` (Pre-Invoice, No `Sales`)** | `ExtraTrees (OOF SKU, No Sales)` | `0.8358` | `$98.01` | `$18.98` | `$3.67` | `Sign_Acc = 98.16%`, `Loss_F1 = 0.9509`, `Loss_ROC_AUC = 0.9859` |
| **Track 2B: `Profit` (Post-Invoice, `Sales` Known)** | `HuberRegressor (Sales + OOF SKU Margin)` | `0.9399` | `$59.28` | `$7.93` | `$1.16` | `R² = 0.9791` on seen 2017 SKUs; `Stacking` `Loss_AUC = 0.9871` |

- **Conformalized Quantile Regression (CQR):** Calibrated `80%` prediction intervals achieved **`81.91%`** empirical coverage on `2017` (vs. `69.87%` uncalibrated Quantile GBDT), with a `$6.19` median interval width.
- **2017 Counterfactual Simulator (`$93,439` baseline profit):**
  - **Hard `20%` discount cap:** **`+$71,541`** profit (`+$65,549` even under a `-25%` demand-drop stress test).
  - **Margin-aware dynamic cap:** **`+$97,026`** profit (`22.94%` net margin).
  - **Bleeding-10 state reform:** **`+$102,540`** profit (`23.45%` net margin).
  - **Pre-checkout ML guardrail:** Flags **`95.3%`** of losing quotes before booking at **`94.9%`** precision.

---

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook Superstore_ML_Regression_and_Business_Insights.ipynb
```
