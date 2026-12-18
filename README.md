# Telecom Sales & Churn Analytics

[![Tests](https://github.com/Mohammed-Zakee/telecom-churn-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/Mohammed-Zakee/telecom-churn-analytics/actions/workflows/tests.yml)

An end-to-end business-intelligence and data-science project for a telecom operator: **SQL KPI reporting**, an **interactive dashboard**, a **churn prediction model** and a **ranked retention list** of the customers most worth saving.

It mirrors the day-to-day work of an enterprise sales analytics team: report revenue, collections and churn by region, channel and product, explain what drives churn, and tell the sales team which customers to call first.

![Overview](assets/overview.png)

## What it does

| Step | File | Output |
| --- | --- | --- |
| 1. Data | `churn/data.py` | 12,000 synthetic customers across 9 Sri Lankan districts, 4 sales channels and 4 products, with 12 months of billed and collected revenue, all loaded into **SQLite** |
| 2. KPIs in SQL | `sql/kpis.sql` | Revenue and collection rate by month, churn by district, channel performance, churn by contract type and complaints, and revenue at risk by product |
| 3. Dashboard | `report.py` | `assets/dashboard.html`: interactive Plotly dashboard with four panels |
| 4. Churn model | `churn/analysis.py` | Logistic regression vs gradient boosting, evaluated on a 25% held-out set (ROC-AUC, PR-AUC, top-decile lift) |
| 5. Drivers | `churn/analysis.py` | Permutation importance: which factors actually move churn |
| 6. Retention list | `retention_targets()` | Active customers ranked by **expected annual revenue at risk** = churn probability × annual charge |

## Results

On the default run:

| Model | ROC-AUC | PR-AUC | Top-decile lift |
| --- | --- | --- | --- |
| **Logistic regression** | **0.801** | **0.378** | **3.8×** |
| Gradient boosting | 0.754 | 0.303 | 3.2× |

- The base churn rate is **10.3%**. Calling the 10% of customers the model ranks riskiest reaches **3.8 times** as many churners as calling at random.
- **The top drivers are contract type and tenure**, then falling usage, price increases and complaints. Month-to-month customers in their first year who complain are the highest-risk group.
- **The top 500 retention targets** represent about **LKR 18.6 million** in annual revenue at risk, which is a concrete list a sales team can act on.

> **Why does the simpler model win?** The synthetic data generates churn from a logistic formula, so a linear model matches it well. On real data, gradient boosting often catches interactions that a linear model misses. Comparing both and reporting honestly is the point.

## SQL KPIs

`sql/kpis.sql` holds named queries (`-- name: ...`) that `run_kpis()` loads and runs:

```sql
-- name: revenue_at_risk_by_product
SELECT product,
       COUNT(*)                                           AS customers,
       ROUND(100.0 * SUM(churned) / COUNT(*), 1)          AS churn_rate_pct,
       ROUND(SUM(churned * monthly_charge) * 12 / 1e6, 1) AS annual_revenue_lost_mn
FROM customers
GROUP BY product
ORDER BY annual_revenue_lost_mn DESC;
```

The queries are written for SQLite and port to **Snowflake** or PostgreSQL with minor changes. Every KPI table is also exported to CSV in `assets/`, so it can be loaded straight into **Power BI** or Tableau.

## Getting started

```bash
git clone https://github.com/Mohammed-Zakee/telecom-churn-analytics.git
cd telecom-churn-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python report.py                    # about 5 seconds; writes assets/
open assets/dashboard.html          # Windows: start assets\dashboard.html
python -m pytest -q
```

### Outputs in `assets/`

| File | Use |
| --- | --- |
| `dashboard.html` | Interactive dashboard (revenue vs collections, churn by district, channel revenue, churn by contract and complaints) |
| `overview.png` | Revenue trend and churn drivers |
| `*.csv` | Every KPI table, ready to load into Power BI or Excel |
| `retention_targets.csv` | The 500 active customers with the most revenue at risk |
| `model_results.json` | Model metrics and feature importance |

## Using it with Power BI

1. Run `python report.py`.
2. In Power BI Desktop, choose **Get Data → Text/CSV** and load the CSVs in `assets/`, or connect to `telecom.db` through an SQLite ODBC driver.
3. Build visuals on `revenue_by_month`, `churn_by_district` and `retention_targets`.

## Limitations and next steps

- The data is synthetic: the churn drivers were planted, so the model's job is to recover them. Real data is noisier.
- Add **time-based validation**: train on earlier months and test on later ones, as you would in production.
- Add **uplift modelling**: predict who a retention offer would actually save, not just who is at risk.

## Tech

Python, SQL (SQLite, portable to Snowflake), pandas, scikit-learn, Plotly, Matplotlib, pytest.

## License

MIT, see [LICENSE](LICENSE).

---

Built by **Mohammed Zakee (Zakee Nowfal)**, AI undergraduate at SLIIT · [Portfolio](https://mohammed-zakee.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/mohammed-zakee/)
