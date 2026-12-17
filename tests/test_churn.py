import os

from churn import load_queries, retention_targets, run_kpis, simulate, to_sqlite, train_models

SQL = os.path.join(os.path.dirname(__file__), "..", "sql", "kpis.sql")


def test_simulation_shapes():
    cust, monthly = simulate(2000, months=6)
    assert len(cust) == 2000 and len(monthly) == 12000
    assert 0.05 < cust.churned.mean() < 0.6


def test_sql_kpis_run(tmp_path):
    cust, monthly = simulate(1500)
    db = to_sqlite(cust, monthly, str(tmp_path / "t.db"))
    k = run_kpis(db, SQL)
    assert set(load_queries(SQL)) == set(k)
    assert (k["revenue_by_month"].collection_rate_pct < 100).all()
    assert k["churn_by_district"].customers.sum() == 1500


def test_model_learns_planted_drivers():
    cust, _ = simulate(6000)
    models, results, best, importance, _ = train_models(cust)
    assert results[best]["roc_auc"] > 0.75
    assert results[best]["top_decile_lift"] > 2
    assert set(importance.head(5).index) & {"contract", "complaints_90d", "tenure_months"}


def test_retention_targets_ranked():
    cust, _ = simulate(3000)
    models, _, best, _, _ = train_models(cust)
    t = retention_targets(cust[cust.churned == 0], models[best], top_n=50)
    assert len(t) == 50 and t.annual_revenue_at_risk.is_monotonic_decreasing
