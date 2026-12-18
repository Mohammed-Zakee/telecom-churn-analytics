"""Build the database, run the SQL KPIs, train churn models and write the dashboard.

    python report.py              # everything, outputs in assets/
    python report.py --customers 50000
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from churn import retention_targets, run_kpis, simulate, to_sqlite, train_models


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--customers", type=int, default=12000)
    p.add_argument("--out", default="assets")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)

    cust, monthly = simulate(args.customers)
    db = to_sqlite(cust, monthly, "telecom.db")
    k = run_kpis(db, "sql/kpis.sql")
    for name, df in k.items():
        df.to_csv(out / f"{name}.csv", index=False)
    print(f"{len(cust):,} customers · churn rate {cust.churned.mean():.1%}")
    print(k["churn_by_district"].to_string(index=False))

    models, results, best, importance, _ = train_models(cust)
    print("\nModel comparison (held-out 25%):")
    for n, r in results.items():
        print(f"  {n:20s} ROC-AUC {r['roc_auc']:.3f}  PR-AUC {r['pr_auc']:.3f}  top-decile lift {r['top_decile_lift']:.1f}x")
    print(f"\nTop churn drivers ({best}, permutation importance):\n{importance.head(6).round(4).to_string()}")
    (out / "model_results.json").write_text(json.dumps({"best": best, "results": results,
                                                        "importance": importance.round(4).to_dict()}, indent=2))
    targets = retention_targets(cust[cust.churned == 0], models[best])
    targets.to_csv(out / "retention_targets.csv", index=False)
    print(f"\nTop 500 retention targets: LKR {targets.annual_revenue_at_risk.sum()/1e6:.1f}M annual revenue at risk")

    # Static charts for the README
    rbm = k["revenue_by_month"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(rbm.month, rbm.revenue / 1e6, marker="o", label="billed")
    ax[0].plot(rbm.month, rbm.collected / 1e6, marker="s", label="collected")
    ax[0].set_title("Monthly revenue (LKR million)"); ax[0].tick_params(axis="x", rotation=60); ax[0].legend()
    importance.head(8)[::-1].plot.barh(ax=ax[1], color="#1f77b4")
    ax[1].set_title(f"Churn drivers ({best})"); ax[1].set_xlabel("drop in ROC-AUC when shuffled")
    fig.tight_layout(); fig.savefig(out / "overview.png", dpi=130)

    # Interactive dashboard
    cd = k["churn_by_district"]; ch = k["channel_performance"]; cc = k["churn_by_contract_and_complaints"]
    dash = make_subplots(rows=2, cols=2, subplot_titles=("Revenue vs collections", "Churn rate by district",
                                                         "Revenue by channel (Dec, LKR mn)", "Churn by contract & complaints"))
    dash.add_trace(go.Scatter(x=rbm.month, y=rbm.revenue, name="Billed"), 1, 1)
    dash.add_trace(go.Scatter(x=rbm.month, y=rbm.collected, name="Collected"), 1, 1)
    dash.add_trace(go.Bar(x=cd.district, y=cd.churn_rate_pct, name="Churn %"), 1, 2)
    dash.add_trace(go.Bar(x=ch.channel, y=ch.revenue_mn, name="Revenue"), 2, 1)
    for c in cc.contract.unique():
        s = cc[cc.contract == c]
        dash.add_trace(go.Bar(x=s.complaints, y=s.churn_rate_pct, name=c), 2, 2)
    dash.update_layout(height=760, title="Telecom sales & churn dashboard (synthetic data)", barmode="group")
    # A fixed div id keeps the file byte-identical between runs, so re-running causes no git diff.
    dash.write_html(out / "dashboard.html", include_plotlyjs="cdn", div_id="churn-dashboard")
    print(f"\nDashboard: {out/'dashboard.html'}")


if __name__ == "__main__":
    main()
