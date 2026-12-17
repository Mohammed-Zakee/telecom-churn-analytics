"""SQL KPIs, churn model and upsell targeting."""
from __future__ import annotations

import re
import sqlite3

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT = ["district", "channel", "segment", "contract", "product"]
NUM = ["tenure_months", "complaints_90d", "network_quality", "monthly_charge", "usage_trend"]
BIN = ["price_increase"]


def load_queries(path: str) -> dict[str, str]:
    """Split a .sql file into named queries using `-- name: x` markers."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run_kpis(db: str, sql_path: str) -> dict[str, pd.DataFrame]:
    with sqlite3.connect(db) as con:
        return {name: pd.read_sql(q, con) for name, q in load_queries(sql_path).items()}


def _prep():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM + BIN),
    ])


def train_models(cust: pd.DataFrame, seed: int = 0):
    x = cust[CAT + NUM + BIN].copy()
    x["price_increase"] = x["price_increase"].astype(int)
    y = cust["churned"]
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
    models = {
        "Logistic regression": Pipeline([("prep", _prep()), ("clf", LogisticRegression(max_iter=2000))]),
        "Gradient boosting": Pipeline([("prep", _prep()),
                                       ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                              random_state=seed))]),
    }
    results = {}
    for name, m in models.items():
        m.fit(xtr, ytr)
        p = m.predict_proba(xte)[:, 1]
        # Lift in the top decile: how much better than random is targeting the 10% riskiest?
        top = np.argsort(-p)[: len(p) // 10]
        lift = yte.values[top].mean() / yte.mean()
        results[name] = {"roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p),
                         "top_decile_lift": lift}
    best = max(results, key=lambda k: results[k]["roc_auc"])
    imp = permutation_importance(models[best], xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = pd.Series(imp.importances_mean, index=xte.columns).sort_values(ascending=False)
    return models, results, best, importance, (xte, yte)


def retention_targets(cust: pd.DataFrame, model, top_n: int = 500) -> pd.DataFrame:
    """Active customers ranked by expected revenue at risk = churn probability x annual charge."""
    x = cust[CAT + NUM + BIN].copy()
    x["price_increase"] = x["price_increase"].astype(int)
    out = cust[["customer_id", "district", "channel", "product", "monthly_charge"]].copy()
    out["churn_prob"] = model.predict_proba(x)[:, 1].round(3)
    out["annual_revenue_at_risk"] = (out.churn_prob * out.monthly_charge * 12).round(0)
    return out.sort_values("annual_revenue_at_risk", ascending=False).head(top_n)
