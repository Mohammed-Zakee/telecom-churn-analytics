"""Synthetic telecom data: customers, monthly usage and sales by region and channel.

Real subscriber data is private, so we simulate a Sri Lankan-style operator
with enterprise and consumer customers across districts and sales channels.
Churn is generated from realistic drivers (contract type, tenure, complaints,
price changes, network quality, falling usage), so a model has a real signal
to learn and the drivers can be checked against what was planted.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

DISTRICTS = {"Colombo": 0.30, "Gampaha": 0.18, "Kandy": 0.12, "Galle": 0.09, "Kurunegala": 0.09,
             "Jaffna": 0.07, "Matara": 0.06, "Batticaloa": 0.05, "Anuradhapura": 0.04}
CHANNELS = ["Direct sales", "Channel partner", "Online", "Retail outlet"]
PRODUCTS = {"Mobile postpaid": 3200, "Home broadband": 4500, "TV": 2100, "Enterprise fibre": 38000}


def simulate(n_customers: int = 12000, months: int = 12, seed: int = 11):
    rng = np.random.default_rng(seed)
    cust = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(n_customers)],
        "district": rng.choice(list(DISTRICTS), n_customers, p=list(DISTRICTS.values())),
        "channel": rng.choice(CHANNELS, n_customers, p=[0.25, 0.35, 0.2, 0.2]),
        "segment": rng.choice(["Consumer", "SME", "Enterprise"], n_customers, p=[0.75, 0.18, 0.07]),
        "contract": rng.choice(["Monthly", "12-month", "24-month"], n_customers, p=[0.5, 0.3, 0.2]),
        "tenure_months": rng.integers(1, 96, n_customers),
        "complaints_90d": rng.poisson(0.6, n_customers),
        "network_quality": np.clip(rng.normal(0.8, 0.12, n_customers), 0.2, 1.0).round(3),
        "price_increase": rng.random(n_customers) < 0.22,
    })
    prod = np.where(cust.segment == "Enterprise", "Enterprise fibre",
                    rng.choice(["Mobile postpaid", "Home broadband", "TV"], n_customers, p=[0.55, 0.3, 0.15]))
    cust["product"] = prod
    base = cust["product"].map(PRODUCTS) * rng.lognormal(0, 0.25, n_customers)
    cust["monthly_charge"] = base.round(0)
    cust["usage_trend"] = rng.normal(0, 0.15, n_customers).round(3)  # % change in usage, last 3 months

    # Churn probability from planted drivers (logit scale)
    z = (-2.6
         + 1.3 * (cust.contract == "Monthly") - 0.7 * (cust.contract == "24-month")
         - 0.025 * cust.tenure_months
         + 0.55 * cust.complaints_90d
         + 0.9 * cust.price_increase
         - 2.5 * (cust.network_quality - 0.8)
         - 3.0 * cust.usage_trend
         + 0.4 * (cust.channel == "Online") - 0.3 * (cust.segment == "Enterprise"))
    p = 1 / (1 + np.exp(-z))
    cust["churned"] = (rng.random(n_customers) < p).astype(int)

    # Monthly sales/revenue by customer (for BI reporting)
    month_idx = pd.period_range("2026-01", periods=months, freq="M")
    rows = []
    churn_month = np.where(cust.churned == 1, rng.integers(3, months, n_customers), months)
    for m, period in enumerate(month_idx):
        active = churn_month > m
        seasonal = 1 + 0.06 * np.sin(2 * np.pi * (m + 2) / 12)
        rev = cust.monthly_charge.values * seasonal * rng.normal(1, 0.04, n_customers)
        collected = rev * np.clip(rng.normal(0.93, 0.05, n_customers), 0.6, 1.0)
        rows.append(pd.DataFrame({"month": str(period), "customer_id": cust.customer_id, "active": active.astype(int),
                                  "revenue": np.where(active, rev, 0).round(2),
                                  "collected": np.where(active, collected, 0).round(2)}))
    monthly = pd.concat(rows, ignore_index=True)
    return cust, monthly


def to_sqlite(cust: pd.DataFrame, monthly: pd.DataFrame, path: str = "telecom.db") -> str:
    with sqlite3.connect(path) as con:
        cust.to_sql("customers", con, if_exists="replace", index=False)
        monthly.to_sql("monthly_revenue", con, if_exists="replace", index=False)
    return path
