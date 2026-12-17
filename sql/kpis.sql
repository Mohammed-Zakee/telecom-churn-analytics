-- KPI queries used by the report. Written for SQLite; they run on Snowflake or
-- PostgreSQL with minor changes (e.g. date functions).

-- name: revenue_by_month
SELECT month,
       ROUND(SUM(revenue), 0)                          AS revenue,
       ROUND(SUM(collected), 0)                        AS collected,
       ROUND(100.0 * SUM(collected) / SUM(revenue), 1) AS collection_rate_pct,
       SUM(active)                                     AS active_customers
FROM monthly_revenue
GROUP BY month
ORDER BY month;

-- name: churn_by_district
SELECT district,
       COUNT(*)                                  AS customers,
       SUM(churned)                              AS churned,
       ROUND(100.0 * SUM(churned) / COUNT(*), 1) AS churn_rate_pct,
       ROUND(AVG(monthly_charge), 0)             AS avg_monthly_charge
FROM customers
GROUP BY district
ORDER BY churn_rate_pct DESC;

-- name: channel_performance
SELECT c.channel,
       COUNT(DISTINCT c.customer_id)                     AS customers,
       ROUND(SUM(m.revenue) / 1e6, 2)                    AS revenue_mn,
       ROUND(100.0 * SUM(c.churned) / COUNT(*) * 1.0, 1) AS churn_rate_pct
FROM customers c
JOIN monthly_revenue m ON m.customer_id = c.customer_id AND m.month = '2026-12'
GROUP BY c.channel
ORDER BY revenue_mn DESC;

-- name: churn_by_contract_and_complaints
SELECT contract,
       CASE WHEN complaints_90d = 0 THEN '0'
            WHEN complaints_90d = 1 THEN '1'
            ELSE '2+' END                        AS complaints,
       COUNT(*)                                  AS customers,
       ROUND(100.0 * SUM(churned) / COUNT(*), 1) AS churn_rate_pct
FROM customers
GROUP BY contract, complaints
ORDER BY contract, complaints;

-- name: revenue_at_risk_by_product
SELECT product,
       COUNT(*)                                  AS customers,
       ROUND(100.0 * SUM(churned) / COUNT(*), 1) AS churn_rate_pct,
       ROUND(SUM(churned * monthly_charge) * 12 / 1e6, 1) AS annual_revenue_lost_mn
FROM customers
GROUP BY product
ORDER BY annual_revenue_lost_mn DESC;
