-- Credit Bureau features. Grain: SK_ID_CURR.
-- Point-in-time: credits opened after the application, or whose record was refreshed after it
-- (DAYS_CREDIT_UPDATE > as_of), are excluded; monthly statuses only from months strictly
-- before the application month (month 0 can contain post-application days).
WITH b AS (
    SELECT *
    FROM $bureau
    WHERE DAYS_CREDIT <= $as_of_day
      AND (DAYS_CREDIT_UPDATE IS NULL OR DAYS_CREDIT_UPDATE <= $as_of_day)
),
bb AS (   -- bureau_balance aggregated to one row per bureau credit first
    SELECT
        SK_ID_BUREAU,
        count(*)                                                         AS months,
        count_if(STATUS IN ('1','2','3','4','5'))                        AS dpd_months,
        count_if(MONTHS_BALANCE >= -12)                                  AS months_12,
        count_if(STATUS IN ('1','2','3','4','5') AND MONTHS_BALANCE >= -12) AS dpd_months_12,
        max(CASE WHEN STATUS IN ('1','2','3','4','5') THEN STATUS::INTEGER ELSE 0 END) AS worst_status
    FROM $bureau_balance
    WHERE MONTHS_BALANCE < $as_of_month
    GROUP BY SK_ID_BUREAU
)
SELECT
    b.SK_ID_CURR,
    count(*)                                                            AS bureau_credit_count,
    count_if(CREDIT_ACTIVE = 'Active')                                  AS bureau_active_count,
    avg(AMT_CREDIT_SUM)                                                 AS bureau_credit_sum_mean,
    max(AMT_CREDIT_SUM)                                                 AS bureau_credit_sum_max,
    coalesce(sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_ACTIVE = 'Active'), 0) AS bureau_active_debt_total,
    sum(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_ACTIVE = 'Active')
        / NULLIF(sum(AMT_CREDIT_SUM) FILTER (WHERE CREDIT_ACTIVE = 'Active'), 0) AS bureau_debt_utilisation,
    max(AMT_CREDIT_MAX_OVERDUE)                                         AS bureau_max_overdue,
    sum(CNT_CREDIT_PROLONG)                                             AS bureau_prolong_total,
    -max(DAYS_CREDIT)                                                   AS bureau_days_since_last_credit,
    -min(DAYS_CREDIT)                                                   AS bureau_history_length_days,
    sum(bb.dpd_months)    / NULLIF(sum(bb.months), 0)                   AS bureau_bb_dpd_rate,
    sum(bb.dpd_months_12) / NULLIF(sum(bb.months_12), 0)                AS bureau_bb_dpd_rate_12m,
    max(bb.worst_status)                                                AS bureau_bb_worst_status
FROM b
LEFT JOIN bb USING (SK_ID_BUREAU)
GROUP BY b.SK_ID_CURR
