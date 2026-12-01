-- Repayment behaviour from installments_payments. Grain: SK_ID_CURR.
-- 1) Partial payments are collapsed to one row per instalment (the raw grain is a payment).
-- 2) Window functions: LAG (DPD worsening vs the previous instalment of the same loan) and
--    ROW_NUMBER gaps-and-islands (longest run of consecutive late instalments).
-- 3) 6/12-month windows are anchored at the application date (day 0).
WITH inst AS (
    SELECT
        SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER,
        min(DAYS_INSTALMENT)    AS due_day,
        max(AMT_INSTALMENT)     AS amt_due,
        sum(AMT_PAYMENT)        AS amt_paid,
        max(DAYS_ENTRY_PAYMENT) AS paid_day
    FROM $installments_payments
    WHERE DAYS_INSTALMENT < $as_of_day
      AND (DAYS_ENTRY_PAYMENT IS NULL OR DAYS_ENTRY_PAYMENT < $as_of_day)
    GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
),
flags AS (
    SELECT *,
        CASE WHEN paid_day IS NULL OR paid_day > due_day THEN 1 ELSE 0 END AS is_late,
        greatest(coalesce(paid_day - due_day, 0), 0)                     AS dpd,
        CASE WHEN coalesce(amt_paid, 0) < amt_due - 0.01 THEN 1 ELSE 0 END AS is_underpaid,
        amt_paid / NULLIF(amt_due, 0)                                    AS paid_ratio
    FROM inst
),
win AS (
    SELECT *,
        CASE WHEN dpd > LAG(dpd) OVER loan THEN 1 ELSE 0 END             AS dpd_worsened,
        (LAG(dpd) OVER loan) IS NOT NULL                                 AS has_prev,
        ROW_NUMBER() OVER loan
          - ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR, SK_ID_PREV, is_late
                               ORDER BY due_day, NUM_INSTALMENT_NUMBER, NUM_INSTALMENT_VERSION) AS island
    FROM flags
    WINDOW loan AS (PARTITION BY SK_ID_CURR, SK_ID_PREV
                    ORDER BY due_day, NUM_INSTALMENT_NUMBER, NUM_INSTALMENT_VERSION)
),
streaks AS (
    SELECT SK_ID_CURR, max(run) AS inst_max_late_streak
    FROM (SELECT SK_ID_CURR, SK_ID_PREV, island, count(*) AS run
          FROM win WHERE is_late = 1 GROUP BY SK_ID_CURR, SK_ID_PREV, island)
    GROUP BY SK_ID_CURR
)
SELECT
    w.SK_ID_CURR,
    count(*)                                                    AS inst_count,
    avg(is_late)                                                AS inst_late_rate,
    avg(is_late) FILTER (WHERE due_day >= -182)                 AS inst_late_rate_6m,
    avg(is_late) FILTER (WHERE due_day >= -365)                 AS inst_late_rate_12m,
    max(dpd)                                                    AS inst_dpd_max,
    avg(dpd) FILTER (WHERE due_day >= -365)                     AS inst_dpd_mean_12m,
    avg(is_underpaid)                                           AS inst_underpaid_rate,
    avg(paid_ratio)                                             AS inst_paid_ratio_mean,
    -max(paid_day)                                              AS inst_days_since_last_payment,
    avg(dpd_worsened) FILTER (WHERE has_prev)                   AS inst_dpd_worsening_rate,
    coalesce(any_value(s.inst_max_late_streak), 0)              AS inst_max_late_streak
FROM win w
LEFT JOIN streaks s USING (SK_ID_CURR)
GROUP BY w.SK_ID_CURR
