-- Credit card monthly snapshots. Grain: SK_ID_CURR.
-- Utilisation = balance / limit; ROW_NUMBER gives each card's latest month before application.
WITH c AS (
    SELECT *, AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0) AS util
    FROM $credit_card_balance
    WHERE MONTHS_BALANCE < $as_of_month
),
latest AS (
    SELECT SK_ID_CURR, util,
           ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR, SK_ID_PREV ORDER BY MONTHS_BALANCE DESC) AS rn
    FROM c
),
last_util AS (
    SELECT SK_ID_CURR, avg(util) AS cc_utilisation_last FROM latest WHERE rn = 1 GROUP BY SK_ID_CURR
)
SELECT
    c.SK_ID_CURR,
    avg(util)                                                        AS cc_utilisation_mean,
    max(util)                                                        AS cc_utilisation_max,
    any_value(l.cc_utilisation_last)                                 AS cc_utilisation_last,
    avg((SK_DPD > 0)::INTEGER)                                       AS cc_dpd_rate,
    avg((SK_DPD > 0)::INTEGER) FILTER (WHERE MONTHS_BALANCE >= -6)   AS cc_dpd_rate_6m,
    avg((coalesce(AMT_PAYMENT_CURRENT, 0) < AMT_INST_MIN_REGULARITY)::INTEGER)
        FILTER (WHERE AMT_INST_MIN_REGULARITY > 0)                   AS cc_min_payment_miss_rate,
    avg(AMT_DRAWINGS_ATM_CURRENT)                                    AS cc_atm_drawings_mean
FROM c
LEFT JOIN last_util l USING (SK_ID_CURR)
GROUP BY c.SK_ID_CURR
