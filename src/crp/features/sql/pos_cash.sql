-- POS / cash loan monthly snapshots. Grain: SK_ID_CURR.
-- ROW_NUMBER picks each loan's most recent snapshot before the application month.
WITH p AS (
    SELECT * FROM $pos_cash_balance WHERE MONTHS_BALANCE < $as_of_month
),
latest AS (
    SELECT SK_ID_CURR, SK_ID_PREV, CNT_INSTALMENT_FUTURE, NAME_CONTRACT_STATUS,
           ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR, SK_ID_PREV ORDER BY MONTHS_BALANCE DESC) AS rn
    FROM p
),
last_state AS (
    SELECT SK_ID_CURR,
           sum(CNT_INSTALMENT_FUTURE)                              AS pos_remaining_instalments,
           avg((NAME_CONTRACT_STATUS = 'Completed')::INTEGER)      AS pos_completed_ratio
    FROM latest WHERE rn = 1 GROUP BY SK_ID_CURR
)
SELECT
    p.SK_ID_CURR,
    count(DISTINCT SK_ID_PREV)                                     AS pos_loan_count,
    avg((SK_DPD > 0)::INTEGER)                                     AS pos_dpd_rate,
    avg((SK_DPD > 0)::INTEGER) FILTER (WHERE MONTHS_BALANCE >= -12) AS pos_dpd_rate_12m,
    max(SK_DPD)                                                    AS pos_dpd_max,
    any_value(l.pos_remaining_instalments)                         AS pos_remaining_instalments,
    any_value(l.pos_completed_ratio)                               AS pos_completed_ratio
FROM p
LEFT JOIN last_state l USING (SK_ID_CURR)
GROUP BY p.SK_ID_CURR
