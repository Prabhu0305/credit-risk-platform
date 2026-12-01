-- Previous Home Credit applications. Grain: SK_ID_CURR. Only decisions before the application.
SELECT
    SK_ID_CURR,
    count(*)                                                            AS prev_app_count,
    avg((NAME_CONTRACT_STATUS = 'Approved')::INTEGER)                   AS prev_approved_rate,
    avg((NAME_CONTRACT_STATUS = 'Refused')::INTEGER)                    AS prev_refused_rate,
    count_if(NAME_CONTRACT_STATUS = 'Refused' AND DAYS_DECISION >= -365) AS prev_refused_count_12m,
    avg(AMT_CREDIT) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')    AS prev_approved_credit_mean,
    avg(AMT_APPLICATION / NULLIF(AMT_CREDIT, 0))                        AS prev_app_credit_ratio_mean,
    -max(DAYS_DECISION)                                                 AS prev_days_since_last_decision,
    avg(CNT_PAYMENT)                                                    AS prev_term_mean
FROM $previous_application
WHERE DAYS_DECISION < $as_of_day
GROUP BY SK_ID_CURR
