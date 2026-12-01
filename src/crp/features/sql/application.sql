-- Application-level features (static, captured at application time). Grain: SK_ID_CURR.
-- Sentinel 365243 in DAYS_EMPLOYED means "not employed / pensioner": mapped to NULL + flag.
SELECT
    SK_ID_CURR,
    -- categoricals (LightGBM native categorical; one-hot for the logistic baseline)
    NAME_CONTRACT_TYPE                                        AS contract_type,
    NAME_INCOME_TYPE                                          AS income_type,
    NAME_EDUCATION_TYPE                                       AS education_type,
    NAME_HOUSING_TYPE                                         AS housing_type,
    OCCUPATION_TYPE                                           AS occupation_type,
    ORGANIZATION_TYPE                                         AS organization_type,
    -- amounts and affordability ratios
    AMT_INCOME_TOTAL                                          AS amt_income_total,
    AMT_CREDIT                                                AS amt_credit,
    AMT_CREDIT  / NULLIF(AMT_INCOME_TOTAL, 0)                 AS credit_income_ratio,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)                 AS annuity_income_ratio,
    AMT_CREDIT  / NULLIF(AMT_GOODS_PRICE, 0)                  AS credit_goods_ratio,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)                       AS annuity_credit_ratio,
    AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)             AS income_per_family_member,
    -- demographics / stability (tenure-style features, in years)
    -DAYS_BIRTH / 365.25                                      AS age_years,
    CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL ELSE -DAYS_EMPLOYED / 365.25 END AS employed_years,
    CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL
         ELSE DAYS_EMPLOYED::DOUBLE / DAYS_BIRTH END          AS employed_age_ratio,
    (DAYS_EMPLOYED = 365243)::INTEGER                         AS employment_sentinel_flag,
    -DAYS_ID_PUBLISH / 365.25                                 AS id_publish_years,
    -DAYS_LAST_PHONE_CHANGE / 365.25                          AS phone_change_years,
    CNT_CHILDREN                                              AS cnt_children,
    -- external bureau scores
    EXT_SOURCE_1                                              AS ext_source_1,
    EXT_SOURCE_2                                              AS ext_source_2,
    EXT_SOURCE_3                                              AS ext_source_3,
    list_avg([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3])      AS ext_source_mean,
    list_min([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3])      AS ext_source_min,
    -- region & documentation
    REGION_RATING_CLIENT                                      AS region_rating_client,
    list_sum([*COLUMNS('^FLAG_DOCUMENT_')])                   AS document_count,
    AMT_REQ_CREDIT_BUREAU_YEAR                                AS bureau_enquiries_year
FROM $applications
