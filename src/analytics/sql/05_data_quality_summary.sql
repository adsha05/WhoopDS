SELECT
    CAST(date AS DATE) AS date,
    COUNT(*) AS records,
    ROUND(AVG(data_completeness), 4) AS avg_data_completeness,
    ROUND(MIN(data_completeness), 4) AS min_data_completeness,
    SUM(CASE WHEN data_completeness < 0.80 THEN 1 ELSE 0 END) AS low_quality_records,
    ROUND(100.0 * AVG(CASE WHEN data_completeness < 0.80 THEN 1 ELSE 0 END), 2)
        AS low_quality_pct,
    SUM(
        CASE WHEN recovery_score IS NULL
               OR sleep_hours IS NULL
               OR hrv_rmssd IS NULL
               OR resting_hr IS NULL
             THEN 1 ELSE 0 END
    ) AS missing_critical_metric_records
FROM silver_daily_health
GROUP BY CAST(date AS DATE)
ORDER BY date;
