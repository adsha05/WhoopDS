SELECT
    CASE
        WHEN sleep_hours < 6 THEN '<6 hours'
        WHEN sleep_hours < 7 THEN '6–7 hours'
        WHEN sleep_hours < 8 THEN '7–8 hours'
        WHEN sleep_hours < 9 THEN '8–9 hours'
        ELSE '9+ hours'
    END AS sleep_bucket,
    COUNT(*) AS observations,
    ROUND(AVG(sleep_hours), 2) AS avg_sleep_hours,
    ROUND(AVG(recovery_score), 2) AS same_day_recovery,
    ROUND(AVG(next_day_recovery_score), 2) AS avg_next_day_recovery,
    ROUND(AVG(hrv_rmssd), 2) AS avg_hrv_rmssd,
    ROUND(AVG(resting_hr), 2) AS avg_resting_hr,
    ROUND(100.0 * AVG(CASE WHEN recovery_zone = 'green' THEN 1 ELSE 0 END), 2)
        AS green_recovery_pct
FROM gold_daily_recovery_features
WHERE data_completeness >= 0.80
GROUP BY 1
ORDER BY MIN(sleep_hours);
