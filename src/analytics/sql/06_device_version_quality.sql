SELECT
    u.device_version,
    COUNT(DISTINCT u.user_id) AS users,
    COUNT(*) AS daily_records,
    ROUND(AVG(d.data_completeness), 4) AS avg_data_completeness,
    ROUND(100.0 * AVG(CASE WHEN d.data_completeness < 0.80 THEN 1 ELSE 0 END), 2)
        AS low_quality_pct,
    ROUND(AVG(d.recovery_score), 2) AS avg_recovery_score,
    ROUND(AVG(d.hrv_rmssd), 2) AS avg_hrv_rmssd,
    ROUND(AVG(d.resting_hr), 2) AS avg_resting_hr
FROM silver_users u
INNER JOIN silver_daily_health d USING (user_id)
GROUP BY u.device_version
ORDER BY u.device_version;
