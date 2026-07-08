SELECT
    CAST(date AS DATE) AS date,
    COUNT(*) AS active_users,
    ROUND(AVG(recovery_score), 2) AS avg_recovery_score,
    ROUND(AVG(sleep_hours), 2) AS avg_sleep_hours,
    ROUND(AVG(sleep_performance), 2) AS avg_sleep_performance,
    ROUND(AVG(strain_score), 2) AS avg_strain_score,
    ROUND(AVG(hrv_rmssd), 2) AS avg_hrv_rmssd,
    ROUND(AVG(resting_hr), 2) AS avg_resting_hr,
    ROUND(100.0 * AVG(workout_flag), 2) AS workout_day_pct,
    ROUND(100.0 * AVG(CASE WHEN recovery_zone = 'green' THEN 1 ELSE 0 END), 2)
        AS green_recovery_pct,
    ROUND(100.0 * AVG(CASE WHEN illness_flag = 1 THEN 1 ELSE 0 END), 2)
        AS illness_signal_pct,
    ROUND(AVG(data_completeness), 4) AS avg_data_completeness
FROM silver_daily_health
GROUP BY CAST(date AS DATE)
ORDER BY date;
