SELECT
    recovery_zone,
    COUNT(*) AS observations,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS observation_pct,
    ROUND(AVG(recovery_score), 2) AS avg_recovery_score,
    ROUND(AVG(sleep_hours), 2) AS avg_sleep_hours,
    ROUND(AVG(sleep_performance), 2) AS avg_sleep_performance,
    ROUND(AVG(strain_score), 2) AS avg_strain_score,
    ROUND(AVG(hrv_rmssd), 2) AS avg_hrv_rmssd,
    ROUND(AVG(resting_hr), 2) AS avg_resting_hr,
    ROUND(100.0 * AVG(workout_flag), 2) AS workout_day_pct
FROM silver_daily_health
GROUP BY recovery_zone
ORDER BY
    CASE recovery_zone WHEN 'green' THEN 1 WHEN 'yellow' THEN 2 ELSE 3 END;
