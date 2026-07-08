SELECT
    CASE
        WHEN strain_score < 4 THEN 'Low (<4)'
        WHEN strain_score < 7 THEN 'Moderate (4–7)'
        WHEN strain_score < 10 THEN 'High (7–10)'
        ELSE 'Very high (10+)'
    END AS strain_bucket,
    COUNT(*) AS observations,
    ROUND(AVG(strain_score), 2) AS avg_strain_score,
    ROUND(AVG(recovery_score), 2) AS same_day_recovery,
    ROUND(AVG(next_day_recovery_score), 2) AS avg_next_day_recovery,
    ROUND(AVG(next_day_recovery_score - recovery_score), 2) AS avg_recovery_change,
    ROUND(AVG(sleep_hours), 2) AS avg_sleep_hours,
    ROUND(100.0 * AVG(workout_flag), 2) AS workout_day_pct
FROM gold_daily_recovery_features
WHERE data_completeness >= 0.80
  AND next_day_recovery_score IS NOT NULL
GROUP BY 1
ORDER BY MIN(strain_score);
