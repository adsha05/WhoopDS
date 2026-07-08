WITH user_metrics AS (
    SELECT
        d.user_id,
        ANY_VALUE(u.age) AS age,
        ANY_VALUE(u.sex) AS sex,
        ANY_VALUE(u.fitness_level) AS fitness_level,
        COUNT(*) AS observed_days,
        AVG(d.recovery_score) AS avg_recovery,
        AVG(d.sleep_hours) AS avg_sleep,
        AVG(d.strain_score) AS avg_strain,
        AVG(d.workout_flag) AS workout_rate,
        AVG(d.data_completeness) AS avg_data_completeness
    FROM silver_daily_health d
    INNER JOIN silver_users u USING (user_id)
    GROUP BY d.user_id
)
SELECT
    *,
    CASE
        WHEN avg_recovery >= 70 AND avg_sleep >= 7.0 THEN 'High recovery'
        WHEN workout_rate >= 0.50 AND avg_strain >= 3.5 THEN 'Highly active'
        WHEN avg_sleep < 6.5 THEN 'Sleep constrained'
        WHEN avg_recovery < 60 THEN 'Recovery constrained'
        ELSE 'Balanced'
    END AS user_segment
FROM user_metrics
ORDER BY avg_recovery DESC;
