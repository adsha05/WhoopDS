WITH date_boundary AS (
    SELECT MAX(CAST(date AS DATE)) AS max_date
    FROM silver_daily_health
),
recent_metrics AS (
    SELECT
        d.user_id,
        ANY_VALUE(u.age) AS age,
        ANY_VALUE(u.fitness_level) AS fitness_level,
        COUNT(*) AS observed_days,
        AVG(d.recovery_score) AS avg_recovery_14d,
        AVG(d.sleep_hours) AS avg_sleep_14d,
        AVG(d.strain_score) AS avg_strain_14d,
        AVG(d.hrv_rmssd) AS avg_hrv_14d,
        AVG(d.resting_hr) AS avg_resting_hr_14d,
        SUM(CASE WHEN d.recovery_zone = 'red' THEN 1 ELSE 0 END) AS red_days_14d,
        SUM(CASE WHEN d.illness_flag = 1 THEN 1 ELSE 0 END) AS illness_days_14d,
        AVG(d.data_completeness) AS avg_data_completeness_14d
    FROM silver_daily_health d
    INNER JOIN silver_users u USING (user_id)
    CROSS JOIN date_boundary b
    WHERE CAST(d.date AS DATE) > b.max_date - INTERVAL 14 DAY
    GROUP BY d.user_id
)
SELECT
    *,
    (
        CASE WHEN avg_recovery_14d < 55 THEN 2 ELSE 0 END
        + CASE WHEN avg_sleep_14d < 6.5 THEN 2 ELSE 0 END
        + CASE WHEN red_days_14d >= 3 THEN 2 ELSE 0 END
        + CASE WHEN illness_days_14d >= 1 THEN 1 ELSE 0 END
        + CASE WHEN avg_data_completeness_14d < 0.80 THEN 1 ELSE 0 END
    ) AS risk_score,
    CASE
        WHEN avg_data_completeness_14d < 0.80 THEN 'Improve device data capture'
        WHEN illness_days_14d >= 1 THEN 'Review illness or stress signals'
        WHEN avg_sleep_14d < 6.5 THEN 'Prioritize sleep duration'
        WHEN avg_recovery_14d < 55 THEN 'Reduce load and monitor recovery'
        ELSE 'Monitor'
    END AS recommended_action
FROM recent_metrics
WHERE avg_recovery_14d < 60
   OR avg_sleep_14d < 6.5
   OR red_days_14d >= 3
   OR illness_days_14d >= 1
   OR avg_data_completeness_14d < 0.80
ORDER BY risk_score DESC, avg_recovery_14d ASC;
