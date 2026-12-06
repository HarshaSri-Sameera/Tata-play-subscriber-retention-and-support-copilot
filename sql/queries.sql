
-- Q1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;



-- Q3: Rank subscribers by successful recharge amount within each city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total_recharge_inr,

        RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge_inr DESC
        ) AS rank_position,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge_inr DESC
        ) AS dense_rank_position,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_recharge_inr DESC, subscriber_id
        ) AS row_number_position

    FROM subscriber_totals
)
SELECT
    subscriber_id,
    city,
    total_recharge_inr,
    rank_position,
    dense_rank_position,
    row_number_position
FROM ranked_subscribers
WHERE rank_position = 1
   OR (city = 'Kolkata' AND dense_rank_position <= 2)
ORDER BY city, total_recharge_inr DESC, subscriber_id;


-- Q4: Running successful recharge total for TP00010
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
