-- E534 NYC Yellow Taxi SQL Analysis
-- Requires taxi_trips and taxi_zones temporary views.

-- Query 1 - WHERE and ORDER BY
SELECT
    time_of_day,
    COUNT(*) AS eligible_trips,
    ROUND(AVG(trip_distance), 4) AS avg_distance_miles,
    ROUND(AVG(tip_amount), 4) AS avg_tip_amount,
    ROUND(AVG(tip_percentage), 4) AS avg_tip_percentage
FROM taxi_trips
WHERE is_tip_eligible = TRUE
    AND trip_distance >= 5
GROUP BY time_of_day
ORDER BY avg_tip_percentage DESC, time_of_day ASC;

-- Query 2 - GROUP BY and HAVING
SELECT
    distance_category,
    COUNT(*) AS eligible_trips,
    ROUND(AVG(trip_distance), 4) AS avg_distance_miles,
    ROUND(AVG(trip_duration_minutes), 4) AS avg_duration,
    ROUND(AVG(tip_amount), 4) AS avg_tip_amount,
    ROUND(AVG(tip_percentage), 4) AS avg_tip_percentage
FROM taxi_trips
WHERE is_tip_eligible = TRUE
GROUP BY distance_category
HAVING COUNT(*) >= 100000
ORDER BY avg_distance_miles ASC;

-- Query 3 - CASE WHEN
SELECT
    distance_category,
    time_of_day,
    COUNT(*) AS eligible_trips,

    SUM(
        CASE
            WHEN tip_percentage >= 20 THEN 1
            ELSE 0
        END
    ) AS high_tip_trips,

    SUM(
        CASE
            WHEN tip_percentage = 0 THEN 1
            ELSE 0
        END
    ) AS zero_tip_trips,

    ROUND(
        100.0 * SUM(
            CASE
                WHEN tip_percentage >= 20 THEN 1
                ELSE 0
            END
        ) / COUNT(*),
        4
    ) AS high_tip_rate,

    ROUND(
        100.0 * SUM(
            CASE
                WHEN tip_percentage = 0 THEN 1
                ELSE 0
            END
        ) / COUNT(*),
        4
    ) AS zero_tip_rate,

    ROUND(
        AVG(tip_percentage),
        4
    ) AS avg_tip_percentage

FROM taxi_trips
WHERE is_tip_eligible = TRUE
GROUP BY distance_category, time_of_day
ORDER BY distance_category, avg_tip_percentage DESC;

-- Join integrity verification
SELECT
    COUNT(*) AS joined_records,

    COUNT(z.LocationID) AS matched_records,

    COUNT(*) - COUNT(z.LocationID)
        AS unmatched_records,

    SUM(
        CASE
            WHEN t.is_tip_eligible = TRUE THEN 1
            ELSE 0
        END
    ) AS eligible_records

FROM taxi_trips t
LEFT JOIN taxi_zones z
    ON t.PULocationID = z.LocationID;

-- Query 4 - Geographic JOIN
SELECT
    z.Borough AS borough,
    t.distance_category,

    COUNT(*) AS eligible_trips,

    ROUND(
        AVG(t.trip_distance),
        4
    ) AS avg_distance_miles,

    ROUND(
        AVG(t.tip_amount),
        4
    ) AS avg_tip_amount,

    ROUND(
        AVG(t.tip_percentage),
        4
    ) AS avg_tip_percentage

FROM taxi_trips t
INNER JOIN taxi_zones z
    ON t.PULocationID = z.LocationID

WHERE t.is_tip_eligible = TRUE
    AND z.Borough IN (
        'Manhattan',
        'Queens',
        'Brooklyn',
        'Bronx',
        'Staten Island'
    )

GROUP BY z.Borough, t.distance_category

HAVING COUNT(*) >= 1000

ORDER BY borough ASC, avg_distance_miles ASC;

-- Query 5 - Window Function
WITH zone_statistics AS (

    SELECT
        z.Borough AS borough,
        z.LocationID AS location_id,
        z.Zone AS pickup_zone,

        COUNT(*) AS eligible_trips,

        AVG(t.trip_distance) AS avg_distance_miles,

        AVG(t.tip_amount) AS avg_tip_amount,

        AVG(t.tip_percentage) AS avg_tip_percentage

    FROM taxi_trips t

    INNER JOIN taxi_zones z
        ON t.PULocationID = z.LocationID

    WHERE t.is_tip_eligible = TRUE
        AND z.Borough IN (
            'Manhattan',
            'Queens',
            'Brooklyn',
            'Bronx',
            'Staten Island'
        )

    GROUP BY
        z.Borough,
        z.LocationID,
        z.Zone

    HAVING COUNT(*) >= 1000
),

ranked_zones AS (

    SELECT
        borough,
        location_id,
        pickup_zone,
        eligible_trips,
        avg_distance_miles,
        avg_tip_amount,
        avg_tip_percentage,

        ROW_NUMBER() OVER (
            PARTITION BY borough
            ORDER BY
                avg_tip_percentage DESC,
                eligible_trips DESC,
                location_id ASC
        ) AS zone_rank

    FROM zone_statistics
)

SELECT
    borough,
    location_id,
    pickup_zone,
    eligible_trips,

    ROUND(
        avg_distance_miles,
        4
    ) AS avg_distance_miles,

    ROUND(
        avg_tip_amount,
        4
    ) AS avg_tip_amount,

    ROUND(
        avg_tip_percentage,
        4
    ) AS avg_tip_percentage,

    zone_rank

FROM ranked_zones

WHERE zone_rank <= 5

ORDER BY borough ASC, zone_rank ASC;

