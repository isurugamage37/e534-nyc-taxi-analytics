
"""
Task 3: Spark SQL Analysis

Dataset:
NYC Yellow Taxi Trip Records, January-December 2024

Objective:
Investigate the relationship between trip distance,
pickup location, time of day, and tipping behavior.
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel


# 1. PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned"
    / "yellow_taxi_2024"
)

ZONE_LOOKUP_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "taxi_zone_lookup.csv"
)

SQL_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sql_results"
)

RESEARCH_QUESTION_PATH = (
    PROJECT_ROOT
    / "references"
    / "research_question.txt"
)

EXPECTED_CLEANED_COUNT = 39647932
EXPECTED_ELIGIBLE_COUNT = 30130709

SQL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. CREATE SPARK SESSION

spark = (
    SparkSession.builder
    .appName("E534_NYC_Taxi_SQL_Analysis")
    .master("local[8]")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n========== SPARK CONFIGURATION ==========")
print("Spark Version:", spark.version)
print("Execution Mode:", spark.sparkContext.master)


# 3. RESEARCH QUESTION AND ORIGINAL PREDICTION

print("\n========== RESEARCH QUESTION AND PREDICTION ==========")

print(RESEARCH_QUESTION_PATH.read_text())


# 4. LOAD CLEANED DATASET

taxi_df = spark.read.parquet(
    CLEANED_DATA_PATH.as_uri()
)

# Cache only the columns required for SQL analysis.
# This reduces unnecessary memory consumption.

taxi_df = taxi_df.select(
    "PULocationID",
    "trip_distance",
    "trip_duration_minutes",
    "distance_category",
    "time_of_day",
    "pickup_month",
    "pickup_hour",
    "fare_amount",
    "tip_amount",
    "tip_percentage",
    "is_tip_eligible"
).persist(StorageLevel.MEMORY_AND_DISK)

cleaned_count = taxi_df.count()

eligible_count = taxi_df.filter(
    F.col("is_tip_eligible")
).count()

assert cleaned_count == EXPECTED_CLEANED_COUNT
assert eligible_count == EXPECTED_ELIGIBLE_COUNT

print("\n========== INPUT DATASET VERIFICATION ==========")

print("Cleaned Records:", f"{cleaned_count:,}")
print("Eligible Tipping Records:", f"{eligible_count:,}")
print("Input Dataset Verification: PASSED")


# 5. LOAD TAXI ZONE LOOKUP TABLE

zone_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(ZONE_LOOKUP_PATH.as_uri())
)

zone_count = zone_df.count()

distinct_zone_count = (
    zone_df.select("LocationID").distinct().count()
)

null_zone_count = zone_df.filter(
    F.col("LocationID").isNull()
).count()

assert zone_count == 265
assert zone_count == distinct_zone_count
assert null_zone_count == 0

print("\n========== TAXI ZONE LOOKUP VERIFICATION ==========")

print("Lookup Records:", zone_count)
print("Distinct Location IDs:", distinct_zone_count)
print("Null Location IDs:", null_zone_count)
print("Lookup Key Uniqueness: PASSED")

zone_df.show(10, truncate=False)


# 6. REGISTER TEMPORARY SQL VIEWS

taxi_df.createOrReplaceTempView("taxi_trips")

zone_df.createOrReplaceTempView("taxi_zones")

print("\n========== TEMPORARY SQL VIEWS ==========")

spark.sql("SHOW TABLES").show(truncate=False)


# 7. HELPER FUNCTION TO EXECUTE AND SAVE SQL QUERIES

verification_rows = []


def execute_query(
    query_name,
    purpose,
    sql_query,
    display_rows=30
):
    """
    Execute a Spark SQL query, display the results,
    save the output as CSV, and verify saved row counts.
    """

    print("\n" + "=" * 80)
    print(query_name)
    print("=" * 80)

    print("\nPurpose:")
    print(purpose)

    print("\nSQL Query:")
    print(sql_query)

    result_df = spark.sql(sql_query).persist(
        StorageLevel.MEMORY_AND_DISK
    )

    result_count = result_df.count()

    print("\nQuery Results:")

    result_df.show(
        display_rows,
        truncate=False
    )

    output_path = SQL_OUTPUT_DIR / query_name

    (
        result_df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .csv(output_path.as_uri())
    )

    saved_df = (
        spark.read
        .option("header", "true")
        .csv(output_path.as_uri())
    )

    saved_count = saved_df.count()

    assert result_count == saved_count

    verification_rows.append(
        (
            query_name,
            result_count,
            saved_count,
            "PASSED"
        )
    )

    print("Result Rows:", result_count)
    print("Saved Rows:", saved_count)
    print("Output Path:", output_path)
    print("Saved Result Verification: PASSED")

    result_df.unpersist()


# QUERY 1: WHERE WITH MULTIPLE CONDITIONS AND ORDER BY

query1 = """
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
ORDER BY avg_tip_percentage DESC, time_of_day ASC
"""

execute_query(
    "query1_where_orderby",
    (
        "Compare average tipping behavior across time "
        "periods for eligible trips of at least five miles."
    ),
    query1
)


# QUERY 2: GROUP BY, AGGREGATION AND HAVING

query2 = """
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
ORDER BY avg_distance_miles ASC
"""

execute_query(
    "query2_groupby_having",
    (
        "Compare tipping behavior across distance "
        "categories containing at least 100,000 "
        "eligible observations."
    ),
    query2
)


# QUERY 3: CASE WHEN INSIDE AGGREGATE FUNCTIONS

query3 = """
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
ORDER BY distance_category, avg_tip_percentage DESC
"""

execute_query(
    "query3_case_when",
    (
        "Measure how frequently passengers leave tips "
        "of at least 20 percent or zero tips across "
        "distance categories and time periods."
    ),
    query3
)


# QUERY 4: JOIN AND JOIN INTEGRITY VERIFICATION

print("\n========== JOIN INTEGRITY VERIFICATION ==========")

join_verification_query = """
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
    ON t.PULocationID = z.LocationID
"""

join_result = spark.sql(
    join_verification_query
).first()

joined_count = join_result["joined_records"]
matched_count = join_result["matched_records"]
unmatched_count = join_result["unmatched_records"]
joined_eligible_count = join_result["eligible_records"]

print("Records Before Join:", f"{cleaned_count:,}")
print("Records After Join:", f"{joined_count:,}")
print("Matched Records:", f"{matched_count:,}")
print("Unmatched Records:", f"{unmatched_count:,}")

print(
    "Eligible Records After Join:",
    f"{joined_eligible_count:,}"
)

assert joined_count == cleaned_count
assert matched_count == cleaned_count
assert unmatched_count == 0
assert joined_eligible_count == eligible_count

print("Unintended Row Duplication: NONE")
print("Join Integrity Verification: PASSED")


# Save join integrity evidence separately.

join_verification_df = spark.createDataFrame(
    [
        ("records_before_join", cleaned_count),
        ("records_after_join", joined_count),
        ("matched_records", matched_count),
        ("unmatched_records", unmatched_count),
        ("eligible_records_before_join", eligible_count),
        ("eligible_records_after_join", joined_eligible_count),
        ("additional_rows_after_join", joined_count - cleaned_count)
    ],
    ["metric", "record_count"]
)

(
    join_verification_df.coalesce(1)
    .write
    .mode("overwrite")
    .option("header", "true")
    .csv(
        (SQL_OUTPUT_DIR / "join_verification").as_uri()
    )
)


# Geographic analysis using the taxi zone lookup table.
# Only the five NYC boroughs are included in this comparison.

query4 = """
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

ORDER BY borough ASC, avg_distance_miles ASC
"""

execute_query(
    "query4_geographic_join",
    (
        "Join taxi trip records with geographical "
        "information and compare the relationship "
        "between trip distance and tipping behavior "
        "across NYC boroughs."
    ),
    query4
)


# QUERY 5: WINDOW FUNCTION
# PARTITION BY AND ORDER BY

query5 = """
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

ORDER BY borough ASC, zone_rank ASC
"""

execute_query(
    "query5_window_ranking",
    (
        "Identify the five highest-ranked pickup zones "
        "within each NYC borough based on average "
        "tip percentage, considering only zones with "
        "at least 1,000 eligible trips."
    ),
    query5
)


# 8. SAVE SQL QUERIES FOR REPRODUCIBILITY

queries_path = PROJECT_ROOT / "scripts" / "queries.sql"

all_queries = [
    ("Query 1 - WHERE and ORDER BY", query1),
    ("Query 2 - GROUP BY and HAVING", query2),
    ("Query 3 - CASE WHEN", query3),
    ("Join integrity verification", join_verification_query),
    ("Query 4 - Geographic JOIN", query4),
    ("Query 5 - Window Function", query5)
]

with queries_path.open("w") as sql_file:

    sql_file.write(
        "-- E534 NYC Yellow Taxi SQL Analysis\n"
        "-- Requires taxi_trips and taxi_zones temporary views.\n\n"
    )

    for title, query in all_queries:

        sql_file.write(f"-- {title}\n")
        sql_file.write(query.strip() + ";\n\n")

print("\nSQL Queries Saved:", queries_path)


# 9. VERIFY ALL FIVE SQL OUTPUT DATASETS

verification_df = spark.createDataFrame(
    verification_rows,
    [
        "query_name",
        "expected_rows",
        "saved_rows",
        "verification_status"
    ]
)

print("\n========== SQL RESULT VERIFICATION ==========")

verification_df.show(truncate=False)

assert len(verification_rows) == 5

assert all(
    row[3] == "PASSED"
    for row in verification_rows
)

(
    verification_df.coalesce(1)
    .write
    .mode("overwrite")
    .option("header", "true")
    .csv(
        (SQL_OUTPUT_DIR / "sql_verification").as_uri()
    )
)


# 10. FINAL SUMMARY

print("\n========== FINAL SQL ANALYSIS SUMMARY ==========")

print("Input Cleaned Records:", f"{cleaned_count:,}")
print("Eligible Tipping Records:", f"{eligible_count:,}")
print("SQL Queries Executed:", len(verification_rows))
print("Join Integrity Verification: PASSED")
print("SQL Output Verification: PASSED")
print("SQL Output Directory:", SQL_OUTPUT_DIR)
print("Raw Dataset Modified: No")
print("Cleaned Dataset Modified: No")
print("Spark SQL Analysis: SUCCESS")

taxi_df.unpersist()

spark.stop()

print("Spark session stopped successfully.")
