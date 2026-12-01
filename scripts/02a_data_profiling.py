
"""
Script: 02a_data_profiling.py

Purpose:
    1. Profile the raw dataset before cleaning.
    2. Identify missing and duplicate records.
    3. Identify invalid timestamps and numerical values.
    4. Calculate numerical percentiles.
    5. Examine payment types and tipping behavior.
    6. Establish evidence for data cleaning decisions.
"""

from pathlib import Path
from functools import reduce

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType


# 1. Define project paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_RAW_COUNT = 41169720


# 2. Initialize Spark session

spark = (
    SparkSession.builder
    .appName("E534_NYC_Taxi_Data_Profiling")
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

print(
    "Default Filesystem:",
    spark.sparkContext._jsc.hadoopConfiguration()
    .get("fs.defaultFS")
)


# 3. Load all monthly datasets

parquet_files = [
    RAW_DATA_DIR / f"yellow_tripdata_2024-{month:02d}.parquet"
    for month in range(1, 13)
]

monthly_dataframes = [
    spark.read.parquet(file_path.as_uri())
    for file_path in parquet_files
]

raw_df = reduce(
    lambda left, right: left.unionByName(right),
    monthly_dataframes
)

raw_count = raw_df.count()

print("\n========== RAW DATASET ==========")

print("Total Records:", f"{raw_count:,}")
print("Total Columns:", len(raw_df.columns))

assert raw_count == EXPECTED_RAW_COUNT, (
    "Raw dataset count differs from Task 1"
)

print("Raw Dataset Verification: PASSED")


# 4. Calculate missing values

# Missing values include NULL for all columns
# and NaN for floating-point columns.

missing_expressions = []

for field in raw_df.schema.fields:

    column = F.col(field.name)

    missing_condition = column.isNull()

    if isinstance(
        field.dataType,
        (DoubleType, FloatType)
    ):

        missing_condition = (
            missing_condition | F.isnan(column)
        )

    missing_expressions.append(
        F.count(
            F.when(missing_condition, 1)
        ).alias(field.name)
    )

missing_result = raw_df.agg(
    *missing_expressions
).first().asDict()

missing_statistics = [
    (
        column,
        int(count),
        round(count / raw_count * 100, 4)
    )
    for column, count in missing_result.items()
]

missing_df = spark.createDataFrame(
    missing_statistics,
    [
        "column_name",
        "missing_count",
        "missing_percentage"
    ]
)

print("\n========== MISSING VALUE ANALYSIS ==========")

missing_df.orderBy(
    F.desc("missing_count"),
    F.asc("column_name")
).show(
    30,
    truncate=False
)


# 5. Identify exact duplicate records

# Duplicate count is defined as:
# total rows minus distinct rows across all 19 columns.

print("\n========== DUPLICATE RECORD ANALYSIS ==========")

distinct_count = raw_df.dropDuplicates().count()

duplicate_count = raw_count - distinct_count

duplicate_percentage = (
    duplicate_count / raw_count * 100
)

print("Total Records:", f"{raw_count:,}")
print("Distinct Records:", f"{distinct_count:,}")
print("Duplicate Records:", f"{duplicate_count:,}")

print(
    "Duplicate Percentage:",
    f"{duplicate_percentage:.6f}%"
)


# 6. Analyze pickup years

print("\n========== PICKUP YEAR DISTRIBUTION ==========")

raw_df.groupBy(
    F.year("tpep_pickup_datetime").alias("pickup_year")
).count().orderBy(
    "pickup_year"
).show(
    100,
    truncate=False
)


# 7. Calculate trip duration

# The source timestamps use timestamp_ntz.
# timestampdiff calculates the difference using
# the recorded local wall-clock timestamps.

profile_df = raw_df.withColumn(
    "trip_duration_minutes",
    F.expr(
        """
        timestampdiff(
            MICROSECOND,
            tpep_pickup_datetime,
            tpep_dropoff_datetime
        ) / 60000000.0
        """
    )
)

print("\n========== TRIP DURATION SUMMARY ==========")

profile_df.select(
    "trip_duration_minutes"
).describe().show(
    truncate=False
)


# 8. Identify invalid and extreme values

# These are diagnostic thresholds.
# They are not final data cleaning rules.

conditions = {
    "missing_pickup_timestamp":
        F.col("tpep_pickup_datetime").isNull(),

    "missing_dropoff_timestamp":
        F.col("tpep_dropoff_datetime").isNull(),

    "pickup_outside_2024":
        (
            F.year("tpep_pickup_datetime") != 2024
        ),

    "non_positive_duration":
        F.col("trip_duration_minutes") <= 0,

    "duration_above_120_minutes":
        F.col("trip_duration_minutes") > 120,

    "duration_above_180_minutes":
        F.col("trip_duration_minutes") > 180,

    "duration_above_360_minutes":
        F.col("trip_duration_minutes") > 360,

    "negative_distance":
        F.col("trip_distance") < 0,

    "zero_distance":
        F.col("trip_distance") == 0,

    "distance_above_50_miles":
        F.col("trip_distance") > 50,

    "distance_above_100_miles":
        F.col("trip_distance") > 100,

    "distance_above_200_miles":
        F.col("trip_distance") > 200,

    "negative_fare":
        F.col("fare_amount") < 0,

    "zero_fare":
        F.col("fare_amount") == 0,

    "fare_above_200":
        F.col("fare_amount") > 200,

    "fare_above_500":
        F.col("fare_amount") > 500,

    "fare_above_1000":
        F.col("fare_amount") > 1000,

    "negative_tip":
        F.col("tip_amount") < 0,

    "tip_above_100":
        F.col("tip_amount") > 100,

    "negative_total_amount":
        F.col("total_amount") < 0,

    "zero_total_amount":
        F.col("total_amount") == 0,

    "zero_passenger_count":
        F.col("passenger_count") == 0,

    "passenger_count_above_6":
        F.col("passenger_count") > 6
}

quality_expressions = [
    F.count(
        F.when(condition, 1)
    ).alias(name)
    for name, condition in conditions.items()
]

quality_result = profile_df.agg(
    *quality_expressions
).first().asDict()

quality_statistics = [
    (
        issue,
        int(count),
        round(count / raw_count * 100, 6)
    )
    for issue, count in quality_result.items()
]

quality_df = spark.createDataFrame(
    quality_statistics,
    [
        "quality_issue",
        "affected_records",
        "affected_percentage"
    ]
)

print("\n========== DATA QUALITY ISSUES ==========")

quality_df.show(
    50,
    truncate=False
)

print(
    "Note: Quality conditions may overlap. "
    "Affected record counts must not be summed."
)


# 9. Calculate numerical percentiles

percentile_columns = [
    "trip_distance",
    "trip_duration_minutes",
    "fare_amount",
    "tip_amount",
    "total_amount"
]

probabilities = [
    0.01,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
    0.999
]

quantiles = profile_df.approxQuantile(
    percentile_columns,
    probabilities,
    0.0001
)

percentile_statistics = []

for column, values in zip(
    percentile_columns,
    quantiles
):

    if len(values) != len(probabilities):
        raise ValueError(
            f"Insufficient percentile values for {column}"
        )

    percentile_statistics.append(
        (
            column,
            *[round(value, 4) for value in values]
        )
    )

percentile_df = spark.createDataFrame(
    percentile_statistics,
    [
        "attribute",
        "p01",
        "p25",
        "p50",
        "p75",
        "p90",
        "p95",
        "p99",
        "p99_9"
    ]
)

print("\n========== NUMERICAL PERCENTILES ==========")

percentile_df.show(
    truncate=False
)


# 10. Analyze payment types

print("\n========== PAYMENT TYPE DISTRIBUTION ==========")

payment_summary = (
    raw_df.groupBy("payment_type")
    .agg(
        F.count("*").alias("record_count"),

        F.round(
            F.avg("tip_amount"), 4
        ).alias("avg_recorded_tip"),

        F.count(
            F.when(F.col("tip_amount") == 0, 1)
        ).alias("zero_tip_records")
    )
    .withColumn(
        "record_percentage",
        F.round(
            F.col("record_count") / raw_count * 100,
            4
        )
    )
    .orderBy("payment_type")
)

payment_summary.show(
    20,
    truncate=False
)


# 11. Investigate credit-card tipping

# payment_type = 1 represents credit-card payments.
#
# Cash tips are not reliably represented in the
# recorded tip_amount field.

card_df = raw_df.filter(
    F.col("payment_type") == 1
)

card_count = card_df.count()

print("\n========== CREDIT CARD RECORDS ==========")

print("Credit Card Records:", f"{card_count:,}")

print(
    "Credit Card Percentage:",
    f"{card_count / raw_count * 100:.4f}%"
)

# Investigate the pre-tip recorded trip charge
# as a possible denominator for tip percentage.

tip_profile_df = (
    card_df
    .withColumn(
        "pre_tip_amount",
        F.col("total_amount") - F.col("tip_amount")
    )
    .filter(
        (F.col("pre_tip_amount") > 0)
        & (F.col("tip_amount") >= 0)
        & (~F.isnan("pre_tip_amount"))
        & (~F.isnan("tip_amount"))
    )
    .withColumn(
        "candidate_tip_percentage",
        F.col("tip_amount")
        / F.col("pre_tip_amount") * 100
    )
)

print("\n========== CANDIDATE TIP PERCENTAGE ==========")

tip_profile_df.select(
    "candidate_tip_percentage"
).describe().show(
    truncate=False
)

tip_quantiles = tip_profile_df.approxQuantile(
    "candidate_tip_percentage",
    probabilities,
    0.0001
)

print("\nCandidate Tip Percentage Percentiles:")

for probability, value in zip(
    probabilities,
    tip_quantiles
):

    print(
        f"P{probability * 100:g}: "
        f"{value:.4f}%"
    )


# 12. Analyze location identifier validity

zones_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(
        (RAW_DATA_DIR / "taxi_zone_lookup.csv")
        .as_uri()
    )
)

valid_zone_ids = zones_df.select(
    "LocationID"
).distinct()

invalid_pickup_count = (
    raw_df.join(
        F.broadcast(valid_zone_ids),
        raw_df["PULocationID"]
        == valid_zone_ids["LocationID"],
        "left_anti"
    ).count()
)

invalid_dropoff_count = (
    raw_df.join(
        F.broadcast(valid_zone_ids),
        raw_df["DOLocationID"]
        == valid_zone_ids["LocationID"],
        "left_anti"
    ).count()
)

print("\n========== LOCATION ID VERIFICATION ==========")

print(
    "Unmatched Pickup Location IDs:",
    f"{invalid_pickup_count:,}"
)

print(
    "Unmatched Dropoff Location IDs:",
    f"{invalid_dropoff_count:,}"
)


# 13. Final profiling summary

print("\n========== FINAL PROFILING SUMMARY ==========")

print("Raw Records:", f"{raw_count:,}")
print("Raw Columns:", len(raw_df.columns))
print("Distinct Records:", f"{distinct_count:,}")
print("Duplicate Records:", f"{duplicate_count:,}")
print("Credit Card Records:", f"{card_count:,}")

print("Data Quality Profiling: SUCCESS")
print("Cleaning Applied: No")
print("Raw Data Files: Unchanged")


# 14. Stop Spark session

spark.stop()

print("Spark session stopped successfully.")
