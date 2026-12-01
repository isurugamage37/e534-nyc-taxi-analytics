
"""
Script: 02b_data_cleaning.py

Purpose:
    1. Load the original NYC Yellow Taxi datasets.
    2. Measure data quality before cleaning.
    3. Remove exact duplicate records.
    4. Remove invalid records and selected outliers.
    5. Create new analytical features.
    6. Identify eligible credit-card tipping records.
    7. Compare data quality before and after cleaning.
    8. Save and verify the cleaned Parquet dataset.

The original raw data files remain unchanged.
"""

from pathlib import Path
from functools import reduce

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType
from pyspark import StorageLevel


# 1. Define project paths and cleaning thresholds

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CLEANED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "cleaned"
)

CLEANED_OUTPUT = CLEANED_DATA_DIR / "yellow_taxi_2024"

QUALITY_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "quality"
)

EXPECTED_RAW_COUNT = 41169720

ANALYSIS_YEAR = 2024

MAX_DURATION_MINUTES = 120.0

MAX_DISTANCE_MILES = 50.0

MAX_FARE_AMOUNT = 500.0

MAX_TIP_PERCENTAGE = 100.0

CLEANED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

QUALITY_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


# 2. Initialize Spark session

spark = (
    SparkSession.builder
    .appName("E534_NYC_Taxi_Data_Cleaning")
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

print("\n========== CLEANING THRESHOLDS ==========")

print("Analysis Year:", ANALYSIS_YEAR)
print("Maximum Duration:", MAX_DURATION_MINUTES)
print("Maximum Distance:", MAX_DISTANCE_MILES)
print("Maximum Fare:", MAX_FARE_AMOUNT)
print("Maximum Eligible Tip Percentage:", MAX_TIP_PERCENTAGE)


# 3. Load the original raw datasets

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

# Preserve original column names for consistent
# before-and-after data quality measurements.

original_columns = raw_df.columns

raw_count = raw_df.count()

print("\n========== RAW DATASET ==========")

print("Raw Records:", f"{raw_count:,}")
print("Raw Columns:", len(original_columns))

assert raw_count == EXPECTED_RAW_COUNT, (
    "Unexpected raw dataset count"
)


# 4. Define missing-value measurement function

def calculate_missing_values(df, columns):
    """
    Count missing values using the same definition
    before and after cleaning.

    Missing values:
        NULL for all data types.
        NaN for floating-point data types.
    """

    expressions = []

    for column_name in columns:

        field = df.schema[column_name]

        column = F.col(column_name)

        condition = column.isNull()

        if isinstance(
            field.dataType,
            (DoubleType, FloatType)
        ):

            condition = condition | F.isnan(column)

        expressions.append(
            F.count(
                F.when(condition, 1)
            ).alias(column_name)
        )

    return df.agg(*expressions).first().asDict()


# 5. Define finite numeric value function

def is_finite(column_name):
    """
    Return True for non-null numeric values that
    are neither NaN nor positive/negative infinity.
    """

    column = F.col(column_name)

    return (
        column.isNotNull()
        & (~F.isnan(column))
        & (F.abs(column) < float("inf"))
    )


# 6. Measure missing values before cleaning

missing_before = calculate_missing_values(
    raw_df,
    original_columns
)

print("\n========== MISSING VALUES BEFORE CLEANING ==========")

for column_name, count in missing_before.items():

    print(
        f"{column_name}: {count:,} "
        f"({count / raw_count * 100:.4f}%)"
    )


# 7. Investigate missing values and payment type

print("\n========== MISSING VALUES BY PAYMENT TYPE ==========")

raw_df.groupBy("payment_type").agg(

    F.count("*").alias("record_count"),

    F.count(
        F.when(
            F.col("passenger_count").isNull(),
            1
        )
    ).alias("missing_passenger_count"),

    F.count(
        F.when(
            F.col("RatecodeID").isNull(),
            1
        )
    ).alias("missing_ratecode"),

    F.count(
        F.when(
            F.col("Airport_fee").isNull()
            | F.isnan("Airport_fee"),
            1
        )
    ).alias("missing_airport_fee"),

    F.count(
        F.when(
            F.col("congestion_surcharge").isNull()
            | F.isnan("congestion_surcharge"),
            1
        )
    ).alias("missing_congestion_surcharge"),

    F.count(
        F.when(
            F.col("store_and_fwd_flag").isNull(),
            1
        )
    ).alias("missing_store_and_fwd_flag")

).orderBy("payment_type").show(
    20,
    truncate=False
)


# 8. Remove exact duplicate records

# Compare all 19 original columns.
#
# Persist the deduplicated dataset because subsequent
# cleaning and feature engineering reuse it.

deduplicated_df = raw_df.dropDuplicates(
    original_columns
).persist(
    StorageLevel.MEMORY_AND_DISK
)

deduplicated_count = deduplicated_df.count()

duplicates_removed = raw_count - deduplicated_count

print("\n========== DUPLICATE REMOVAL ==========")

print("Records Before:", f"{raw_count:,}")
print("Records After:", f"{deduplicated_count:,}")
print("Duplicates Removed:", f"{duplicates_removed:,}")


# 9. Calculate trip duration

# Source timestamps are timestamp_ntz.
# Calculate duration from recorded local timestamps.

working_df = deduplicated_df.withColumn(

    "trip_duration_minutes",

    (
        F.expr(
            """
            timestampdiff(
                MICROSECOND,
                tpep_pickup_datetime,
                tpep_dropoff_datetime
            )
            """
        ) / F.lit(60000000.0)
    ).cast("double")
)


# 10. Define sequential cleaning rules

# Each record is assigned its first failed rule.
#
# This prevents double counting when a record
# violates multiple cleaning conditions.

cleaning_rules = [

    (
        "Missing timestamps",

        F.col("tpep_pickup_datetime").isNotNull()
        & F.col("tpep_dropoff_datetime").isNotNull()
    ),

    (
        "Pickup outside 2024",

        F.year("tpep_pickup_datetime")
        == ANALYSIS_YEAR
    ),

    (
        "Non-positive trip duration",

        is_finite("trip_duration_minutes")
        & (F.col("trip_duration_minutes") > 0)
    ),

    (
        "Trip duration above 120 minutes",

        F.col("trip_duration_minutes")
        <= MAX_DURATION_MINUTES
    ),

    (
        "Invalid or non-positive distance",

        is_finite("trip_distance")
        & (F.col("trip_distance") > 0)
    ),

    (
        "Trip distance above 50 miles",

        F.col("trip_distance")
        <= MAX_DISTANCE_MILES
    ),

    (
        "Invalid or non-positive fare",

        is_finite("fare_amount")
        & (F.col("fare_amount") > 0)
    ),

    (
        "Fare amount above 500 dollars",

        F.col("fare_amount")
        <= MAX_FARE_AMOUNT
    ),

    (
        "Invalid or non-positive total amount",

        is_finite("total_amount")
        & (F.col("total_amount") > 0)
    ),

    (
        "Invalid or negative tip amount",

        is_finite("tip_amount")
        & (F.col("tip_amount") >= 0)
    )
]


# Additional cross-attribute speed validation

MAX_AVG_SPEED_MPH = 100.0

print("Maximum Average Speed:", MAX_AVG_SPEED_MPH)

# Calculate speed directly from distance and duration.
# try_divide safely handles zero-duration records.
speed_expression = F.try_divide(
    F.col("trip_distance") * 60.0,
    F.col("trip_duration_minutes")
)

cleaning_rules.append(
    (
        "Invalid or excessive average speed",
        speed_expression.isNotNull()
        & (speed_expression > 0)
        & (speed_expression <= MAX_AVG_SPEED_MPH)
    )
)



# 11. Assign the first failed cleaning rule

# NULL conditions are treated as failed rules.

rejection_expression = F.lit("Accepted")

for rule_name, valid_condition in reversed(
    cleaning_rules
):

    rejection_expression = F.when(

        ~F.coalesce(
            valid_condition,
            F.lit(False)
        ),

        F.lit(rule_name)

    ).otherwise(
        rejection_expression
    )

classified_df = working_df.withColumn(

    "cleaning_status",

    rejection_expression
)


# 12. Calculate cleaning-stage statistics

status_counts = {
    row["cleaning_status"]: row["count"]

    for row in classified_df.groupBy(
        "cleaning_status"
    ).count().collect()
}

cleaning_statistics = []

remaining_count = raw_count

# First cleaning stage: exact duplicate removal.

cleaning_statistics.append(
    (
        1,
        "Exact duplicate records",
        remaining_count,
        duplicates_removed,
        deduplicated_count
    )
)

remaining_count = deduplicated_count

# Subsequent cleaning stages.

for stage_number, (rule_name, _) in enumerate(
    cleaning_rules,
    start=2
):

    removed_count = status_counts.get(
        rule_name,
        0
    )

    after_count = remaining_count - removed_count

    cleaning_statistics.append(
        (
            stage_number,
            rule_name,
            remaining_count,
            removed_count,
            after_count
        )
    )

    remaining_count = after_count

cleaning_summary_df = spark.createDataFrame(

    cleaning_statistics,

    [
        "stage",
        "cleaning_rule",
        "records_before",
        "records_removed",
        "records_after"
    ]
)

print("\n========== SEQUENTIAL CLEANING SUMMARY ==========")

cleaning_summary_df.orderBy(
    "stage"
).show(
    30,
    truncate=False
)


# 13. Retain records that pass all cleaning rules

cleaned_base_df = classified_df.filter(

    F.col("cleaning_status") == "Accepted"

).drop(
    "cleaning_status"
)

expected_cleaned_count = status_counts.get(
    "Accepted",
    0
)

assert remaining_count == expected_cleaned_count, (
    "Cleaning-stage counts are inconsistent"
)

print("\n========== BASE CLEANING RESULTS ==========")

print(
    "Expected Cleaned Records:",
    f"{expected_cleaned_count:,}"
)

print(
    "Total Removed Records:",
    f"{raw_count - expected_cleaned_count:,}"
)


# 14. Create temporal features

cleaned_df = (

    cleaned_base_df

    .withColumn(
        "pickup_year",
        F.year("tpep_pickup_datetime")
    )

    .withColumn(
        "pickup_month",
        F.month("tpep_pickup_datetime")
    )

    .withColumn(
        "pickup_hour",
        F.hour("tpep_pickup_datetime")
    )

    .withColumn(
        "pickup_day_of_week",
        F.date_format(
            "tpep_pickup_datetime",
            "EEEE"
        )
    )

    .withColumn(

        "day_type",

        F.when(
            F.dayofweek(
                "tpep_pickup_datetime"
            ).isin(1, 7),

            "Weekend"

        ).otherwise(
            "Weekday"
        )
    )
)


# 15. Create distance categories

cleaned_df = cleaned_df.withColumn(

    "distance_category",

    F.when(
        F.col("trip_distance") < 2,
        "Short"
    )

    .when(
        F.col("trip_distance") < 5,
        "Medium"
    )

    .when(
        F.col("trip_distance") < 10,
        "Long"
    )

    .otherwise(
        "Very Long"
    )
)


# 16. Create time-of-day categories

cleaned_df = cleaned_df.withColumn(

    "time_of_day",

    F.when(
        F.col("pickup_hour") < 6,
        "Night"
    )

    .when(
        F.col("pickup_hour") < 12,
        "Morning"
    )

    .when(
        F.col("pickup_hour") < 18,
        "Afternoon"
    )

    .otherwise(
        "Evening"
    )
)


# 17. Calculate average trip speed

cleaned_df = cleaned_df.withColumn(

    "avg_speed_mph",

    F.col("trip_distance")
    / (F.col("trip_duration_minutes") / 60.0)
)


# 18. Calculate pre-tip amount

cleaned_df = cleaned_df.withColumn(

    "pre_tip_amount",

    F.col("total_amount") - F.col("tip_amount")
)


# 19. Calculate recorded credit-card tip percentage

# Cash and other payment methods receive NULL
# tip percentages instead of misleading zeros.
#
# Zero credit-card tips remain valid.

cleaned_df = cleaned_df.withColumn(

    "tip_percentage",

    F.when(

        (F.col("payment_type") == 1)

        & is_finite("pre_tip_amount")

        & (F.col("pre_tip_amount") > 0),

        F.col("tip_amount")
        / F.col("pre_tip_amount") * 100.0

    ).otherwise(

        F.lit(None).cast("double")
    )
)


# 20. Identify eligible tipping records

# Tip percentages above 100% remain available
# for sensitivity analysis but are excluded from
# the primary tipping analysis.

cleaned_df = cleaned_df.withColumn(

    "is_tip_eligible",

    F.coalesce(

        (F.col("payment_type") == 1)

        & is_finite("tip_percentage")

        & (F.col("tip_percentage") >= 0)

        & (
            F.col("tip_percentage")
            <= MAX_TIP_PERCENTAGE
        ),

        F.lit(False)
    )
)


# 21. Persist and verify the cleaned dataset

cleaned_df = cleaned_df.persist(
    StorageLevel.MEMORY_AND_DISK
)

cleaned_count = cleaned_df.count()

# The cleaned dataset is now materialized.
# Release the deduplicated dataset from storage.

deduplicated_df.unpersist()

assert cleaned_count == expected_cleaned_count, (
    "Unexpected cleaned dataset count"
)

assert cleaned_count > 0, (
    "The cleaned dataset is empty"
)

removed_count = raw_count - cleaned_count

retention_percentage = (
    cleaned_count / raw_count * 100
)

print("\n========== CLEANED DATASET SUMMARY ==========")

print("Raw Records:", f"{raw_count:,}")
print("Cleaned Records:", f"{cleaned_count:,}")
print("Removed Records:", f"{removed_count:,}")

print(
    "Removed Percentage:",
    f"{removed_count / raw_count * 100:.4f}%"
)

print(
    "Retention Percentage:",
    f"{retention_percentage:.4f}%"
)

print("Original Columns:", len(original_columns))
print("Cleaned Columns:", len(cleaned_df.columns))

print(
    "New Columns:",
    len(cleaned_df.columns) - len(original_columns)
)


# 22. Display engineered features

new_columns = [

    column_name

    for column_name in cleaned_df.columns

    if column_name not in original_columns
]

print("\n========== NEWLY ENGINEERED FEATURES ==========")

for column_name in new_columns:

    print(column_name)

print("\n========== CLEANED DATASET SCHEMA ==========")

cleaned_df.printSchema()

print("\n========== SAMPLE ENGINEERED RECORDS ==========")

cleaned_df.select(

    "tpep_pickup_datetime",
    "trip_distance",
    "trip_duration_minutes",
    "distance_category",
    "pickup_hour",
    "time_of_day",
    "day_type",
    "avg_speed_mph"

).show(
    10,
    truncate=False
)

print("\n========== SAMPLE TIPPING FEATURES ==========")

cleaned_df.select(

    "payment_type",
    "fare_amount",
    "total_amount",
    "tip_amount",
    "pre_tip_amount",
    "tip_percentage",
    "is_tip_eligible"

).show(
    15,
    truncate=False
)


# 23. Compare missing values before and after

missing_after = calculate_missing_values(

    cleaned_df,

    original_columns
)

missing_comparison = [

    (
        column_name,

        int(missing_before[column_name]),

        round(
            missing_before[column_name]
            / raw_count * 100,
            4
        ),

        int(missing_after[column_name]),

        round(
            missing_after[column_name]
            / cleaned_count * 100,
            4
        )
    )

    for column_name in original_columns
]

missing_comparison_df = spark.createDataFrame(

    missing_comparison,

    [
        "column_name",
        "missing_before",
        "missing_pct_before",
        "missing_after",
        "missing_pct_after"
    ]
)

print("\n========== BEFORE-AND-AFTER MISSING VALUES ==========")

missing_comparison_df.orderBy(

    F.desc("missing_before"),

    F.asc("column_name")

).show(
    30,
    truncate=False
)


# 24. Verify exact duplicates after cleaning

# Use the same 19 original columns as the
# before-cleaning duplicate measurement.

cleaned_distinct_count = cleaned_df.select(

    *original_columns

).dropDuplicates().count()

duplicates_after = (

    cleaned_count - cleaned_distinct_count
)

print("\n========== DUPLICATE VERIFICATION ==========")

print(
    "Duplicates Before:",
    f"{duplicates_removed:,}"
)

print(
    "Duplicates After:",
    f"{duplicates_after:,}"
)

assert duplicates_after == 0, (
    "Duplicate records remain after cleaning"
)


# 25. Verify that all cleaning rules are satisfied

validation_expressions = [

    F.count(

        F.when(

            ~F.coalesce(
                valid_condition,
                F.lit(False)
            ),

            1
        )

    ).alias(rule_name)

    for rule_name, valid_condition in cleaning_rules
]

validation_result = cleaned_df.agg(

    *validation_expressions

).first().asDict()

print("\n========== CLEANING RULE VERIFICATION ==========")

for rule_name, violations in validation_result.items():

    print(f"{rule_name}: {violations:,}")

    assert violations == 0, (
        f"Cleaning rule violation: {rule_name}"
    )

print("All Cleaning Rules: PASSED")


# 26. Analyze the tipping eligibility population

tip_statistics = cleaned_df.agg(

    F.count(

        F.when(
            F.col("payment_type") == 1,
            1
        )

    ).alias("cleaned_credit_card_records"),

    F.count(

        F.when(
            F.col("is_tip_eligible"),
            1
        )

    ).alias("eligible_tip_records"),

    F.count(

        F.when(

            F.col("is_tip_eligible")
            & (F.col("tip_amount") == 0),

            1
        )

    ).alias("eligible_zero_tip_records"),

    F.count(

        F.when(

            (F.col("payment_type") == 1)
            & F.col("tip_percentage").isNull(),

            1
        )

    ).alias("undefined_credit_card_tip_percentage"),

    F.count(

        F.when(

            (F.col("payment_type") == 1)
            & (
                F.col("tip_percentage")
                > MAX_TIP_PERCENTAGE
            ),

            1
        )

    ).alias("tip_percentage_above_100")

).first().asDict()

print("\n========== TIPPING ELIGIBILITY SUMMARY ==========")

for metric_name, value in tip_statistics.items():

    print(f"{metric_name}: {value:,}")

eligible_count = tip_statistics[
    "eligible_tip_records"
]

assert eligible_count > 0, (
    "No eligible tipping records found"
)

print(
    "Eligible Percentage of Cleaned Records:",
    f"{eligible_count / cleaned_count * 100:.4f}%"
)


# 27. Display numerical summary after cleaning

print("\n========== CLEANED NUMERICAL SUMMARY ==========")

cleaned_df.select(

    "trip_distance",
    "trip_duration_minutes",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "avg_speed_mph"

).describe().show(
    truncate=False
)

print("\n========== ELIGIBLE TIP PERCENTAGE SUMMARY ==========")

cleaned_df.filter(

    F.col("is_tip_eligible")

).select(

    "tip_percentage"

).describe().show(
    truncate=False
)


# 28. Display preliminary feature distributions

# These are feature validation counts, not the
# final analytical aggregations.

print("\n========== DISTANCE CATEGORY DISTRIBUTION ==========")

cleaned_df.groupBy(

    "distance_category"

).count().orderBy(

    F.desc("count")

).show(
    truncate=False
)

print("\n========== TIME-OF-DAY DISTRIBUTION ==========")

cleaned_df.groupBy(

    "time_of_day"

).count().orderBy(

    F.desc("count")

).show(
    truncate=False
)


# 29. Save data quality comparison

quality_summary_df = spark.createDataFrame(

    [
        (
            "Total records",
            raw_count,
            cleaned_count
        ),

        (
            "Exact duplicate records",
            duplicates_removed,
            duplicates_after
        )
    ],

    [
        "metric",
        "before_cleaning",
        "after_cleaning"
    ]
)

print("\n========== OVERALL DATA QUALITY COMPARISON ==========")

quality_summary_df.show(
    truncate=False
)

quality_tables = [

    (
        "cleaning_stages",
        cleaning_summary_df
    ),

    (
        "missing_value_comparison",
        missing_comparison_df
    ),

    (
        "quality_summary",
        quality_summary_df
    )
]

for table_name, table_df in quality_tables:

    output_path = QUALITY_OUTPUT / table_name

    (
        table_df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .csv(output_path.as_uri())
    )

    print("Saved Quality Table:", output_path)


# 30. Save cleaned dataset in Parquet format

print("\n========== SAVE CLEANED DATASET ==========")

print("Output Directory:", CLEANED_OUTPUT)

# Partition by pickup month for efficient
# month-specific analysis.
#
# Overwrite applies only to the processed output,
# never to the original raw data.

(
    cleaned_df.write
    .mode("overwrite")
    .partitionBy("pickup_month")
    .parquet(CLEANED_OUTPUT.as_uri())
)

print("Cleaned Dataset Saved Successfully")

cleaned_df.unpersist()


# 31. Read the saved dataset and verify it

print("\n========== SAVED DATASET VERIFICATION ==========")

saved_df = spark.read.parquet(

    CLEANED_OUTPUT.as_uri()
)

saved_count = saved_df.count()

print("Expected Records:", f"{cleaned_count:,}")
print("Saved Records:", f"{saved_count:,}")
print("Saved Columns:", len(saved_df.columns))

assert saved_count == cleaned_count, (
    "Saved dataset count does not match cleaned count"
)

assert set(saved_df.columns) == set(cleaned_df.columns), (
    "Saved dataset columns do not match"
)

saved_eligible_count = saved_df.filter(

    F.col("is_tip_eligible")

).count()

assert saved_eligible_count == eligible_count, (
    "Saved tipping eligibility count does not match"
)

print(
    "Saved Eligible Tip Records:",
    f"{saved_eligible_count:,}"
)

print("Saved Dataset Verification: PASSED")


# 32. Display final summary

print("\n========== FINAL CLEANING SUMMARY ==========")

print("Raw Records:", f"{raw_count:,}")
print("Cleaned Records:", f"{cleaned_count:,}")
print("Removed Records:", f"{removed_count:,}")

print(
    "Retention Percentage:",
    f"{retention_percentage:.4f}%"
)

print("Duplicates Before:", duplicates_removed)
print("Duplicates After:", duplicates_after)

print("Original Columns:", len(original_columns))
print("Final Columns:", len(saved_df.columns))
print("New Features:", len(new_columns))

print(
    "Eligible Tipping Records:",
    f"{eligible_count:,}"
)

print("Cleaned Dataset:", CLEANED_OUTPUT)
print("Quality Reports:", QUALITY_OUTPUT)

print("Data Cleaning: SUCCESS")
print("Feature Engineering: SUCCESS")
print("Saved Dataset Verification: PASSED")
print("Raw Data Files: Unchanged")


# 33. Stop Spark session

spark.stop()

print("Spark session stopped successfully.")
