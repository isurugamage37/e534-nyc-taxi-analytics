
"""
Script: 02c_verify_cleaned_data.py

Purpose:
    Independently verify the final cleaned dataset
    before performing data aggregation and SQL analysis.
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# 1. Project configuration

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned"
    / "yellow_taxi_2024"
)

RAW_RECORD_COUNT = 41169720

EXPECTED_CLEANED_COUNT = 39647932

EXPECTED_ELIGIBLE_COUNT = 30130709

EXPECTED_COLUMN_COUNT = 31

MAX_AVG_SPEED_MPH = 100.0


# 2. Initialize Spark

spark = (
    SparkSession.builder
    .appName("E534_Final_Cleaned_Data_Verification")
    .master("local[8]")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# 3. Load final cleaned dataset

print("\n========== LOAD CLEANED DATASET ==========")

df = spark.read.parquet(
    CLEANED_DATA_PATH.as_uri()
)

print("Dataset Path:", CLEANED_DATA_PATH)

print("Total Columns:", len(df.columns))


# 4. Calculate final verification metrics

result = df.agg(

    F.count("*").alias("total_records"),

    F.count(
        F.when(F.col("is_tip_eligible"), 1)
    ).alias("eligible_records"),

    F.count(
        F.when(
            F.col("avg_speed_mph").isNull()
            | F.isnan("avg_speed_mph")
            | (F.col("avg_speed_mph") <= 0)
            | (F.col("avg_speed_mph") > MAX_AVG_SPEED_MPH),
            1
        )
    ).alias("invalid_speed_records"),

    F.min("avg_speed_mph").alias("minimum_speed"),

    F.max("avg_speed_mph").alias("maximum_speed"),

    F.avg("avg_speed_mph").alias("mean_speed"),

    F.count(
        F.when(
            F.col("is_tip_eligible")
            & (F.col("tip_amount") == 0),
            1
        )
    ).alias("eligible_zero_tip_records"),

    F.avg(
        F.when(
            F.col("is_tip_eligible"),
            F.col("tip_percentage")
        )
    ).alias("mean_eligible_tip_percentage"),

    F.countDistinct(
        "pickup_month"
    ).alias("monthly_partitions")

).first()


total_records = result["total_records"]

eligible_records = result["eligible_records"]

invalid_speed_records = result["invalid_speed_records"]

removed_records = RAW_RECORD_COUNT - total_records

retention_percentage = (
    total_records / RAW_RECORD_COUNT * 100
)


# 5. Display verification results

print("\n========== FINAL DATASET STATISTICS ==========")

print("Raw Records:", f"{RAW_RECORD_COUNT:,}")

print("Cleaned Records:", f"{total_records:,}")

print("Removed Records:", f"{removed_records:,}")

print(
    "Retention Percentage:",
    f"{retention_percentage:.4f}%"
)

print("Final Columns:", len(df.columns))

print(
    "Eligible Tipping Records:",
    f"{eligible_records:,}"
)

print(
    "Eligible Zero-Tip Records:",
    f"{result['eligible_zero_tip_records']:,}"
)

print(
    "Mean Eligible Tip Percentage:",
    f"{result['mean_eligible_tip_percentage']:.6f}%"
)

print(
    "Minimum Average Speed:",
    f"{result['minimum_speed']:.6f} mph"
)

print(
    "Maximum Average Speed:",
    f"{result['maximum_speed']:.6f} mph"
)

print(
    "Mean Average Speed:",
    f"{result['mean_speed']:.6f} mph"
)

print(
    "Invalid Speed Records:",
    invalid_speed_records
)

print(
    "Distinct Pickup Months:",
    result["monthly_partitions"]
)


# 6. Validate expected results

assert total_records == EXPECTED_CLEANED_COUNT, (
    "Unexpected cleaned dataset record count"
)

assert eligible_records == EXPECTED_ELIGIBLE_COUNT, (
    "Unexpected eligible tipping record count"
)

assert len(df.columns) == EXPECTED_COLUMN_COUNT, (
    "Unexpected column count"
)

assert invalid_speed_records == 0, (
    "Invalid average speeds remain in the dataset"
)

assert result["monthly_partitions"] == 12, (
    "Dataset does not contain all 12 months"
)

print("\n========== VERIFICATION CHECKS ==========")

print("Cleaned Record Count: PASSED")

print("Eligible Tipping Record Count: PASSED")

print("Column Count: PASSED")

print("Average Speed Validation: PASSED")

print("Monthly Coverage: PASSED")


# 7. Verify distance category distributions

print("\n========== DISTANCE CATEGORY DISTRIBUTION ==========")

df.groupBy("distance_category").agg(

    F.count("*").alias("total_records"),

    F.count(
        F.when(F.col("is_tip_eligible"), 1)
    ).alias("eligible_tip_records")

).orderBy(
    "distance_category"
).show(
    truncate=False
)


# 8. Verify monthly distributions

print("\n========== MONTHLY RECORD DISTRIBUTION ==========")

df.groupBy(
    "pickup_month"
).count().orderBy(
    "pickup_month"
).show(
    12,
    truncate=False
)


# 9. Verify numerical attributes

print("\n========== FINAL NUMERICAL SUMMARY ==========")

df.select(

    "trip_distance",

    "trip_duration_minutes",

    "avg_speed_mph",

    "fare_amount",

    "tip_amount",

    "total_amount"

).describe().show(
    truncate=False
)


# 10. Final summary

print("\n========== FINAL VERIFICATION SUMMARY ==========")

print("Final Cleaned Dataset: VERIFIED")

print("Data Cleaning: COMPLETE")

print("Feature Engineering: COMPLETE")

print("Average Speed Outliers: REMOVED")

print("Dataset Modified by Verification: No")

print("Ready for Data Aggregation: YES")

spark.stop()

print("Spark session stopped successfully.")
