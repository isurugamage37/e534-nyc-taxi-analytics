
"""
Script: 03_data_aggregation.py

Purpose:
    1. Load the verified cleaned dataset.
    2. Calculate aggregated metrics using PySpark.
    3. Save aggregated datasets as CSV files.
    4. Read saved datasets back and verify their counts.
    5. Prepare data for visualization and SQL analysis.
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel


# 1. Project configuration

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned"
    / "yellow_taxi_2024"
)

AGGREGATED_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aggregated"
)

EXPECTED_TOTAL_RECORDS = 39647932

EXPECTED_ELIGIBLE_RECORDS = 30130709

AGGREGATED_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


# 2. Initialize Spark session

spark = (
    SparkSession.builder
    .appName("E534_NYC_Taxi_Data_Aggregation")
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


# 3. Load the cleaned dataset

df = spark.read.parquet(
    CLEANED_DATA_PATH.as_uri()
)

# Select only columns needed for aggregation.
# This reduces memory usage.

df = df.select(
    "pickup_month",
    "pickup_hour",
    "pickup_day_of_week",
    "day_type",
    "distance_category",
    "time_of_day",
    "PULocationID",
    "trip_distance",
    "trip_duration_minutes",
    "avg_speed_mph",
    "fare_amount",
    "total_amount",
    "tip_amount",
    "tip_percentage",
    "is_tip_eligible"
)

df = df.persist(
    StorageLevel.MEMORY_AND_DISK
)

total_records = df.count()

eligible_records = df.filter(
    F.col("is_tip_eligible")
).count()

assert total_records == EXPECTED_TOTAL_RECORDS

assert eligible_records == EXPECTED_ELIGIBLE_RECORDS

print("\n========== INPUT DATASET VERIFICATION ==========")

print("Total Cleaned Records:", f"{total_records:,}")

print("Eligible Tipping Records:", f"{eligible_records:,}")

print("Input Dataset Verification: PASSED")


# 4. Define reusable aggregation metrics

# General trip statistics use all cleaned records.
#
# Tipping statistics use only eligible credit-card
# transactions, including valid zero-tip transactions.

def aggregation_metrics():

    return [

        F.count("*").alias(
            "total_trips"
        ),

        F.count(
            F.when(
                F.col("is_tip_eligible"),
                1
            )
        ).alias(
            "eligible_tip_trips"
        ),

        F.avg("trip_distance").alias(
            "avg_distance_miles"
        ),

        F.avg("trip_duration_minutes").alias(
            "avg_duration_minutes"
        ),

        F.avg("avg_speed_mph").alias(
            "avg_speed_mph"
        ),

        F.avg("fare_amount").alias(
            "avg_fare_amount"
        ),

        F.sum("fare_amount").alias(
            "total_fare_amount"
        ),

        F.avg("total_amount").alias(
            "avg_total_amount"
        ),

        F.sum("total_amount").alias(
            "total_recorded_amount"
        ),

        F.avg(
            F.when(
                F.col("is_tip_eligible"),
                F.col("tip_amount")
            )
        ).alias(
            "avg_eligible_tip_amount"
        ),

        F.avg(
            F.when(
                F.col("is_tip_eligible"),
                F.col("tip_percentage")
            )
        ).alias(
            "avg_tip_percentage"
        ),

        F.count(
            F.when(
                F.col("is_tip_eligible")
                & (F.col("tip_amount") == 0),
                1
            )
        ).alias(
            "zero_tip_trips"
        ),

        F.count(
            F.when(
                F.col("is_tip_eligible")
                & (F.col("tip_percentage") >= 20),
                1
            )
        ).alias(
            "high_tip_trips"
        )
    ]


# 5. Add percentage-based aggregated metrics

def add_percentage_metrics(result_df):

    return (
        result_df

        .withColumn(
            "eligible_trip_percentage",
            F.try_divide(
                F.col("eligible_tip_trips") * 100.0,
                F.col("total_trips")
            )
        )

        .withColumn(
            "zero_tip_percentage",
            F.try_divide(
                F.col("zero_tip_trips") * 100.0,
                F.col("eligible_tip_trips")
            )
        )

        .withColumn(
            "high_tip_percentage",
            F.try_divide(
                F.col("high_tip_trips") * 100.0,
                F.col("eligible_tip_trips")
            )
        )
    )


# 6. Define reusable aggregation function

def aggregate_by(*group_columns):

    result_df = (
        df.groupBy(*group_columns)
        .agg(*aggregation_metrics())
    )

    return add_percentage_metrics(result_df)


# 7. Define display function

def display_results(title, result_df, rows=30):

    print(f"\n========== {title} ==========")

    # Round numeric values only for terminal display.
    # Saved results preserve their original precision.

    display_df = result_df.select(
        *[
            F.round(F.col(field.name), 4).alias(field.name)
            if field.dataType.simpleString() == "double"
            else F.col(field.name)
            for field in result_df.schema.fields
        ]
    )

    display_df.show(
        rows,
        truncate=False
    )


# 8. Save and verify aggregated datasets

verification_results = []


def save_and_verify(result_df, dataset_name):

    output_path = AGGREGATED_OUTPUT / dataset_name

    result_df = result_df.persist(
        StorageLevel.MEMORY_AND_DISK
    )

    expected_rows = result_df.count()

    # Each aggregation partitions the complete dataset.
    # Therefore, group counts must sum to input counts.

    source_totals = result_df.agg(

        F.sum("total_trips").alias("total"),

        F.sum("eligible_tip_trips").alias("eligible")

    ).first()

    assert source_totals["total"] == total_records, (
        f"Trip count mismatch in {dataset_name}"
    )

    assert source_totals["eligible"] == eligible_records, (
        f"Eligible trip count mismatch in {dataset_name}"
    )

    # Aggregated datasets are small, so a single CSV
    # part file is appropriate for dashboard loading.

    (
        result_df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .csv(output_path.as_uri())
    )

    # Read the saved CSV back using the original schema.

    saved_df = (
        spark.read
        .option("header", "true")
        .schema(result_df.schema)
        .csv(output_path.as_uri())
    )

    saved_rows = saved_df.count()

    saved_totals = saved_df.agg(

        F.sum("total_trips").alias("total"),

        F.sum("eligible_tip_trips").alias("eligible")

    ).first()

    assert saved_rows == expected_rows

    assert saved_totals["total"] == total_records

    assert saved_totals["eligible"] == eligible_records

    verification_results.append(
        (
            dataset_name,
            expected_rows,
            saved_rows,
            "PASSED"
        )
    )

    print("\nSaved Dataset:", dataset_name)

    print("Output Path:", output_path)

    print("Expected Aggregated Rows:", expected_rows)

    print("Saved Aggregated Rows:", saved_rows)

    print("Total Trip Count Verification: PASSED")

    print("Eligible Trip Count Verification: PASSED")

    print("Saved Dataset Verification: PASSED")

    result_df.unpersist()


# 9. Aggregation 1 - Overall trip statistics

overall_stats = aggregate_by()

display_results(
    "AGGREGATION 1 - OVERALL TRIP STATISTICS",
    overall_stats
)

save_and_verify(
    overall_stats,
    "overall_statistics"
)


# 10. Aggregation 2 - Monthly trip statistics

monthly_stats = (
    aggregate_by("pickup_month")
    .orderBy("pickup_month")
)

display_results(
    "AGGREGATION 2 - MONTHLY TRIP STATISTICS",
    monthly_stats,
    12
)

save_and_verify(
    monthly_stats,
    "monthly_statistics"
)


# 11. Aggregation 3 - Distance category statistics

distance_order = (

    F.when(F.col("distance_category") == "Short", 1)

    .when(F.col("distance_category") == "Medium", 2)

    .when(F.col("distance_category") == "Long", 3)

    .when(F.col("distance_category") == "Very Long", 4)

    .otherwise(5)
)

distance_stats = (
    aggregate_by("distance_category")
    .withColumn("distance_order", distance_order)
    .orderBy("distance_order")
)

display_results(
    "AGGREGATION 3 - DISTANCE CATEGORY STATISTICS",
    distance_stats
)

save_and_verify(
    distance_stats,
    "distance_statistics"
)


# 12. Aggregation 4 - Time-of-day statistics

time_order = (

    F.when(F.col("time_of_day") == "Night", 1)

    .when(F.col("time_of_day") == "Morning", 2)

    .when(F.col("time_of_day") == "Afternoon", 3)

    .when(F.col("time_of_day") == "Evening", 4)

    .otherwise(5)
)

time_stats = (
    aggregate_by("time_of_day")
    .withColumn("time_order", time_order)
    .orderBy("time_order")
)

display_results(
    "AGGREGATION 4 - TIME-OF-DAY STATISTICS",
    time_stats
)

save_and_verify(
    time_stats,
    "time_of_day_statistics"
)


# 13. Aggregation 5 - Hourly trip statistics

hourly_stats = (
    aggregate_by("pickup_hour")
    .orderBy("pickup_hour")
)

display_results(
    "AGGREGATION 5 - HOURLY TRIP STATISTICS",
    hourly_stats,
    24
)

save_and_verify(
    hourly_stats,
    "hourly_statistics"
)


# 14. Aggregation 6 - Weekday and weekend statistics

day_type_stats = (
    aggregate_by("day_type")
    .orderBy("day_type")
)

display_results(
    "AGGREGATION 6 - WEEKDAY AND WEEKEND STATISTICS",
    day_type_stats
)

save_and_verify(
    day_type_stats,
    "day_type_statistics"
)


# 15. Aggregation 7 - Distance and time statistics

distance_time_stats = (

    aggregate_by(
        "distance_category",
        "time_of_day"
    )

    .withColumn(
        "distance_order",
        distance_order
    )

    .withColumn(
        "time_order",
        time_order
    )

    .orderBy(
        "distance_order",
        "time_order"
    )
)

display_results(
    "AGGREGATION 7 - DISTANCE AND TIME STATISTICS",
    distance_time_stats,
    16
)

save_and_verify(
    distance_time_stats,
    "distance_time_statistics"
)


# 16. Aggregation 8 - Pickup location statistics

pickup_location_stats = (

    aggregate_by("PULocationID")

    .orderBy(
        F.desc("total_trips"),
        F.asc("PULocationID")
    )
)

display_results(
    "AGGREGATION 8 - PICKUP LOCATION STATISTICS",
    pickup_location_stats,
    20
)

save_and_verify(
    pickup_location_stats,
    "pickup_location_statistics"
)


# 17. Display primary research question results

print("\n========== DISTANCE AND TIPPING COMPARISON ==========")

distance_stats.select(

    "distance_category",

    "total_trips",

    "eligible_tip_trips",

    F.round(
        "avg_distance_miles", 4
    ).alias("avg_distance_miles"),

    F.round(
        "avg_eligible_tip_amount", 4
    ).alias("avg_tip_amount"),

    F.round(
        "avg_tip_percentage", 4
    ).alias("avg_tip_percentage"),

    F.round(
        "high_tip_percentage", 4
    ).alias("high_tip_percentage")

).show(
    truncate=False
)


print("\n========== TIME OF DAY AND TIPPING COMPARISON ==========")

time_stats.select(

    "time_of_day",

    "total_trips",

    "eligible_tip_trips",

    F.round(
        "avg_tip_percentage", 4
    ).alias("avg_tip_percentage"),

    F.round(
        "zero_tip_percentage", 4
    ).alias("zero_tip_percentage"),

    F.round(
        "high_tip_percentage", 4
    ).alias("high_tip_percentage")

).show(
    truncate=False
)


# 18. Save aggregation verification summary

verification_df = spark.createDataFrame(

    verification_results,

    [
        "dataset_name",
        "expected_rows",
        "saved_rows",
        "verification_status"
    ]
)

print("\n========== AGGREGATED DATASET VERIFICATION ==========")

verification_df.show(
    truncate=False
)

verification_path = (
    AGGREGATED_OUTPUT
    / "aggregation_verification"
)

(
    verification_df.coalesce(1)
    .write
    .mode("overwrite")
    .option("header", "true")
    .csv(verification_path.as_uri())
)

assert len(verification_results) == 8


# 19. Final summary

print("\n========== FINAL AGGREGATION SUMMARY ==========")

print("Input Cleaned Records:", f"{total_records:,}")

print("Eligible Tipping Records:", f"{eligible_records:,}")

print("Aggregated Datasets Created:", len(verification_results))

print("Aggregated Output Directory:", AGGREGATED_OUTPUT)

print("Data Aggregation: SUCCESS")

print("Saved Dataset Verification: PASSED")

print("Raw Dataset Modified: No")

print("Cleaned Dataset Modified: No")

print("Ready for Spark SQL Analysis: YES")

df.unpersist()

spark.stop()

print("Spark session stopped successfully.")
