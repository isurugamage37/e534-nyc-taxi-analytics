
"""
Script: 02b_extra_validation.py

Purpose:
    Investigate remaining potential outliers in the
    cleaned dataset before analytical aggregation.

    This script does not modify any data.
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# 1. Define dataset path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned"
    / "yellow_taxi_2024"
)

EXPECTED_COUNT = 39658240


# 2. Initialize Spark

spark = (
    SparkSession.builder
    .appName("E534_Additional_Data_Validation")
    .master("local[8]")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# 3. Load the cleaned dataset

df = spark.read.parquet(
    CLEANED_DATA_PATH.as_uri()
)

total_count = df.count()

assert total_count == EXPECTED_COUNT

print("\n========== CLEANED DATASET ==========")

print("Total Records:", f"{total_count:,}")
print("Total Columns:", len(df.columns))


# 4. Define candidate outlier conditions

conditions = {

    "speed_above_60_mph":
        F.col("avg_speed_mph") > 60,

    "speed_above_80_mph":
        F.col("avg_speed_mph") > 80,

    "speed_above_100_mph":
        F.col("avg_speed_mph") > 100,

    "speed_above_150_mph":
        F.col("avg_speed_mph") > 150,

    "duration_below_30_seconds":
        F.col("trip_duration_minutes") < 0.5,

    "duration_below_60_seconds":
        F.col("trip_duration_minutes") < 1,

    "fare_below_1_dollar":
        F.col("fare_amount") < 1,

    "tip_above_100_dollars":
        F.col("tip_amount") > 100,

    "total_above_500_dollars":
        F.col("total_amount") > 500
}


# 5. Count candidate outliers

expressions = [

    F.count(
        F.when(condition, 1)
    ).alias(condition_name)

    for condition_name, condition
    in conditions.items()
]

outlier_counts = df.agg(
    *expressions
).first().asDict()

outlier_rows = [

    (
        condition_name,
        int(count),
        round(count / total_count * 100, 6)
    )

    for condition_name, count
    in outlier_counts.items()
]

outlier_df = spark.createDataFrame(

    outlier_rows,

    [
        "candidate_outlier",
        "affected_records",
        "affected_percentage"
    ]
)

print("\n========== ADDITIONAL OUTLIER ANALYSIS ==========")

outlier_df.show(
    30,
    truncate=False
)

print(
    "Note: Conditions overlap. "
    "Affected counts must not be summed."
)


# 6. Calculate average speed percentiles

probabilities = [
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
    0.999,
    0.9999
]

percentiles = df.approxQuantile(

    "avg_speed_mph",

    probabilities,

    0.00001
)

print("\n========== AVERAGE SPEED PERCENTILES ==========")

for probability, value in zip(
    probabilities,
    percentiles
):

    print(
        f"P{probability * 100:g}: "
        f"{value:.4f} mph"
    )


# 7. Inspect records with extreme average speeds

print("\n========== EXTREME SPEED RECORDS ==========")

df.select(

    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "trip_duration_minutes",
    "avg_speed_mph",
    "fare_amount",
    "tip_amount",
    "payment_type",
    "is_tip_eligible"

).orderBy(

    F.desc("avg_speed_mph")

).show(
    20,
    truncate=False
)


# 8. Investigate high speeds by distance category

print("\n========== HIGH SPEEDS BY DISTANCE CATEGORY ==========")

df.groupBy("distance_category").agg(

    F.count("*").alias("total_records"),

    F.count(
        F.when(
            F.col("avg_speed_mph") > 100,
            1
        )
    ).alias("speed_above_100"),

    F.count(
        F.when(

            (F.col("avg_speed_mph") > 100)
            & F.col("is_tip_eligible"),

            1
        )
    ).alias("affected_eligible_tip_records"),

    F.round(
        F.avg("avg_speed_mph"),
        4
    ).alias("average_speed")

).orderBy(
    "distance_category"
).show(
    truncate=False
)


# 9. Investigate tipping population impact

print("\n========== SPEED FILTER SENSITIVITY ==========")

eligible_df = df.filter(
    F.col("is_tip_eligible")
)

sensitivity_rows = []

for threshold in [None, 60, 80, 100, 150]:

    if threshold is None:

        candidate_df = eligible_df

        scenario = "No speed filter"

    else:

        candidate_df = eligible_df.filter(
            F.col("avg_speed_mph") <= threshold
        )

        scenario = f"Speed <= {threshold} mph"

    result = candidate_df.agg(

        F.count("*").alias("eligible_records"),

        F.avg("tip_percentage").alias(
            "avg_tip_percentage"
        )

    ).first()

    sensitivity_rows.append(

        (
            scenario,

            result["eligible_records"],

            round(
                result["avg_tip_percentage"],
                6
            )
        )
    )

sensitivity_df = spark.createDataFrame(

    sensitivity_rows,

    [
        "scenario",
        "eligible_records",
        "avg_tip_percentage"
    ]
)

sensitivity_df.show(
    truncate=False
)


# 10. Final summary

print("\n========== FINAL VALIDATION SUMMARY ==========")

print("Cleaned Records:", f"{total_count:,}")

print("Additional Outlier Investigation: SUCCESS")

print("Additional Cleaning Applied: No")

print("Cleaned Dataset Modified: No")

print("Raw Dataset Modified: No")

spark.stop()

print("Spark session stopped successfully.")
