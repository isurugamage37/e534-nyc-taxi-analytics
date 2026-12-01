
"""
Task 4: Data Quality and Ethical Considerations

Dataset:
NYC Yellow Taxi Trip Records, January-December 2024

Objectives:
1. Independently verify before-and-after data quality.
2. Validate previously saved quality reports.
3. Investigate payment selection bias.
4. Investigate geographical representation bias.
5. Document privacy concerns and mitigation strategies.
"""

from pathlib import Path
from functools import reduce

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType
from pyspark import StorageLevel


# 1. PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CLEANED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned"
    / "yellow_taxi_2024"
)

QUALITY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "quality"
)

OUTPUT_DIR = QUALITY_DIR / "final_assessment"

ZONE_LOOKUP_PATH = RAW_DATA_DIR / "taxi_zone_lookup.csv"

EXPECTED_RAW_COUNT = 41169720
EXPECTED_CLEANED_COUNT = 39647932
EXPECTED_ELIGIBLE_COUNT = 30130709

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. CREATE SPARK SESSION

spark = (
    SparkSession.builder
    .appName("E534_NYC_Taxi_Data_Quality")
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


# 3. LOAD ORIGINAL AND CLEANED DATASETS

raw_files = sorted(
    RAW_DATA_DIR.glob("yellow_tripdata_2024-*.parquet")
)

assert len(raw_files) == 12

monthly_dataframes = [
    spark.read.parquet(file.as_uri())
    for file in raw_files
]

raw_df = reduce(
    lambda left, right: left.unionByName(right),
    monthly_dataframes
)

cleaned_df = spark.read.parquet(
    CLEANED_DATA_PATH.as_uri()
)

original_columns = raw_df.columns

assert len(original_columns) == 19
assert len(cleaned_df.columns) == 31

assert all(
    column in cleaned_df.columns
    for column in original_columns
)

raw_count = raw_df.count()
cleaned_count = cleaned_df.count()

assert raw_count == EXPECTED_RAW_COUNT
assert cleaned_count == EXPECTED_CLEANED_COUNT

removed_count = raw_count - cleaned_count

retention_rate = (
    cleaned_count / raw_count * 100
)

print("\n========== INPUT DATASET VERIFICATION ==========")

print("Original Records:", f"{raw_count:,}")
print("Cleaned Records:", f"{cleaned_count:,}")
print("Removed Records:", f"{removed_count:,}")
print("Retention Rate:", f"{retention_rate:.4f}%")

print("Original Columns:", len(original_columns))
print("Cleaned Columns:", len(cleaned_df.columns))

print("Input Dataset Verification: PASSED")


# 4. INDEPENDENT EXACT DUPLICATE VERIFICATION

# Use the same 19 original columns for both datasets.
# This ensures a consistent duplicate definition.

print("\n========== EXACT DUPLICATE VERIFICATION ==========")

raw_distinct_count = (
    raw_df.select(*original_columns)
    .dropDuplicates()
    .count()
)

cleaned_distinct_count = (
    cleaned_df.select(*original_columns)
    .dropDuplicates()
    .count()
)

raw_duplicates = raw_count - raw_distinct_count

cleaned_duplicates = (
    cleaned_count - cleaned_distinct_count
)

print("Raw Exact Duplicates:", raw_duplicates)

print(
    "Cleaned Exact Duplicates:",
    cleaned_duplicates
)

assert raw_duplicates == 4
assert cleaned_duplicates == 0

print("Duplicate Verification: PASSED")


# 5. INDEPENDENT MISSING-VALUE VERIFICATION

def calculate_missing_values(df, columns):
    """
    Missing values include NULL values and NaN values
    in floating-point columns.
    """

    expressions = []

    for column_name in columns:

        column = F.col(column_name)

        condition = column.isNull()

        data_type = df.schema[column_name].dataType

        if isinstance(
            data_type,
            (DoubleType, FloatType)
        ):
            condition = condition | F.isnan(column)

        expressions.append(
            F.count(
                F.when(condition, 1)
            ).alias(column_name)
        )

    return df.agg(*expressions).first().asDict()


missing_before = calculate_missing_values(
    raw_df,
    original_columns
)

missing_after = calculate_missing_values(
    cleaned_df,
    original_columns
)

missing_rows = []

for column_name in original_columns:

    before = missing_before[column_name]
    after = missing_after[column_name]

    missing_rows.append(
        (
            column_name,
            before,
            round(before / raw_count * 100, 4),
            after,
            round(after / cleaned_count * 100, 4)
        )
    )

missing_comparison_df = spark.createDataFrame(
    missing_rows,
    [
        "column_name",
        "missing_before",
        "missing_pct_before",
        "missing_after",
        "missing_pct_after"
    ]
)

print("\n========== MISSING-VALUE COMPARISON ==========")

missing_comparison_df.show(
    30,
    truncate=False
)


# 6. COMPARE WITH PREVIOUSLY SAVED QUALITY REPORTS

saved_missing_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(
        (QUALITY_DIR / "missing_value_comparison").as_uri()
    )
)

saved_missing = {
    row["column_name"]: row.asDict()
    for row in saved_missing_df.collect()
}

assert saved_missing_df.count() == len(original_columns)

assert set(saved_missing.keys()) == set(original_columns)

for column_name in original_columns:

    saved = saved_missing[column_name]

    assert (
        saved["missing_before"]
        == missing_before[column_name]
    )

    assert (
        saved["missing_after"]
        == missing_after[column_name]
    )

    assert abs(
        saved["missing_pct_before"]
        - round(
            missing_before[column_name]
            / raw_count * 100,
            4
        )
    ) < 0.00001

    assert abs(
        saved["missing_pct_after"]
        - round(
            missing_after[column_name]
            / cleaned_count * 100,
            4
        )
    ) < 0.00001

saved_summary_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(
        (QUALITY_DIR / "quality_summary").as_uri()
    )
)

saved_summary = {
    row["metric"]: row.asDict()
    for row in saved_summary_df.collect()
}

assert saved_summary_df.count() == 2

assert (
    saved_summary["Total records"]["before_cleaning"]
    == raw_count
)

assert (
    saved_summary["Total records"]["after_cleaning"]
    == cleaned_count
)

assert (
    saved_summary["Exact duplicate records"]["before_cleaning"]
    == raw_duplicates
)

assert (
    saved_summary["Exact duplicate records"]["after_cleaning"]
    == cleaned_duplicates
)

print("\n========== SAVED QUALITY REPORT VERIFICATION ==========")

print("Saved Record Counts: PASSED")
print("Saved Duplicate Counts: PASSED")
print("Saved Missing-Value Counts: PASSED")
print("Saved Missing-Value Percentages: PASSED")


# 7. VERIFY SEQUENTIAL CLEANING STAGES

cleaning_stages_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(
        (QUALITY_DIR / "cleaning_stages").as_uri()
    )
    .orderBy("stage")
)

cleaning_stages = cleaning_stages_df.collect()

assert len(cleaning_stages) == 12

remaining_records = raw_count

total_stage_removals = 0

for expected_stage, row in enumerate(
    cleaning_stages,
    start=1
):

    assert row["stage"] == expected_stage

    assert row["records_before"] == remaining_records

    assert row["records_removed"] >= 0

    assert (
        row["records_before"]
        - row["records_removed"]
        == row["records_after"]
    )

    total_stage_removals += row["records_removed"]

    remaining_records = row["records_after"]

assert remaining_records == cleaned_count

assert total_stage_removals == removed_count

assert cleaning_stages[-1]["records_removed"] == 10308

print("\n========== CLEANING STAGE VERIFICATION ==========")

cleaning_stages_df.show(
    20,
    truncate=False
)

print(
    "Total Sequential Removals:",
    f"{total_stage_removals:,}"
)

print("Cleaning Stage Verification: PASSED")


# 8. PREPARE COLUMNS FOR BIAS ANALYSIS

analysis_df = cleaned_df.select(
    "payment_type",
    "tip_amount",
    "tip_percentage",
    "is_tip_eligible",
    "PULocationID",
    "avg_speed_mph"
).persist(StorageLevel.MEMORY_AND_DISK)

assert analysis_df.count() == cleaned_count

eligible_count = analysis_df.filter(
    F.col("is_tip_eligible")
).count()

assert eligible_count == EXPECTED_ELIGIBLE_COUNT

invalid_speed_count = analysis_df.filter(
    F.col("avg_speed_mph").isNull()
    | F.isnan("avg_speed_mph")
    | (F.col("avg_speed_mph") <= 0)
    | (F.col("avg_speed_mph") > 100)
).count()

assert invalid_speed_count == 0


# 9. PAYMENT SELECTION BIAS

# Compare recorded tip behavior across payment types.
# Recorded cash tips are not a reliable measure of
# actual cash tipping behavior.

payment_labels = (
    F.when(F.col("payment_type") == 0, "Flex Fare")
    .when(F.col("payment_type") == 1, "Credit card")
    .when(F.col("payment_type") == 2, "Cash")
    .when(F.col("payment_type") == 3, "No charge")
    .when(F.col("payment_type") == 4, "Dispute")
    .when(F.col("payment_type") == 5, "Unknown")
    .when(F.col("payment_type") == 6, "Voided trip")
    .otherwise("Other or undocumented")
)

payment_bias_df = (
    analysis_df
    .withColumn("payment_label", payment_labels)
    .groupBy("payment_type", "payment_label")
    .agg(
        F.count("*").alias("total_trips"),

        F.count(
            F.when(
                F.col("tip_amount") == 0,
                1
            )
        ).alias("zero_recorded_tip_trips"),

        F.round(
            F.avg("tip_amount"),
            4
        ).alias("avg_recorded_tip_amount"),

        F.count(
            F.when(
                F.col("is_tip_eligible"),
                1
            )
        ).alias("eligible_tip_trips")
    )
    .withColumn(
        "share_of_cleaned_trips",
        F.round(
            F.col("total_trips")
            / F.lit(cleaned_count) * 100,
            4
        )
    )
    .withColumn(
        "zero_recorded_tip_rate",
        F.round(
            F.col("zero_recorded_tip_trips")
            / F.col("total_trips") * 100,
            4
        )
    )
    .orderBy("payment_type")
)

payment_totals = payment_bias_df.agg(
    F.sum("total_trips").alias("total"),
    F.sum("eligible_tip_trips").alias("eligible")
).first()

assert payment_totals["total"] == cleaned_count
assert payment_totals["eligible"] == eligible_count

print("\n========== PAYMENT SELECTION BIAS ==========")

payment_bias_df.show(
    20,
    truncate=False
)

print(
    "Eligible Tipping Population:",
    f"{eligible_count:,}"
)

print(
    "Excluded from Tipping Analysis:",
    f"{cleaned_count - eligible_count:,}"
)

print(
    "Eligible Population Percentage:",
    f"{eligible_count / cleaned_count * 100:.4f}%"
)

print(
    "Mitigation: Restrict tipping analysis to eligible "
    "credit-card records and explicitly report this limitation."
)


# 10. GEOGRAPHICAL REPRESENTATION BIAS

zone_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(ZONE_LOOKUP_PATH.as_uri())
)

assert zone_df.count() == 265

assert (
    zone_df.select("LocationID")
    .distinct()
    .count()
    == 265
)

assert (
    zone_df.filter(
        F.col("LocationID").isNull()
    ).count()
    == 0
)

geographic_df = (
    analysis_df.alias("t")
    .join(
        F.broadcast(zone_df).alias("z"),
        F.col("t.PULocationID") == F.col("z.LocationID"),
        "left"
    )
    .select(
        F.coalesce(
            F.col("z.Borough"),
            F.lit("Unmatched")
        ).alias("borough"),

        F.col("t.is_tip_eligible"),
        F.col("t.tip_percentage")
    )
)

geographic_bias_df = (
    geographic_df
    .groupBy("borough")
    .agg(
        F.count("*").alias("total_trips"),

        F.count(
            F.when(
                F.col("is_tip_eligible"),
                1
            )
        ).alias("eligible_tip_trips"),

        F.round(
            F.avg(
                F.when(
                    F.col("is_tip_eligible"),
                    F.col("tip_percentage")
                )
            ),
            4
        ).alias("avg_tip_percentage")
    )
    .withColumn(
        "share_of_cleaned_trips",
        F.round(
            F.col("total_trips")
            / F.lit(cleaned_count) * 100,
            4
        )
    )
    .withColumn(
        "share_of_eligible_trips",
        F.round(
            F.col("eligible_tip_trips")
            / F.lit(eligible_count) * 100,
            4
        )
    )
    .orderBy(F.desc("total_trips"))
)

geographic_totals = geographic_bias_df.agg(
    F.sum("total_trips").alias("total"),
    F.sum("eligible_tip_trips").alias("eligible")
).first()

assert geographic_totals["total"] == cleaned_count

assert geographic_totals["eligible"] == eligible_count

print("\n========== GEOGRAPHICAL REPRESENTATION BIAS ==========")

geographic_bias_df.show(
    20,
    truncate=False
)

print(
    "Mitigation: Report sample sizes, use minimum "
    "group thresholds, and avoid generalizing "
    "yellow taxi results to all NYC residents."
)


# 11. DOCUMENT ETHICAL CONSIDERATIONS

ethical_rows = [
    (
        "Payment selection bias",
        "Cash tips are not reliably recorded.",
        "Analyze eligible credit-card trips only and "
        "disclose the excluded population."
    ),
    (
        "Geographical representation bias",
        "Yellow taxi trips are unevenly distributed "
        "across pickup locations.",
        "Report group sample sizes and use minimum "
        "observation thresholds."
    ),
    (
        "Data cleaning bias",
        "Outlier removal may exclude legitimate trips.",
        "Document thresholds, sequential removal counts "
        "and sensitivity analysis."
    ),
    (
        "Privacy",
        "Detailed timestamps and locations may reveal "
        "individual travel patterns.",
        "Publish aggregated statistics rather than "
        "individual trip records."
    ),
    (
        "Misinterpretation",
        "Observed associations do not establish causation.",
        "Distinguish descriptive findings from "
        "unverified explanations."
    )
]

ethical_df = spark.createDataFrame(
    ethical_rows,
    [
        "ethical_issue",
        "description",
        "mitigation"
    ]
)

print("\n========== ETHICAL CONSIDERATIONS ==========")

ethical_df.show(
    truncate=False
)


# 12. CREATE FINAL QUALITY SUMMARY

quality_rows = [
    (
        "Total records",
        raw_count,
        cleaned_count
    ),
    (
        "Exact duplicate records",
        raw_duplicates,
        cleaned_duplicates
    )
]

for column_name in original_columns:

    quality_rows.append(
        (
            f"Missing values: {column_name}",
            missing_before[column_name],
            missing_after[column_name]
        )
    )

final_quality_df = spark.createDataFrame(
    quality_rows,
    [
        "metric",
        "before_cleaning",
        "after_cleaning"
    ]
)

print("\n========== FINAL DATA QUALITY SUMMARY ==========")

final_quality_df.show(
    30,
    truncate=False
)


# 13. SAVE AND VERIFY FINAL QUALITY OUTPUTS

verification_rows = []


def save_and_verify(df, name):

    output_path = OUTPUT_DIR / name

    expected_rows = df.count()

    (
        df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .csv(output_path.as_uri())
    )

    saved_rows = (
        spark.read
        .option("header", "true")
        .csv(output_path.as_uri())
        .count()
    )

    assert saved_rows == expected_rows

    verification_rows.append(
        (
            name,
            expected_rows,
            saved_rows,
            "PASSED"
        )
    )

    print("\nSaved Dataset:", name)
    print("Expected Rows:", expected_rows)
    print("Saved Rows:", saved_rows)
    print("Verification: PASSED")


save_and_verify(
    final_quality_df,
    "final_quality_summary"
)

save_and_verify(
    missing_comparison_df,
    "verified_missing_values"
)

save_and_verify(
    cleaning_stages_df,
    "verified_cleaning_stages"
)

save_and_verify(
    payment_bias_df,
    "payment_selection_bias"
)

save_and_verify(
    geographic_bias_df,
    "geographical_representation_bias"
)

save_and_verify(
    ethical_df,
    "ethical_considerations"
)

verification_df = spark.createDataFrame(
    verification_rows,
    [
        "dataset_name",
        "expected_rows",
        "saved_rows",
        "verification_status"
    ]
)

print("\n========== QUALITY OUTPUT VERIFICATION ==========")

verification_df.show(truncate=False)

assert len(verification_rows) == 6

(
    verification_df.coalesce(1)
    .write
    .mode("overwrite")
    .option("header", "true")
    .csv(
        (OUTPUT_DIR / "quality_verification").as_uri()
    )
)


# 14. FINAL EXECUTION SUMMARY

print("\n========== FINAL DATA QUALITY ASSESSMENT ==========")

print("Original Records:", f"{raw_count:,}")
print("Cleaned Records:", f"{cleaned_count:,}")
print("Removed Records:", f"{removed_count:,}")
print("Retention Rate:", f"{retention_rate:.4f}%")

print("Original Exact Duplicates:", raw_duplicates)
print("Final Exact Duplicates:", cleaned_duplicates)

print("Invalid Speed Records:", invalid_speed_count)

print(
    "Eligible Tipping Records:",
    f"{eligible_count:,}"
)

print("Before-and-After Quality Comparison: PASSED")
print("Saved Quality Report Verification: PASSED")
print("Cleaning Stage Verification: PASSED")
print("Payment Selection Bias Analysis: COMPLETE")
print("Geographical Bias Analysis: COMPLETE")
print("Ethical Considerations: DOCUMENTED")
print("Quality Output Verification: PASSED")

print("Raw Dataset Modified: No")
print("Cleaned Dataset Modified: No")

print("Data Quality Assessment: SUCCESS")
print("Ready for Dashboard Development: YES")

analysis_df.unpersist()

spark.stop()

print("Spark session stopped successfully.")
