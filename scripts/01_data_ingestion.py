
"""
Script: 01_data_ingestion.py

Purpose:
    1. Initialize a Spark session.
    2. Configure Spark to use the local filesystem.
    3. Load all 12 monthly NYC Yellow Taxi Parquet files.
    4. Inspect and compare monthly dataset schemas.
    5. Combine the monthly datasets.
    6. Display schema, row counts and sample records.
    7. Inspect numerical attributes and timestamp ranges.
    8. Load and validate the Taxi Zone Lookup dataset.

The original raw data files remain unchanged.
"""

from pathlib import Path
from functools import reduce

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# 1. Define project paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

ZONE_LOOKUP_FILE = RAW_DATA_DIR / "taxi_zone_lookup.csv"


# 2. Initialize Spark session

spark = (
    SparkSession.builder
    .appName("E534_NYC_Taxi_Data_Ingestion")
    .master("local[8]")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n========== SPARK SESSION ==========")

print("Spark Version:", spark.version)
print("Execution Mode:", spark.sparkContext.master)
print("Project Directory:", PROJECT_ROOT)
print("Raw Data Directory:", RAW_DATA_DIR)

print(
    "Driver Memory:",
    spark.sparkContext.getConf().get(
        "spark.driver.memory",
        "Not explicitly configured"
    )
)

print(
    "Shuffle Partitions:",
    spark.conf.get("spark.sql.shuffle.partitions")
)

print(
    "Session Time Zone:",
    spark.conf.get("spark.sql.session.timeZone")
)


# 3. Verify local filesystem configuration

print("\n========== FILESYSTEM VERIFICATION ==========")

hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()

default_fs = hadoop_conf.get("fs.defaultFS")

print("Default Filesystem:", default_fs)

assert default_fs == "file:///", (
    "Spark is not configured to use the local filesystem"
)

print("Local Filesystem Verification: PASSED")


# 4. Identify all monthly Parquet files

parquet_files = [
    RAW_DATA_DIR / f"yellow_tripdata_2024-{month:02d}.parquet"
    for month in range(1, 13)
]

print("\n========== RAW DATA FILES ==========")

for file_path in parquet_files:

    # Verify that the local file exists
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    # Calculate file size in MiB
    file_size_mb = file_path.stat().st_size / (1024 ** 2)

    print(
        f"{file_path.name}: "
        f"{file_size_mb:.2f} MiB"
    )

print("Total Parquet Files:", len(parquet_files))

total_size_mb = sum(
    file_path.stat().st_size
    for file_path in parquet_files
) / (1024 ** 2)

print(f"Total Parquet Size: {total_size_mb:.2f} MiB")


# 5. Read and inspect each monthly dataset

monthly_dataframes = []
monthly_statistics = []

reference_schema = None

print("\n========== MONTHLY DATA INSPECTION ==========")

for month, file_path in enumerate(parquet_files, start=1):

    # Explicitly read from the local filesystem
    monthly_df = spark.read.parquet(file_path.as_uri())

    # Store the January schema as the reference
    if reference_schema is None:
        reference_schema = monthly_df.schema

    # Compare each monthly schema with January
    schema_matches = monthly_df.schema == reference_schema

    # Count records in the monthly dataset
    monthly_count = monthly_df.count()

    print(f"\nMonth: 2024-{month:02d}")
    print("File:", file_path.name)
    print("Rows:", f"{monthly_count:,}")
    print("Columns:", len(monthly_df.columns))
    print("Schema matches January:", schema_matches)

    # Display schema differences if detected
    if not schema_matches:

        print("Schema differences detected.")

        monthly_df.printSchema()

        reference_types = {
            field.name: field.dataType.simpleString()
            for field in reference_schema.fields
        }

        current_types = {
            field.name: field.dataType.simpleString()
            for field in monthly_df.schema.fields
        }

        all_columns = sorted(
            set(reference_types) | set(current_types)
        )

        for column in all_columns:

            reference_type = reference_types.get(
                column, "MISSING"
            )

            current_type = current_types.get(
                column, "MISSING"
            )

            if reference_type != current_type:
                print(
                    f"Column: {column} | "
                    f"January: {reference_type} | "
                    f"Current: {current_type}"
                )

    # Store monthly statistics
    monthly_statistics.append(
        (
            f"2024-{month:02d}",
            monthly_count,
            len(monthly_df.columns),
            schema_matches
        )
    )

    # Store monthly DataFrame
    monthly_dataframes.append(monthly_df)


# 6. Display monthly ingestion statistics

statistics_df = spark.createDataFrame(
    monthly_statistics,
    [
        "month",
        "record_count",
        "column_count",
        "schema_matches_january"
    ]
)

print("\n========== MONTHLY INGESTION SUMMARY ==========")

statistics_df.orderBy("month").show(
    12,
    truncate=False
)


# 7. Combine all monthly DataFrames

# unionByName aligns columns using column names
# rather than relying on column positions.
#
# Missing columns are filled with NULL values.
# Incompatible data types may require normalization.

taxi_df = reduce(
    lambda left, right: left.unionByName(
        right,
        allowMissingColumns=True
    ),
    monthly_dataframes
)

print("\n========== COMBINED TAXI DATASET ==========")

total_records = taxi_df.count()

print("Total Records:", f"{total_records:,}")
print("Total Columns:", len(taxi_df.columns))

# Calculate expected total using monthly counts
expected_records = sum(
    row[1] for row in monthly_statistics
)

print("Expected Records:", f"{expected_records:,}")

# Verify that no records were lost during combination
assert total_records == expected_records, (
    "Combined row count does not match monthly counts"
)

print("Combined Row Count Verification: PASSED")


# 8. Display the combined dataset schema

print("\n========== TAXI DATASET SCHEMA ==========")

taxi_df.printSchema()


# 9. Display column names and data types

print("\n========== COLUMN NAMES AND DATA TYPES ==========")

for column_name, data_type in taxi_df.dtypes:

    print(f"{column_name}: {data_type}")


# 10. Display sample records

print("\n========== SAMPLE TAXI RECORDS ==========")

taxi_df.show(
    5,
    truncate=False
)

# Display selected attributes for easier interpretation

print("\n========== SELECTED SAMPLE ATTRIBUTES ==========")

taxi_df.select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "total_amount"
).show(
    10,
    truncate=False
)


# 11. Inspect numerical attributes

print("\n========== NUMERICAL SUMMARY ==========")

taxi_df.select(
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "total_amount"
).describe().show(
    truncate=False
)


# 12. Inspect pickup timestamp range

print("\n========== PICKUP TIMESTAMP RANGE ==========")

taxi_df.agg(
    F.min(
        "tpep_pickup_datetime"
    ).alias("earliest_pickup"),

    F.max(
        "tpep_pickup_datetime"
    ).alias("latest_pickup")
).show(
    truncate=False
)


# 13. Load the Taxi Zone Lookup table

print("\n========== TAXI ZONE LOOKUP DATASET ==========")

if not ZONE_LOOKUP_FILE.is_file():
    raise FileNotFoundError(ZONE_LOOKUP_FILE)

# Explicitly read the CSV from the local filesystem

zones_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(ZONE_LOOKUP_FILE.as_uri())
)

zone_count = zones_df.count()

print("Taxi Zone Records:", zone_count)
print("Taxi Zone Columns:", len(zones_df.columns))

print("\nTaxi Zone Schema:")

zones_df.printSchema()

print("\nSample Taxi Zones:")

zones_df.show(
    10,
    truncate=False
)


# 14. Verify Taxi Zone lookup keys

print("\n========== TAXI ZONE KEY VERIFICATION ==========")

unique_zone_ids = zones_df.select(
    "LocationID"
).distinct().count()

null_zone_ids = zones_df.filter(
    F.col("LocationID").isNull()
).count()

print("Total Zone Records:", zone_count)
print("Unique Location IDs:", unique_zone_ids)
print("Missing Location IDs:", null_zone_ids)

assert zone_count == unique_zone_ids, (
    "Duplicate LocationID values detected"
)

assert null_zone_ids == 0, (
    "Missing LocationID values detected"
)

print("Taxi Zone Key Verification: PASSED")


# 15. Display final ingestion summary

print("\n========== FINAL INGESTION SUMMARY ==========")

print("Dataset: NYC Yellow Taxi Trip Records")
print("Dataset File Period: January - December 2024")
print("Default Filesystem:", default_fs)
print("Monthly Parquet Files:", len(parquet_files))
print(f"Total Parquet Size: {total_size_mb:.2f} MiB")
print("Total Taxi Records:", f"{total_records:,}")
print("Total Taxi Columns:", len(taxi_df.columns))
print("Taxi Zone Records:", zone_count)

print("Data Ingestion: SUCCESS")
print("Raw Data Files: Unchanged")


# 16. Stop Spark session

spark.stop()

print("Spark session stopped successfully.")
