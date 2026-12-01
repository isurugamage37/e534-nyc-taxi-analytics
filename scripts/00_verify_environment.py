
"""
Script: 00_verify_environment.py

Purpose:
    1. Verify the Python and PySpark environment.
    2. Initialize a Spark session.
    3. Create a sample DataFrame.
    4. Perform basic DataFrame operations.
    5. Verify successful Spark execution.
"""

import os
import sys
import platform
import pyspark

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# 1. Display environment information

print("\n========== ENVIRONMENT INFORMATION ==========")

print("Operating System:", platform.platform())
print("Python Version:", platform.python_version())
print("Python Executable:", sys.executable)
print("PySpark Version:", pyspark.__version__)
print("Available CPUs:", os.cpu_count())
print("JAVA_HOME:", os.environ.get("JAVA_HOME"))


# 2. Initialize Spark session

spark = (
    SparkSession.builder
    .appName("E534_Mini_Project_Environment_Verification")
    .master("local[8]")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# 3. Display Spark configuration

print("\n========== SPARK CONFIGURATION ==========")

print("Spark Version:", spark.version)
print("Application Name:", spark.sparkContext.appName)
print("Execution Mode:", spark.sparkContext.master)

print(
    "Default Parallelism:",
    spark.sparkContext.defaultParallelism
)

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
    "Adaptive Query Execution:",
    spark.conf.get("spark.sql.adaptive.enabled")
)

print(
    "Session Time Zone:",
    spark.conf.get("spark.sql.session.timeZone")
)


# 4. Create a sample DataFrame

# Synthetic taxi records for environment verification
sample_data = [
    (1, "Manhattan", 2.5, 15.0),
    (2, "Queens", 5.0, 25.0),
    (3, "Manhattan", 3.5, 20.0),
    (4, "Brooklyn", 4.0, 22.0),
    (5, "Queens", 6.0, 30.0)
]

columns = [
    "trip_id",
    "borough",
    "trip_distance",
    "fare_amount"
]

df = spark.createDataFrame(sample_data, columns)

print("\n========== SAMPLE DATAFRAME ==========")

df.show(truncate=False)


# 5. Display DataFrame schema

print("\n========== DATAFRAME SCHEMA ==========")

df.printSchema()


# 6. Verify row count

print("\n========== ROW COUNT ==========")

row_count = df.count()

print("Total Rows:", row_count)

assert row_count == 5, "Unexpected row count"


# 7. Perform a basic aggregation

print("\n========== AGGREGATION BY BOROUGH ==========")

summary = (
    df.groupBy("borough")
    .agg(
        F.count("*").alias("total_trips"),
        F.round(
            F.avg("trip_distance"), 2
        ).alias("avg_distance"),
        F.round(
            F.sum("fare_amount"), 2
        ).alias("total_fare")
    )
    .orderBy("borough")
)

summary.show(truncate=False)

# Verify aggregation results
assert summary.count() == 3, "Unexpected borough count"

total_trips = summary.agg(
    F.sum("total_trips")
).first()[0]

assert total_trips == 5, "Unexpected aggregated trip count"


# 8. Display verification result

print("\n========== VERIFICATION RESULT ==========")

print("PySpark environment verification: SUCCESS")


# 9. Stop the Spark session

spark.stop()

print("Spark session stopped successfully.")
