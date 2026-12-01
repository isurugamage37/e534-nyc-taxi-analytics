# NYC Yellow Taxi Trip Analytics

Big Data Analytics and Visualization Using PySpark

## 1. Project Overview

This project implements an end-to-end big data analytics
pipeline using PySpark to investigate NYC Yellow Taxi trip
patterns and passenger tipping behavior.

The project includes:

- Data acquisition and ingestion
- Exploratory data profiling
- Data cleaning and outlier validation
- Feature engineering
- Distributed-style data processing using PySpark
- Aggregated statistical analysis
- Spark SQL analysis
- Data quality and ethical assessment
- Interactive data visualization using Streamlit and Plotly

The implementation was developed and evaluated on a
Jetstream2 Linux virtual machine using Spark local mode
with eight CPU cores.

## 2. Research Question

Do longer NYC Yellow Taxi trips receive higher average
tip percentages than shorter trips, and how does this
relationship vary across pickup locations and times of day?

### Original Prediction

Longer trips were expected to receive higher average tip
percentages because passengers might associate longer trips
with greater driver effort and service.

The analysis focuses on eligible credit-card transactions
because cash tips are not reliably captured in the dataset.

## 3. Dataset

Source: NYC Taxi and Limousine Commission (TLC)

Dataset:
NYC Yellow Taxi Trip Records, January-December 2024

Official source:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

The dataset includes 12 monthly Parquet files and a Taxi
Zone Lookup CSV file.

| Attribute | Value |
|---|---:|
| Monthly datasets | 12 |
| Original records | 41,169,720 |
| Original attributes | 19 |
| Raw dataset size | 660.90 MiB |
| Cleaned records | 39,647,932 |
| Removed records | 1,521,788 |
| Data retention | 96.30% |
| Engineered features | 12 |
| Final attributes | 31 |
| Eligible tipping records | 30,130,709 |

The original raw data files are preserved without modification.

Large raw and cleaned Parquet datasets are excluded from
the GitHub repository. The original datasets can be downloaded
using the provided acquisition script.

## 4. Technology Stack

| Technology | Version or purpose |
|---|---|
| Operating system | Ubuntu 24.04.3 LTS |
| Python | 3.12.3 |
| Java | OpenJDK 21.0.8 |
| PySpark | 4.0.1 |
| Spark execution mode | local[8] |
| Spark driver memory | 16 GB |
| Spark shuffle partitions | 64 |
| Pandas | 3.1.1 |
| Streamlit | 1.67.0 |
| Plotly | 7.2.0 |
| Storage formats | Parquet and CSV |

The experimental VM contained eight virtual CPUs and
approximately 29 GiB of RAM.

## 5. Project Structure

```text
e534-nyc-taxi-analytics/
├── .streamlit/
│   └── config.toml
├── dashboard/
│   ├── app.py
│   ├── test_dashboard.py
│   └── requirements.txt
├── data/
│   ├── raw/
│   │   └── taxi_zone_lookup.csv
│   └── processed/
│       ├── aggregated/
│       ├── sql_results/
│       └── quality/
├── references/
│   ├── dataset_source.txt
│   └── research_question.txt
├── scripts/
│   ├── download_data.sh
│   ├── 00_verify_environment.py
│   ├── 01_data_ingestion.py
│   ├── 02a_data_profiling.py
│   ├── 02b_data_cleaning.py
│   ├── 02b_extra_validation.py
│   ├── 02c_verify_cleaned_data.py
│   ├── 03_data_aggregation.py
│   ├── 04_sql_analysis.py
│   ├── 05_data_quality.py
│   └── queries.sql
├── activate_env.sh
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Environment Setup

A Linux environment with Python 3.12 and Java 21 is
recommended for reproducing the full analytical pipeline.

Install the required system packages:

```bash
sudo apt update

sudo apt install -y \
    openjdk-21-jdk \
    python3 \
    python3-venv \
    wget \
    git
```

Create a Python virtual environment:

```bash
python3 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

Activate the project environment:

```bash
source activate_env.sh
```

For a different Java installation path:

```bash
export E534_JAVA_HOME=/path/to/java-21

source activate_env.sh
```

## 7. Dataset Acquisition

Download the 12 monthly datasets and Taxi Zone Lookup file:

```bash
bash scripts/download_data.sh
```

The datasets are stored in:

```text
data/raw/
```

The acquisition script skips existing nonempty files.

## 8. Pipeline Execution

Run the following commands from the project root.

### Step 1: Verify the Environment

```bash
spark-submit --driver-memory 16g \
    scripts/00_verify_environment.py
```

### Step 2: Data Ingestion

```bash
spark-submit --driver-memory 16g \
    scripts/01_data_ingestion.py
```

### Step 3: Data Profiling

```bash
spark-submit --driver-memory 16g \
    scripts/02a_data_profiling.py
```

### Step 4: Data Cleaning and Feature Engineering

```bash
spark-submit --driver-memory 16g \
    scripts/02b_data_cleaning.py
```

### Step 5: Verify the Final Cleaned Dataset

```bash
spark-submit --driver-memory 16g \
    scripts/02c_verify_cleaned_data.py
```

### Step 6: Data Aggregation

```bash
spark-submit --driver-memory 16g \
    scripts/03_data_aggregation.py
```

### Step 7: Spark SQL Analysis

```bash
spark-submit --driver-memory 16g \
    scripts/04_sql_analysis.py
```

### Step 8: Data Quality and Ethical Assessment

```bash
spark-submit --driver-memory 16g \
    scripts/05_data_quality.py
```

The pipeline uses Spark local mode with eight CPU cores.
The original execution used 16 GB of driver memory.

Systems with fewer available resources may require changes
to the Spark execution configuration.

### Supplementary Outlier Investigation

The script `02b_extra_validation.py` was used during
development to investigate potential outliers in the
intermediate cleaned dataset.

That intermediate dataset contained 39,658,240 records
before the final average-speed filter was applied.

The investigation motivated the introduction of a
100 mph maximum average-speed threshold.

This supplementary script is not part of the final
execution sequence because it expects the intermediate
dataset rather than the final cleaned dataset.

Reproducing the original sensitivity experiment requires
regenerating the intermediate dataset without the final
speed filter.

## 9. Data Cleaning

The cleaning process removes:

- Exact duplicate records
- Records with missing trip timestamps
- Records with pickup dates outside 2024
- Trips with nonpositive durations
- Trips with durations exceeding 120 minutes
- Trips with invalid or nonpositive distances
- Trips exceeding 50 miles
- Trips with invalid or nonpositive fares
- Trips with fares exceeding $500
- Records with invalid or nonpositive total amounts
- Records with invalid or negative tip amounts
- Trips with invalid average speeds or speeds above 100 mph

These thresholds are analytical decisions informed by data
profiling and supplementary outlier investigation. They are
not presented as official TLC validation rules.

Missing values in nonessential attributes are retained
rather than unnecessarily removing otherwise usable records.

The final cleaned dataset is stored in:

```text
data/processed/cleaned/yellow_taxi_2024/
```

## 10. Feature Engineering

The following 12 features are generated:

1. trip_duration_minutes
2. pickup_year
3. pickup_month
4. pickup_hour
5. pickup_day_of_week
6. day_type
7. distance_category
8. time_of_day
9. avg_speed_mph
10. pre_tip_amount
11. tip_percentage
12. is_tip_eligible

### Distance Categories

| Category | Distance |
|---|---|
| Short | Less than 2 miles |
| Medium | 2 to less than 5 miles |
| Long | 5 to less than 10 miles |
| Very Long | 10 to 50 miles |

### Time-of-Day Categories

| Category | Pickup hour |
|---|---|
| Night | 00:00-05:59 |
| Morning | 06:00-11:59 |
| Afternoon | 12:00-17:59 |
| Evening | 18:00-23:59 |

### Tip Percentage

Tip percentage is calculated as:

```text
Pre-tip amount = Total amount - Tip amount

Tip percentage = (Tip amount / Pre-tip amount) * 100
```

The primary tipping analysis includes credit-card
transactions with a positive pre-tip amount and a tip
percentage between 0% and 100%, inclusive.

Zero-tip credit-card transactions are retained.

## 11. Data Aggregation

Eight aggregated datasets are generated:

1. Overall trip statistics
2. Monthly trip statistics
3. Distance category statistics
4. Time-of-day statistics
5. Hourly trip statistics
6. Weekday and weekend statistics
7. Distance and time-of-day statistics
8. Pickup location statistics

The aggregation pipeline calculates metrics including
trip counts, average distances, average durations,
average fares, average tip amounts, average tip
percentages, zero-tip rates and high-tip rates.

Aggregated results are saved as CSV files and read back
to verify their row counts and trip totals.

## 12. Spark SQL Analysis

Five analytical queries investigate the research question.

| Query | SQL concepts |
|---|---|
| Query 1 | WHERE with multiple conditions and ORDER BY |
| Query 2 | GROUP BY, aggregate functions and HAVING |
| Query 3 | CASE WHEN inside aggregate functions |
| Query 4 | JOIN and join integrity verification |
| Query 5 | Window function with PARTITION BY and ORDER BY |

The SQL queries are available in:

```text
scripts/queries.sql
```

The analytical results are stored in:

```text
data/processed/sql_results/
```

The geographic join was verified to ensure that it did not
introduce unintended duplicate trip records.

## 13. Main Findings

### Overall Results

| Metric | Result |
|---|---:|
| Cleaned trip records | 39,647,932 |
| Eligible tipping records | 30,130,709 |
| Average trip distance | 3.41 miles |
| Average trip duration | 16.86 minutes |
| Average eligible tip amount | $4.33 |
| Average eligible tip percentage | 17.52% |

### Trip Distance and Tipping

| Distance category | Average tip amount | Average tip percentage |
|---|---:|---:|
| Short | $2.71 | 18.01% |
| Medium | $4.20 | 17.34% |
| Long | $7.35 | 16.48% |
| Very Long | $12.37 | 16.00% |

Longer trips received higher absolute tip amounts but
lower average tip percentages.

The average tip percentage decreased by approximately
2 percentage points between the Short and Very Long
distance categories.

The decreasing relationship was also observed across
all four time-of-day categories.

Therefore, the original prediction was challenged by
the observed results.

### Additional Findings

- October recorded the highest cleaned trip count.
- August recorded the lowest cleaned trip count.
- Afternoon had the highest average eligible tip percentage
  among the four time-of-day categories.
- Manhattan accounted for approximately 89.39% of the
  eligible tipping records.
- Geographic comparisons require caution because trip
  volumes and representation differ across boroughs.

These findings describe observed associations and do not
establish causal relationships.

## 14. Data Quality and Ethical Considerations

### Data Quality

| Metric | Before cleaning | After cleaning |
|---|---:|---:|
| Total records | 41,169,720 | 39,647,932 |
| Exact duplicate records | 4 | 0 |
| Missing passenger_count | 4,091,232 | 3,691,141 |
| Missing RatecodeID | 4,091,232 | 3,691,141 |

Missing values are measured consistently across the
original attributes before and after cleaning.

### Payment Selection Bias

Cash tips are not reliably recorded in the TLC dataset.
The primary tipping analysis therefore uses eligible
credit-card transactions.

The results should not be generalized to all passengers
or payment methods.

### Geographical Representation Bias

Trip records are concentrated in Manhattan.

Geographic comparisons include sample sizes and use
minimum group-size thresholds where appropriate.

### Cleaning Bias

Outlier thresholds may exclude some legitimate trips.

Cleaning decisions are documented, and supplementary
sensitivity analysis was used to assess the impact of
the average-speed threshold.

### Privacy

The public dashboard uses aggregated analytical outputs
rather than individual trip records.

Raw and cleaned individual-trip datasets are excluded
from the GitHub repository.

### Interpretation

The analysis identifies associations rather than
causal relationships.

## 15. Interactive Dashboard

The dashboard contains five pages:

1. Overview
2. Trip Patterns
3. Tipping Analysis
4. Geographic Analysis
5. Data Quality & Ethics

It includes interactive Plotly visualizations, filtering
controls, analytical summaries and verification results.

The dashboard reads the processed CSV outputs and does
not require a running Spark session.

### Run the Dashboard Locally

Install dashboard dependencies if necessary:

```bash
python -m pip install -r dashboard/requirements.txt
```

Start the application:

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

### Dashboard Testing

```bash
python dashboard/test_dashboard.py
```

All five dashboard pages passed automated testing in
the original development environment.

### Public Dashboard

The interactive dashboard is deployed on Streamlit Community Cloud.

**Live Dashboard:**

https://e534-nyc-taxi-analytics.streamlit.app

The dashboard uses precomputed analytical CSV files and does
not require a running Spark session or Jetstream2 instance.

## 16. References

NYC Taxi and Limousine Commission:

https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Apache Spark Documentation:

https://spark.apache.org/docs/latest/

PySpark Documentation:

https://spark.apache.org/docs/latest/api/python/

Streamlit Documentation:

https://docs.streamlit.io/

Plotly Python Documentation:

https://plotly.com/python/

