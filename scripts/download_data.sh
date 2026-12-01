#!/usr/bin/env bash

# Download the original NYC Yellow Taxi datasets.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RAW_DATA_DIR="$PROJECT_ROOT/data/raw"

mkdir -p "$RAW_DATA_DIR"

BASE_URL="https://d37ci6vzurychx.cloudfront.net"

echo "Downloading NYC Yellow Taxi datasets for 2024"

for month in $(seq -w 1 12)
do
    filename="yellow_tripdata_2024-${month}.parquet"

    if [ -s "$RAW_DATA_DIR/$filename" ]; then
        echo "Already exists: $filename"
    else
        wget -O "$RAW_DATA_DIR/$filename.part" \
            "$BASE_URL/trip-data/$filename"

        mv "$RAW_DATA_DIR/$filename.part" \
            "$RAW_DATA_DIR/$filename"
    fi
done

if [ -s "$RAW_DATA_DIR/taxi_zone_lookup.csv" ]; then
    echo "Already exists: taxi_zone_lookup.csv"
else
    wget -O "$RAW_DATA_DIR/taxi_zone_lookup.csv.part" \
        "$BASE_URL/misc/taxi_zone_lookup.csv"

    mv "$RAW_DATA_DIR/taxi_zone_lookup.csv.part" \
        "$RAW_DATA_DIR/taxi_zone_lookup.csv"
fi

echo
echo "Dataset download completed."
echo "Dataset directory: $RAW_DATA_DIR"

ls -lh "$RAW_DATA_DIR"

echo
du -sh "$RAW_DATA_DIR"
