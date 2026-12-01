#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT_ROOT"

export JAVA_HOME="${E534_JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"

export PATH="$JAVA_HOME/bin:$PATH"

if [ ! -d "$JAVA_HOME" ]; then
    echo "Error: Java installation not found at $JAVA_HOME"
    return 1
fi

if [ ! -f ".venv/bin/activate" ]; then
    echo "Error: Python virtual environment not found."
    echo "Create it using: python3 -m venv .venv"
    return 1
fi

source .venv/bin/activate

export PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export PYSPARK_DRIVER_PYTHON="$VIRTUAL_ENV/bin/python"

echo "=========================================="
echo "Project Environment Activated"
echo "=========================================="
echo "Project Directory: $(pwd)"
echo "JAVA_HOME: $JAVA_HOME"

python --version
java -version

python -c "import pyspark; print('PySpark Version:', pyspark.__version__)"
