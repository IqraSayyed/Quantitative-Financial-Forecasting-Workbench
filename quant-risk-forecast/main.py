"""
Entry point for the Quant Risk Forecast ETL Pipeline.

Usage::

    python main.py
"""

import sys
import os

# Ensure the project root is on sys.path so package imports work
# regardless of the working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from etl.pipeline import run_pipeline


def main() -> None:
    """Run the ETL pipeline."""
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        print(f"\nPipeline failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
