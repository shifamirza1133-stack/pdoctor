"""Train all models and regenerate charts + metrics.

    python train.py                      # train on data/Sleep_health_and_lifestyle_dataset.csv
    python train.py --keep-duplicates    # reproduce the paper's setup (no de-duplication)
    python train.py --fast               # quick smoke-test run
"""
import argparse

from ml.pipeline import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="smaller genetic-algorithm budget and fewer CV repeats")
    ap.add_argument("--keep-duplicates", action="store_true", help="do not drop duplicate rows")
    ap.add_argument("--data", help="path to a CSV with the Kaggle schema")
    a = ap.parse_args()
    print("Training Pdoctor models ...")
    train(fast=a.fast, keep_duplicates=a.keep_duplicates, data_path=a.data)
