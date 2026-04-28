"""End-to-end pipeline runner.

Reads the CONSTRAINT splits, applies preprocessing, fits TF-IDF on the
training set, trains seven classifiers, evaluates each on the validation set,
runs the hard-vote ensemble on validation and test, and writes outputs to
the results directory.

Usage
-----

    python -m nltk.downloader stopwords
    python run.py --data-dir data --output-dir results

Optionally override default filenames with `--train-file`, `--val-file`,
`--test-file`. See `python run.py --help` for the full list.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.ensemble import hard_vote
from src.evaluate import (
    ModelMetrics,
    evaluate_predictions,
    full_classification_report,
)
from src.features import fit_features
from src.models import build_models
from src.preprocessing import clean_series


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reproduce the CONSTRAINT misinformation ensemble pipeline."
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--train-file", type=str, default="Constraint_English_Train.csv")
    p.add_argument("--val-file", type=str, default="Constraint_English_Val.csv")
    p.add_argument("--test-file", type=str, default="Constraint_English_Test.csv")
    p.add_argument("--text-column", type=str, default="tweet")
    p.add_argument("--label-column", type=str, default="label")
    return p.parse_args()


def load_split(path: Path, text_col: str, label_col: str | None) -> pd.DataFrame:
    """Load one CSV split and return it with cleaned text in `clean_text`."""
    if not path.exists():
        raise FileNotFoundError(
            f"Expected dataset file not found: {path}. "
            "See data/README.md for instructions on obtaining CONSTRAINT."
        )
    df = pd.read_csv(path)
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found in {path}.")
    if label_col is not None and label_col not in df.columns:
        raise KeyError(f"Column '{label_col}' not found in {path}.")
    df = df.copy()
    df["clean_text"] = clean_series(df[text_col])
    return df


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and cleaning data...")
    train_df = load_split(args.data_dir / args.train_file, args.text_column, args.label_column)
    val_df = load_split(args.data_dir / args.val_file, args.text_column, args.label_column)
    test_df = load_split(args.data_dir / args.test_file, args.text_column, label_col=None)

    print(f"      train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    print("[2/6] Fitting TF-IDF on training split...")
    feats = fit_features(train_df["clean_text"])
    X_train = feats.transform(train_df["clean_text"])
    X_val = feats.transform(val_df["clean_text"])
    X_test = feats.transform(test_df["clean_text"])

    print("[3/6] Encoding labels...")
    le = LabelEncoder()
    y_train = le.fit_transform(train_df[args.label_column])
    y_val = le.transform(val_df[args.label_column])

    print(f"      label classes: {list(le.classes_)}")

    print("[4/6] Training and evaluating individual classifiers on validation split...")
    fitted_models = []
    per_model_metrics: list[ModelMetrics] = []
    full_reports: list[str] = []

    for name, model in build_models():
        print(f"      - {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        # ROC-AUC needs class scores, available via predict_proba where supported.
        y_score = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_val)
            if proba.shape[1] == 2:
                y_score = proba[:, 1]

        metrics = evaluate_predictions(name, y_val, y_pred, y_score=y_score)
        per_model_metrics.append(metrics)

        report = full_classification_report(y_val, y_pred, target_names=list(le.classes_))
        full_reports.append(f"=== {name} ===\n{report}\n")

        fitted_models.append((name, model))

    print("[5/6] Running hard-vote ensemble on validation split...")
    ensemble_val_pred = hard_vote(fitted_models, X_val)
    ensemble_metrics = evaluate_predictions(
        "Ensemble (hard vote)", y_val, ensemble_val_pred, y_score=None
    )

    print("[6/6] Writing outputs...")
    pd.DataFrame([m.to_row() for m in per_model_metrics]).to_csv(
        args.output_dir / "per_model_metrics.csv", index=False
    )
    pd.DataFrame([ensemble_metrics.to_row()]).to_csv(
        args.output_dir / "ensemble_metrics.csv", index=False
    )
    with open(args.output_dir / "per_model_classification_reports.txt", "w") as f:
        f.write("\n".join(full_reports))

    # Test-set ensemble predictions
    ensemble_test_pred = hard_vote(fitted_models, X_test)
    test_out = test_df.copy()
    test_out["ensemble_predictions"] = le.inverse_transform(ensemble_test_pred)
    test_out.drop(columns=["clean_text"]).to_csv(
        args.output_dir / "test_with_ensemble_predictions.csv", index=False
    )

    print("Done.")
    print(f"  Per-model metrics  -> {args.output_dir / 'per_model_metrics.csv'}")
    print(f"  Ensemble metrics   -> {args.output_dir / 'ensemble_metrics.csv'}")
    print(f"  Reports            -> {args.output_dir / 'per_model_classification_reports.txt'}")
    print(f"  Test predictions   -> {args.output_dir / 'test_with_ensemble_predictions.csv'}")


if __name__ == "__main__":
    main()
