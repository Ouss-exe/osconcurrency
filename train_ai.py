"""Train and evaluate the Pure-Python Multinomial Naive Bayes AI model.

Usage:
    python train_ai.py

Reads labeled samples from `data/training_data.json`, evaluates an 80/20
stratified holdout split, trains the final model on all samples, and saves the
serialized weights + evaluation metadata to `model/nb_model.json`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ai.nb_classifier import MultinomialNaiveBayes, stratified_split


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "training_data.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "model" / "nb_model.json"


def load_training_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> tuple[list[str], list[str]]:
    """Load `(texts, labels)` from `data/training_data.json`."""
    path = Path(dataset_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    texts: list[str] = []
    labels: list[str] = []

    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        for item in payload["samples"]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            intent = str(item.get("intent", "")).strip()
            if text and intent:
                texts.append(text)
                labels.append(intent)
    elif isinstance(payload, dict) and isinstance(payload.get("intents"), dict):
        for intent, examples in payload["intents"].items():
            for text in examples:
                cleaned = str(text).strip()
                if cleaned:
                    texts.append(cleaned)
                    labels.append(str(intent).strip())
    elif isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            intent = str(item.get("intent", "")).strip()
            if text and intent:
                texts.append(text)
                labels.append(intent)
    else:
        raise ValueError(f"Unsupported training dataset schema in {path}")

    if not texts:
        raise ValueError(f"No training samples found in {path}")
    return texts, labels


def train_and_save_model(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    alpha: float = 1.0,
    test_ratio: float = 0.2,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """Evaluate 80/20 split, train final Naive Bayes model, and save JSON."""
    texts, labels = load_training_dataset(dataset_path)

    # 1. Stratified 80/20 holdout evaluation
    train_x, train_y, test_x, test_y = stratified_split(
        texts, labels, test_ratio=test_ratio, seed=seed
    )
    eval_model = MultinomialNaiveBayes(alpha=alpha)
    eval_model.fit(train_x, train_y)
    train_eval = eval_model.evaluate(train_x, train_y)
    test_eval = eval_model.evaluate(test_x, test_y)

    # 2. Train final model on full dataset
    final_model = MultinomialNaiveBayes(alpha=alpha)
    final_model.fit(texts, labels)
    full_eval = final_model.evaluate(texts, labels)

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata: dict[str, Any] = {
        "dataset_size": len(texts),
        "num_intents": len(final_model.classes),
        "vocab_size": final_model.vocab_size,
        "alpha": float(alpha),
        "split": {
            "train_size": len(train_x),
            "test_size": len(test_x),
            "test_ratio": float(test_ratio),
            "seed": int(seed),
        },
        "train_accuracy": float(train_eval["accuracy"]),
        "test_accuracy": float(test_eval["accuracy"]),
        "full_accuracy": float(full_eval["accuracy"]),
        "trained_at": trained_at,
        "dataset_path": str(Path(dataset_path)),
    }

    final_model.metadata = metadata
    final_model.save(model_path, metadata=metadata)

    if verbose:
        print("=" * 68)
        print("OS Concurrency Visualizer — Multinomial Naive Bayes Training")
        print("=" * 68)
        print(f"Dataset path    : {Path(dataset_path)}")
        print(f"Model saved to  : {Path(model_path)}")
        print(f"Dataset size    : {metadata['dataset_size']} samples")
        print(f"Intents         : {metadata['num_intents']} classes")
        print(f"Vocabulary size : {metadata['vocab_size']} unigram+bigram features")
        print(
            f"80/20 Split     : {len(train_x)} train / {len(test_x)} test "
            f"(seed={seed}, alpha={alpha})"
        )
        print(
            f"Train accuracy  : {train_eval['accuracy'] * 100:.2f}% "
            f"({train_eval['correct']}/{train_eval['total']})"
        )
        print(
            f"Test accuracy   : {test_eval['accuracy'] * 100:.2f}% "
            f"({test_eval['correct']}/{test_eval['total']})"
        )
        print(
            f"Full-fit acc.   : {full_eval['accuracy'] * 100:.2f}% "
            f"({full_eval['correct']}/{full_eval['total']})"
        )
        print("-" * 68)
        print(f"{'Intent':<26} {'Sup':>4} {'Corr':>5} {'Prec':>7} {'Rec':>7} {'F1':>7}")
        print("-" * 68)
        for intent, stats in sorted(test_eval["per_intent"].items()):
            print(
                f"{intent:<26} {stats['support']:>4} {stats['correct']:>5} "
                f"{stats['precision']:>7.2f} {stats['recall']:>7.2f} {stats['f1']:>7.2f}"
            )
        print("=" * 68)

    return {
        **metadata,
        "model_path": str(Path(model_path)),
        "per_intent": test_eval["per_intent"],
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the pure-Python Multinomial Naive Bayes AI."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to labeled training_data.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for trained nb_model.json",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Laplace smoothing parameter (default: 1.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified 80/20 split (default: 42)",
    )
    args = parser.parse_args(argv)

    result = train_and_save_model(
        dataset_path=args.dataset,
        model_path=args.output,
        alpha=args.alpha,
        seed=args.seed,
        verbose=True,
    )
    if result["test_accuracy"] < 0.85:
        print(
            f"WARNING: Holdout test accuracy {result['test_accuracy']:.2%} is below 85%."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
