"""Pure-Python Multinomial Naive Bayes intent classifier (zero external ML libs).

Implements:
- Unigram + bigram tokenization with light PID/number normalization
- Laplace-smoothed Multinomial Naive Bayes (`alpha = 1.0`) in log-space
- Log-sum-exp softmax confidence scoring across all intents
- Top contributing token attribution for explainability
- Stratified 80/20 train/test split & per-intent evaluation metrics
- JSON serialization/deserialization (`model/nb_model.json`)
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_PID_TOKEN_RE = re.compile(r"^[pc][1-6]$")
_FULL_PID_PHRASE_RE = re.compile(r"\b(?:producer|consumer)\s*#?\s*[1-6]\b")

_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "with",
        "by",
        "at",
        "from",
        "please",
        "me",
        "my",
        "i",
        "you",
        "your",
        "we",
        "our",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "about",
        "as",
        "or",
        "very",
        "just",
        "really",
        "actually",
        "basically",
        "tell",
        "give",
        "what",
        "is",
        "are",
        "am",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "can",
        "could",
        "would",
        "should",
        "will",
    }
)

_KEEP_FINAL_S: frozenset[str] = frozenset(
    {
        "mutex",
        "process",
        "status",
        "focus",
        "canvas",
        "cs",
        "tas",
        "cas",
        "os",
        "is",
        "this",
        "has",
        "was",
        "does",
        "yes",
        "less",
        "loss",
        "class",
        "across",
        "always",
        "sometimes",
        "progress",
        "bus",
        "plus",
        "vs",
    }
)


def _normalize_word(tok: str) -> str:
    """Normalize PIDs, multi-digit numbers, and simple English plurals."""
    if _PID_TOKEN_RE.match(tok):
        return "__pid__"
    if tok.isdigit() and tok not in {"0", "1"}:
        return "__num__"
    if tok in _KEEP_FINAL_S or len(tok) <= 3:
        return tok
    if tok.endswith("sses"):
        return tok[:-2]
    if tok == "mutexes":
        return "mutex"
    if tok == "processes":
        return "process"
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("s") and not tok.endswith("ss") and not tok.endswith("us"):
        return tok[:-1]
    return tok


def tokenize_features(text: str) -> list[str]:
    """Extract unigram and bigram features using only Python stdlib regexes.

    Filters non-informative filler articles, normalizes specific thread IDs
    (`P1`..`P6`, `C1`..`C6`) to `__pid__` and numbers >= 2 to `__num__`,
    and emits both unigrams and consecutive bigrams.
    """
    lowered = (text or "").lower().strip()
    if not lowered:
        return []
    lowered = _FULL_PID_PHRASE_RE.sub(" __pid__ ", lowered)

    raw_tokens = _TOKEN_RE.findall(lowered)
    if not raw_tokens:
        return []

    normalized: list[str] = []
    for tok in raw_tokens:
        if tok in _FILLER_WORDS:
            continue
        normalized.append(_normalize_word(tok))

    if not normalized:
        return []

    features: list[str] = list(normalized)
    for i in range(len(normalized) - 1):
        features.append(f"{normalized[i]} {normalized[i + 1]}")
    return features


@dataclass(frozen=True)
class PredictionResult:
    """Output of `MultinomialNaiveBayes.predict()`."""

    intent: str
    confidence: float
    probabilities: dict[str, float]
    top_tokens: list[tuple[str, float]]


def stratified_split(
    texts: Sequence[str],
    labels: Sequence[str],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split `(texts, labels)` into stratified train/test subsets."""
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same length")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be strictly between 0 and 1")

    by_label: dict[str, list[str]] = defaultdict(list)
    for text, label in zip(texts, labels):
        by_label[label].append(text)

    rng = random.Random(seed)
    train_texts: list[str] = []
    train_labels: list[str] = []
    test_texts: list[str] = []
    test_labels: list[str] = []

    for label in sorted(by_label):
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        n_test = max(1, int(round(len(bucket) * test_ratio))) if len(bucket) > 1 else 0
        if len(bucket) > 1 and n_test >= len(bucket):
            n_test = len(bucket) - 1
        test_items = bucket[:n_test]
        train_items = bucket[n_test:]
        for item in train_items:
            train_texts.append(item)
            train_labels.append(label)
        for item in test_items:
            test_texts.append(item)
            test_labels.append(label)

    return train_texts, train_labels, test_texts, test_labels


class MultinomialNaiveBayes:
    """Pure-Python Multinomial Naive Bayes text classifier with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError("Laplace smoothing alpha must be > 0")
        self.alpha: float = float(alpha)
        self.classes: list[str] = []
        self.vocab: set[str] = set()
        self.class_doc_counts: dict[str, int] = {}
        self.class_token_counts: dict[str, dict[str, int]] = {}
        self.class_total_tokens: dict[str, int] = {}
        self.log_priors: dict[str, float] = {}
        self.log_likelihoods: dict[str, dict[str, float]] = {}
        self.unk_log_likelihood: dict[str, float] = {}
        self.metadata: dict[str, Any] = {}
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "MultinomialNaiveBayes":
        """Train class priors and Laplace-smoothed word probabilities."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("Cannot train MultinomialNaiveBayes on an empty dataset")

        doc_counts: Counter[str] = Counter()
        raw_token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        global_feat_counts: Counter[str] = Counter()

        for text, label in zip(texts, labels):
            doc_counts[label] += 1
            feats = tokenize_features(text)
            for feat in feats:
                raw_token_counts[label][feat] += 1
                global_feat_counts[feat] += 1

        # Keep all unigrams plus bigrams that occur at least twice in training
        # so single-occurrence bigram noise does not dilute Laplace smoothing.
        vocab: set[str] = {
            feat
            for feat, cnt in global_feat_counts.items()
            if " " not in feat or cnt >= 2
        }

        token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        total_tokens: Counter[str] = Counter()
        for label, counts in raw_token_counts.items():
            for feat, cnt in counts.items():
                if feat in vocab:
                    token_counts[label][feat] += cnt
                    total_tokens[label] += cnt

        self.classes = sorted(doc_counts.keys())
        self.vocab = vocab
        self.class_doc_counts = {c: doc_counts[c] for c in self.classes}
        self.class_token_counts = {c: dict(token_counts[c]) for c in self.classes}
        self.class_total_tokens = {c: total_tokens[c] for c in self.classes}

        n_docs = float(len(texts))
        v_size = float(len(vocab) or 1)

        self.log_priors = {}
        self.log_likelihoods = {}
        self.unk_log_likelihood = {}

        for c in self.classes:
            self.log_priors[c] = math.log(self.class_doc_counts[c] / n_docs)
            denom = self.class_total_tokens[c] + self.alpha * v_size
            self.unk_log_likelihood[c] = math.log(self.alpha / denom)
            c_counts = self.class_token_counts[c]
            self.log_likelihoods[c] = {
                tok: math.log((cnt + self.alpha) / denom)
                for tok, cnt in c_counts.items()
            }

        self._is_fitted = True
        return self

    def predict(self, text: str, top_k_tokens: int = 5) -> PredictionResult:
        """Predict intent, calibrated softmax probabilities, and top contributing tokens."""
        if not self._is_fitted or not self.classes:
            raise RuntimeError("Classifier must be fitted before calling predict()")

        feats = tokenize_features(text)
        feat_counts = Counter(feats)

        log_posteriors: dict[str, float] = {}
        for c in self.classes:
            score = self.log_priors[c]
            c_ll = self.log_likelihoods[c]
            unk_ll = self.unk_log_likelihood[c]
            for feat, count in feat_counts.items():
                if feat in self.vocab:
                    score += count * c_ll.get(feat, unk_ll)
            log_posteriors[c] = score

        max_lp = max(log_posteriors.values())
        exps = {c: math.exp(lp - max_lp) for c, lp in log_posteriors.items()}
        exp_sum = sum(exps.values()) or 1.0
        probs = {c: exps[c] / exp_sum for c in self.classes}

        best_intent = max(self.classes, key=lambda c: (probs[c], -self.classes.index(c)))
        confidence = float(probs[best_intent])

        # Compute token contributions: log P(tok | best) - avg_{other} log P(tok | other)
        top_tokens: list[tuple[str, float]] = []
        others = [c for c in self.classes if c != best_intent]
        if others:
            best_ll_map = self.log_likelihoods[best_intent]
            best_unk = self.unk_log_likelihood[best_intent]
            scored_tokens: list[tuple[str, float]] = []
            for feat, count in feat_counts.items():
                if feat not in self.vocab:
                    continue
                ll_best = best_ll_map.get(feat, best_unk)
                ll_other_avg = sum(
                    self.log_likelihoods[o].get(feat, self.unk_log_likelihood[o])
                    for o in others
                ) / len(others)
                contrib = count * (ll_best - ll_other_avg)
                if contrib > 0.0:
                    scored_tokens.append((feat, round(contrib, 4)))
            scored_tokens.sort(key=lambda item: item[1], reverse=True)
            top_tokens = scored_tokens[: max(1, top_k_tokens)]

        return PredictionResult(
            intent=best_intent,
            confidence=round(confidence, 6),
            probabilities={c: round(probs[c], 6) for c in self.classes},
            top_tokens=top_tokens,
        )

    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> dict[str, Any]:
        """Evaluate accuracy and per-intent precision/recall/F1 on labeled data."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            return {"accuracy": 0.0, "correct": 0, "total": 0, "per_intent": {}}

        tp: Counter[str] = Counter()
        fp: Counter[str] = Counter()
        fn: Counter[str] = Counter()
        support: Counter[str] = Counter()
        correct = 0

        for text, truth in zip(texts, labels):
            pred = self.predict(text).intent
            support[truth] += 1
            if pred == truth:
                correct += 1
                tp[truth] += 1
            else:
                fp[pred] += 1
                fn[truth] += 1

        all_intents = sorted(set(labels) | set(self.classes))
        per_intent: dict[str, dict[str, Any]] = {}
        for intent in all_intents:
            sup = support[intent]
            if sup == 0 and fp[intent] == 0:
                continue
            prec = tp[intent] / (tp[intent] + fp[intent]) if (tp[intent] + fp[intent]) > 0 else 0.0
            rec = tp[intent] / (tp[intent] + fn[intent]) if (tp[intent] + fn[intent]) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_intent[intent] = {
                "support": sup,
                "correct": tp[intent],
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

        return {
            "accuracy": round(correct / len(texts), 4),
            "correct": correct,
            "total": len(texts),
            "per_intent": per_intent,
        }

    def to_dict(self, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Serialize model parameters and metadata to a JSON-friendly dict."""
        if not self._is_fitted:
            raise RuntimeError("Cannot serialize an unfitted MultinomialNaiveBayes model")
        merged_meta = dict(self.metadata)
        if metadata:
            merged_meta.update(metadata)
        return {
            "model_type": "multinomial_naive_bayes",
            "alpha": self.alpha,
            "classes": self.classes,
            "vocab": sorted(self.vocab),
            "class_doc_counts": self.class_doc_counts,
            "class_total_tokens": self.class_total_tokens,
            "class_token_counts": self.class_token_counts,
            "metadata": merged_meta,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MultinomialNaiveBayes":
        """Reconstruct a trained MultinomialNaiveBayes from a JSON payload."""
        alpha = float(payload.get("alpha", 1.0))
        model = cls(alpha=alpha)
        model.classes = list(payload["classes"])
        model.vocab = set(payload["vocab"])
        model.class_doc_counts = {
            str(k): int(v) for k, v in payload["class_doc_counts"].items()
        }
        model.class_total_tokens = {
            str(k): int(v) for k, v in payload["class_total_tokens"].items()
        }
        model.class_token_counts = {
            str(c): {str(tok): int(cnt) for tok, cnt in tok_map.items()}
            for c, tok_map in payload["class_token_counts"].items()
        }
        model.metadata = dict(payload.get("metadata", {}))

        n_docs = float(sum(model.class_doc_counts.values()) or 1)
        v_size = float(len(model.vocab) or 1)
        model.log_priors = {}
        model.log_likelihoods = {}
        model.unk_log_likelihood = {}
        for c in model.classes:
            model.log_priors[c] = math.log(model.class_doc_counts[c] / n_docs)
            denom = model.class_total_tokens[c] + model.alpha * v_size
            model.unk_log_likelihood[c] = math.log(model.alpha / denom)
            model.log_likelihoods[c] = {
                tok: math.log((cnt + model.alpha) / denom)
                for tok, cnt in model.class_token_counts.get(c, {}).items()
            }
        model._is_fitted = True
        return model

    def save(
        self,
        path: str | Path,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Write trained model weights and metadata to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(metadata=metadata)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "MultinomialNaiveBayes":
        """Load a saved MultinomialNaiveBayes JSON model from disk."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)
