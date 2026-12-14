from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from viterbi import load_saved_model, load_tsv_sentences, viterbi_decode


def build_mft_baseline(
    train_sentences: list[tuple[int, list[str], list[str]]],
) -> tuple[dict[str, str], dict[str, int], str]:
    """Return each word's most frequent tag and training count, plus the global fallback."""
    word_tag_counts: dict[str, Counter[str]] = defaultdict(Counter)
    overall_tags: Counter[str] = Counter()

    for _, words, sent_tags in train_sentences:
        for w, t in zip(words, sent_tags):
            word_tag_counts[w][t] += 1
            overall_tags[t] += 1

    # Deterministic tie-break: highest count, then alphabetically smallest tag.
    most_freq_overall = min(overall_tags.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    mft_all = {
        w: min(cnts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        for w, cnts in word_tag_counts.items()
    }
    frequencies = {w: sum(cnts.values()) for w, cnts in word_tag_counts.items()}
    return mft_all, frequencies, most_freq_overall


def score_predictions(
    y_true: list[str],
    y_pred: list[str],
    is_known_list: list[bool],
    all_tags: list[str],
    active_tags: list[str],
) -> dict[str, float]:
    """Compute overall, known, unknown accuracy plus Macro and Weighted F1."""
    total = len(y_true)
    correct = sum(1 for g, p in zip(y_true, y_pred) if g == p)
    known_tot = sum(1 for k in is_known_list if k)
    known_cor = sum(1 for g, p, k in zip(y_true, y_pred, is_known_list) if k and g == p)
    unk_tot = total - known_tot
    unk_cor = correct - known_cor

    return {
        "accuracy": correct / total,
        "known_accuracy": known_cor / known_tot if known_tot else 0.0,
        "unknown_accuracy": unk_cor / unk_tot if unk_tot else 0.0,
        "known_tokens": known_tot,
        "unknown_tokens": unk_tot,
        "macro_f1_active": float(f1_score(y_true, y_pred, labels=active_tags, average="macro", zero_division=0)),
        "macro_f1_all31": float(f1_score(y_true, y_pred, labels=all_tags, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=active_tags, average="weighted", zero_division=0)),
    }


def run_test_evaluation(
    processed_dir: Path,
    models_dir: Path,
    outputs_dir: Path,
) -> dict[str, object]:
    """Evaluate saved HMM+Viterbi and MFT baseline once on WIC test.tsv."""
    eval_dir = outputs_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    tags, word_to_id, meta, arrays, mapper = load_saved_model(models_dir)

    train_sentences = load_tsv_sentences(processed_dir / "train.tsv")
    test_sentences = load_tsv_sentences(processed_dir / "test.tsv")

    mft_all, frequencies, mft_default = build_mft_baseline(train_sentences)

    y_true: list[str] = []
    y_pred_hmm: list[str] = []
    y_pred_mft: list[str] = []
    y_pred_mft_k: list[str] = []
    hmm_known_flags: list[bool] = []
    mft_all_known_flags: list[bool] = []
    # Keep the two allowed cutoffs comparable on exactly the same tokens.
    groups = ("unseen", "once", "twice", "three_or_more")
    by_training_frequency = {
        group: {"tokens": 0, "hmm_correct": 0, "mft_correct": 0}
        for group in groups
    }
    errors = []

    for sid, words, gold in test_sentences:
        pred_hmm, _, trace = viterbi_decode(
            words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
            word_to_id, mapper, return_trace=True,
        )
        assert trace is not None

        y_true.extend(gold)
        y_pred_hmm.extend(pred_hmm)
        for i, (w, g, h, unknown) in enumerate(zip(words, gold, pred_hmm, trace.is_unknown)):
            freq = frequencies.get(w, 0)
            mft = mft_all.get(w, mft_default)
            y_pred_mft.append(mft)
            y_pred_mft_k.append(mft_default if unknown else mft)
            hmm_known_flags.append(not unknown)
            mft_all_known_flags.append(freq > 0)

            if g != h:
                errors.append((sid, i + 1, w, freq, trace.mapped_tokens[i], g, h, mft))
            row = by_training_frequency[groups[min(freq, 3)]]
            row["tokens"] += 1
            row["hmm_correct"] += int(h == g)
            row["mft_correct"] += int(mft == g)

    # Retain the exact evidence for the error analysis without decoding test again.
    with (eval_dir / "wic_errors.tsv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["sentence_id", "position", "word", "train_count", "observation", "gold", "hmm", "mft"])
        writer.writerows(errors)

    for row in by_training_frequency.values():
        total = row["tokens"]
        row["hmm_accuracy"] = row["hmm_correct"] / total if total else None
        row["mft_accuracy"] = row["mft_correct"] / total if total else None

    active_tags = sorted(set(y_true) | set(y_pred_hmm) | set(y_pred_mft) | set(y_pred_mft_k))

    hmm_scores = score_predictions(y_true, y_pred_hmm, hmm_known_flags, tags, active_tags)
    mft_scores = score_predictions(y_true, y_pred_mft, mft_all_known_flags, tags, active_tags)
    mft_k_scores = score_predictions(y_true, y_pred_mft_k, hmm_known_flags, tags, active_tags)

    # Per-tag P/R/F1 for HMM (all 31 WIC tags)
    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred_hmm, labels=tags, zero_division=0
    )
    with (eval_dir / "per_tag_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Tag", "Support", "Precision", "Recall", "F1"])
        for tag, sup, p, r, f1 in sorted(
            zip(tags, sup_arr, p_arr, r_arr, f1_arr),
            key=lambda row: (-int(row[1]), row[0]),
        ):
            writer.writerow([tag, int(sup), f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}"])

    systems = [
        (f"HMM + Viterbi (unk={meta['unk_mode']}, k={meta['k']}, alpha={meta['alpha']})", hmm_scores),
        ("Most-Frequent-Tag Baseline (freq >= 1)", mft_scores),
        (f"Most-Frequent-Tag Baseline (HMM vocab k={meta['k']})", mft_k_scores),
    ]
    with (eval_dir / "baseline_comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["System", "Accuracy", "Known Tokens", "Known Acc", "Unknown Tokens", "Unknown Acc",
                         "Macro F1 (active)", "Macro F1 (all 31)", "Weighted F1"])
        for name, scores in systems:
            writer.writerow([
                name, f"{scores['accuracy']:.4f}",
                scores["known_tokens"], f"{scores['known_accuracy']:.4f}",
                scores["unknown_tokens"], f"{scores['unknown_accuracy']:.4f}",
                f"{scores['macro_f1_active']:.4f}", f"{scores['macro_f1_all31']:.4f}", f"{scores['weighted_f1']:.4f}",
            ])

    # Keep all 31 tags, including predictions with no matching gold row.
    cm_counts = confusion_matrix(y_true, y_pred_hmm, labels=tags)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_counts.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_counts, dtype=np.float64),
        where=row_sums > 0,
    )

    with (eval_dir / "confusion_matrix_norm.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Gold \\ Pred"] + tags)
        for i, gtag in enumerate(tags):
            writer.writerow([gtag] + [f"{cm_norm[i, j]:.4f}" for j in range(len(tags))])

    # Top 5 most frequent confusions (off-diagonal raw counts)
    confusions = []
    for i, gtag in enumerate(tags):
        for j, ptag in enumerate(tags):
            if i != j and cm_counts[i, j] > 0:
                confusions.append({
                    "gold_tag": gtag,
                    "predicted_tag": ptag,
                    "count": int(cm_counts[i, j]),
                    "share_of_gold_pct": round(100.0 * cm_norm[i, j], 2),
                })
    confusions.sort(key=lambda c: -c["count"])
    top5_confusions = confusions[:5]

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        cm_norm,
        xticklabels=tags,
        yticklabels=tags,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        cbar_kws={"label": "Row-Normalised Proportion"},
    )
    ax.set_title("WIC Test Set Confusion Matrix (Row-Normalised, HMM + Viterbi)")
    ax.set_xlabel("Predicted Tag")
    ax.set_ylabel("Gold Tag")
    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(eval_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    summary = {
        "test_tokens": len(y_true),
        "test_sentences": len(test_sentences),
        "active_tags_count": len(active_tags),
        "hmm_scores": hmm_scores,
        "mft_freq1_scores": mft_scores,
        f"mft_k{meta['k']}_scores": mft_k_scores,
        "by_training_frequency": by_training_frequency,
        "delta_vs_mft_freq1": {
            "accuracy_gain": hmm_scores["accuracy"] - mft_scores["accuracy"],
            "macro_f1_active_gain": hmm_scores["macro_f1_active"] - mft_scores["macro_f1_active"],
            "macro_f1_all31_gain": hmm_scores["macro_f1_all31"] - mft_scores["macro_f1_all31"],
        },
        "top5_confusions": top5_confusions,
    }
    (eval_dir / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = run_test_evaluation(
        processed_dir=root / "data" / "processed",
        models_dir=root / "models",
        outputs_dir=root / "outputs",
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
