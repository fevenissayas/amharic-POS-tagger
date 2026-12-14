from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import f1_score

from unknown import RULE_BUCKETS, FamilyMapper, Mapper, fit_family, rule_mapper
from viterbi import load_tsv_sentences, viterbi_decode

ALPHAS = (1.0, 0.1, 0.01, 0.001, 0.0001)
K_THRESHOLDS = (1, 2)
UNK_MODES = (*RULE_BUCKETS, "family")


def build_vocab(
    train_sentences: list[tuple[int, list[str], list[str]]],
    k: int,
    unk_entries: list[str],
) -> tuple[list[str], dict[str, int], set[str]]:
    """Build training vocabulary V = {w : count(w) > k} plus reserved <UNK> entry/buckets."""
    word_counts: Counter[str] = Counter()
    for _, words, _ in train_sentences:
        word_counts.update(words)

    known_words = sorted(w for w, c in word_counts.items() if c > k)
    vocab = known_words + unk_entries
    word_to_id = {w: idx for idx, w in enumerate(vocab)}
    return vocab, word_to_id, set(known_words)


def count_training_events(
    train_sentences: list[tuple[int, list[str], list[str]]],
    tags: list[str],
    word_to_id: dict[str, int],
    known_words: set[str],
    mapper: Mapper,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect sentence starts, within-sentence transitions and emissions from training only."""
    tag_to_id = {t: idx for idx, t in enumerate(tags)}
    n_tags = len(tags)
    n_vocab = len(word_to_id)

    c_init = np.zeros(n_tags, dtype=np.float64)
    c_trans = np.zeros((n_tags, n_tags), dtype=np.float64)
    c_emit = np.zeros((n_tags, n_vocab), dtype=np.float64)

    for _, words, sent_tags in train_sentences:
        if not words:
            continue
        first_tag = tag_to_id[sent_tags[0]]
        c_init[first_tag] += 1.0

        for i, (w, t) in enumerate(zip(words, sent_tags)):
            t_id = tag_to_id[t]
            w_sym = w if w in known_words else mapper(w)
            c_emit[t_id, word_to_id[w_sym]] += 1.0

            # Never count transitions across sentence boundaries; C(t', .) excludes sentence-final t'.
            if i + 1 < len(sent_tags):
                next_t_id = tag_to_id[sent_tags[i + 1]]
                c_trans[t_id, next_t_id] += 1.0

    return c_init, c_trans, c_emit


def smooth_parameters(
    c_init: np.ndarray,
    c_trans: np.ndarray,
    c_emit: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute add-alpha smoothed pi, A, and B probability distributions."""
    n_tags = c_init.shape[0]
    n_vocab = c_emit.shape[1]  # already equals |V_known| + |UNK_entries| (|V|+1 for single <UNK>)

    pi = (c_init + alpha) / (c_init.sum() + alpha * n_tags)
    trans_denom = c_trans.sum(axis=1, keepdims=True) + alpha * n_tags
    A = (c_trans + alpha) / trans_denom
    emit_denom = c_emit.sum(axis=1, keepdims=True) + alpha * n_vocab
    B = (c_emit + alpha) / emit_denom

    assert np.isclose(pi.sum(), 1.0)
    assert np.allclose(A.sum(axis=1), 1.0)
    assert np.allclose(B.sum(axis=1), 1.0)
    return pi, A, B


def evaluate_on_validation(
    val_sentences: list[tuple[int, list[str], list[str]]],
    tags: list[str],
    word_to_id: dict[str, int],
    known_words: set[str],
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    mapper: Mapper,
) -> dict[str, float]:
    """Decode validation sentences with Viterbi and compute accuracy and macro F1."""
    log_pi = np.log(pi)
    log_A = np.log(A)
    log_B = np.log(B)

    y_true: list[str] = []
    y_pred: list[str] = []
    known_correct = known_total = 0
    unk_correct = unk_total = 0

    for _, words, gold in val_sentences:
        pred, _, _ = viterbi_decode(words, tags, log_pi, log_A, log_B, word_to_id, mapper)
        for w, g, p in zip(words, gold, pred):
            y_true.append(g)
            y_pred.append(p)
            if w in known_words:
                known_total += 1
                known_correct += int(g == p)
            else:
                unk_total += 1
                unk_correct += int(g == p)

    total = known_total + unk_total
    acc = (known_correct + unk_correct) / total
    macro_f1 = float(f1_score(y_true, y_pred, labels=tags, average="macro", zero_division=0))
    return {
        "val_accuracy": acc,
        "val_known_acc": known_correct / known_total if known_total else 0.0,
        "val_unk_acc": unk_correct / unk_total if unk_total else 0.0,
        "val_macro_f1": macro_f1,
        "val_unk_tokens": unk_total,
    }


def save_training_deliverables(
    tags: list[str],
    vocab: list[str],
    known_words: set[str],
    c_init: np.ndarray,
    c_emit: np.ndarray,
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    best_cfg: dict[str, object],
    family: FamilyMapper | None,
    models_dir: Path,
    outputs_dir: Path,
) -> None:
    """Save trained HMM arrays and deliverables (tables, CSV, heatmap)."""
    hmm_dir = outputs_dir / "hmm"
    models_dir.mkdir(parents=True, exist_ok=True)
    hmm_dir.mkdir(parents=True, exist_ok=True)

    # Binary model arrays + metadata for fast inference without retraining
    np.savez_compressed(
        models_dir / "hmm_model.npz",
        pi=pi,
        A=A,
        B=B,
        log_pi=np.log(pi),
        log_A=np.log(A),
        log_B=np.log(B),
        **(family.to_arrays() if family else {}),
    )
    meta = {
        **best_cfg,
        "num_tags": len(tags),
        "vocab_size_known": len(known_words),
        "vocab_size_total": len(vocab),
        "tags": tags,
        "vocab": vocab,
    }
    (models_dir / "hmm_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 1. pi table
    with (hmm_dir / "pi.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Tag", "Start Count", "Pi Probability"])
        order = np.argsort(-pi)
        for idx in order:
            writer.writerow([tags[idx], int(c_init[idx]), f"{pi[idx]:.8f}"])

    # 2. A |T| x |T| matrix CSV and heatmap
    with (hmm_dir / "A_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Prev \\ Next"] + tags)
        # Six decimal places would turn some smoothed probabilities into zeros.
        for prev_tag, row in zip(tags, A):
            writer.writerow([prev_tag, *row])

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        A,
        xticklabels=tags,
        yticklabels=tags,
        cmap="Blues",
        ax=ax,
        cbar_kws={"label": "Transition Probability A(t' → t)"},
    )
    ax.set_title(
        f"HMM Transition Matrix A ({len(tags)}x{len(tags)}, unk={best_cfg['unk_mode']}, "
        f"k={best_cfg['k']}, alpha={best_cfg['alpha']})"
    )
    ax.set_xlabel("Next Tag (t)")
    ax.set_ylabel("Previous Tag (t')")
    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(hmm_dir / "A_heatmap.png", dpi=200)
    plt.close(fig)

    # 3. Top-10 observed words per tag in B (full B is stored in models/hmm_model.npz)
    with (hmm_dir / "B_top_words.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Tag", "Total Tag Count", "Top Observed Words (count, probability)"])
        for t_idx, tag in enumerate(tags):
            # Reserved unknown buckets come after the actual words in the vocabulary.
            row_probs = B[t_idx, :len(known_words)]
            observed_ids = [int(i) for i in np.argsort(-row_probs) if c_emit[t_idx, i] > 0][:10]
            top_str = "; ".join(
                f"{vocab[w_id]} ({int(c_emit[t_idx, w_id])}, {row_probs[w_id]:.4f})"
                for w_id in observed_ids
            )
            writer.writerow([tag, int(c_emit[t_idx].sum()), top_str])


def run_training_and_tuning(
    processed_dir: Path,
    models_dir: Path,
    outputs_dir: Path,
) -> dict[str, object]:
    """Tune (unk_mode, k, alpha) on validation set and save final HMM training artifacts."""
    train_sentences = load_tsv_sentences(processed_dir / "train.tsv")
    val_sentences = load_tsv_sentences(processed_dir / "val.tsv")
    tags = sorted({t for _, _, st in train_sentences for t in st})

    # Reuse the same counts for all smoothing values.
    tuning_rows: list[dict[str, object]] = []
    cached = {}

    family = fit_family(train_sentences, tags)
    for unk_mode in UNK_MODES:
        if unk_mode == "family":
            entries, mapper = family.buckets, family
        else:
            entries, mapper = list(RULE_BUCKETS[unk_mode]), rule_mapper(unk_mode)
        for k in K_THRESHOLDS:
            vocab, word_to_id, known_words = build_vocab(train_sentences, k, entries)
            c_init, c_trans, c_emit = count_training_events(
                train_sentences, tags, word_to_id, known_words, mapper,
            )
            cached[(unk_mode, k)] = (vocab, known_words, c_init, c_trans, c_emit)

            for alpha in ALPHAS:
                pi, A, B = smooth_parameters(c_init, c_trans, c_emit, alpha=alpha)
                metrics = evaluate_on_validation(
                    val_sentences, tags, word_to_id, known_words, pi, A, B, mapper,
                )
                tuning_rows.append({
                    "unk_mode": unk_mode,
                    "k": k,
                    "alpha": alpha,
                    "vocab_known": len(known_words),
                    "vocab_total": len(vocab),
                    **metrics,
                })

    hmm_dir = outputs_dir / "hmm"
    hmm_dir.mkdir(parents=True, exist_ok=True)
    tuning_path = hmm_dir / "validation_tuning.csv"
    with tuning_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(tuning_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tuning_rows)

    best_row = max(tuning_rows, key=lambda r: float(r["val_accuracy"]))
    best_key = (str(best_row["unk_mode"]), int(best_row["k"]))
    vocab, known_words, c_init, c_trans, c_emit = cached[best_key]
    pi, A, B = smooth_parameters(c_init, c_trans, c_emit, alpha=float(best_row["alpha"]))

    save_training_deliverables(
        tags=tags,
        vocab=vocab,
        known_words=known_words,
        c_init=c_init,
        c_emit=c_emit,
        pi=pi,
        A=A,
        B=B,
        family=family if best_row["unk_mode"] == "family" else None,
        best_cfg={
            "unk_mode": best_row["unk_mode"],
            "k": best_row["k"],
            "alpha": best_row["alpha"],
            "val_accuracy": best_row["val_accuracy"],
            "val_macro_f1": best_row["val_macro_f1"],
        },
        models_dir=models_dir,
        outputs_dir=outputs_dir,
    )

    return {
        "best_config": best_row,
        "single_unk_best": max(
            (r for r in tuning_rows if r["unk_mode"] == "single"),
            key=lambda r: float(r["val_accuracy"]),
        ),
        "surface6_unk_best": max(
            (r for r in tuning_rows if r["unk_mode"] == "surface6"),
            key=lambda r: float(r["val_accuracy"]),
        ),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    summary = run_training_and_tuning(
        processed_dir=root / "data" / "processed",
        models_dir=root / "models",
        outputs_dir=root / "outputs",
    )
    print(json.dumps(summary, indent=2))
