from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from text_norm import map_unknown_token, tokenize_raw_sentence
from unknown import FamilyMapper, Mapper, rule_mapper


@dataclass
class ViterbiTrace:
    """Full DP trace of one Viterbi decode run for inspection and worked examples."""

    words: list[str]
    mapped_tokens: list[str]
    is_unknown: list[bool]
    predicted_tags: list[str]
    best_log_prob: float
    v_matrix: np.ndarray        # shape: (|T|, n)
    bp_matrix: np.ndarray       # shape: (|T|, n), -1 at i = 0
    best_path_indices: list[int]


def resolve_word_ids(
    words: Sequence[str],
    word_to_id: dict[str, int],
    mapper: Mapper = map_unknown_token,
) -> tuple[list[int], list[str], list[bool]]:
    """Map surface words to vocabulary indices, tracking <UNK> substitutions."""
    token_ids: list[int] = []
    mapped_tokens: list[str] = []
    is_unknown: list[bool] = []

    for w in words:
        if w in word_to_id:
            token_ids.append(word_to_id[w])
            mapped_tokens.append(w)
            is_unknown.append(False)
        else:
            bucket = mapper(w)
            token_ids.append(word_to_id[bucket])
            mapped_tokens.append(bucket)
            is_unknown.append(True)

    return token_ids, mapped_tokens, is_unknown


def viterbi_decode(
    words: Sequence[str],
    tags: Sequence[str],
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
    word_to_id: dict[str, int],
    mapper: Mapper = map_unknown_token,
    return_trace: bool = False,
) -> tuple[list[str], float, ViterbiTrace | None]:
    """Decode the highest-joint-probability tag sequence in log space.

    Time: O(n * |T|^2)
    Memory: O(n * |T|) for scores and backpointers plus O(|T|^2) for temporary pair scores.
    """
    n = len(words)
    if n == 0:
        return [], 0.0, None

    n_tags = len(tags)
    token_ids, mapped_tokens, is_unknown = resolve_word_ids(words, word_to_id, mapper)

    v_matrix = np.empty((n_tags, n), dtype=np.float64)
    bp_matrix = np.full((n_tags, n), -1, dtype=np.int64)
    tag_arange = np.arange(n_tags)

    # 1. Initialisation: V_1(t) = log pi(t) + log B(t, w_1)
    v_matrix[:, 0] = log_pi + log_B[:, token_ids[0]]

    # 2. Recursion + Backpointers: for i = 2..n
    for i in range(1, n):
        # scores[prev_t, cur_t] = V_{i-1}(prev_t) + log A(prev_t -> cur_t)
        scores = v_matrix[:, i - 1 : i] + log_A
        best_prev = np.argmax(scores, axis=0)
        v_matrix[:, i] = scores[best_prev, tag_arange] + log_B[:, token_ids[i]]
        bp_matrix[:, i] = best_prev

    # 3. Termination: t*_n = argmax_t V_n(t)
    best_last = int(np.argmax(v_matrix[:, n - 1]))
    best_log_prob = float(v_matrix[best_last, n - 1])

    # 4. Backtracking: t*_{i-1} = bp_i(t*_i)
    path_idx = [best_last]
    cur = best_last
    for i in range(n - 1, 0, -1):
        cur = int(bp_matrix[cur, i])
        path_idx.append(cur)
    path_idx.reverse()

    pred_tags = [tags[idx] for idx in path_idx]
    trace = None
    if return_trace:
        trace = ViterbiTrace(
            words=list(words),
            mapped_tokens=mapped_tokens,
            is_unknown=is_unknown,
            predicted_tags=pred_tags,
            best_log_prob=best_log_prob,
            v_matrix=v_matrix,
            bp_matrix=bp_matrix,
            best_path_indices=path_idx,
        )
    return pred_tags, best_log_prob, trace


def raw_path_probability(
    words: Sequence[str],
    tag_sequence: Sequence[str],
    tags: Sequence[str],
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    word_to_id: dict[str, int],
    mapper: Mapper = map_unknown_token,
) -> tuple[float, float]:
    """Multiply raw probabilities along one path to demonstrate float64 underflow vs log score."""
    tag_to_id = {t: idx for idx, t in enumerate(tags)}
    token_ids, _, _ = resolve_word_ids(words, word_to_id, mapper)

    t0 = tag_to_id[tag_sequence[0]]
    raw_prod = float(pi[t0] * B[t0, token_ids[0]])
    log_sum = float(math.log(pi[t0]) + math.log(B[t0, token_ids[0]]))

    for i in range(1, len(words)):
        prev_t = tag_to_id[tag_sequence[i - 1]]
        cur_t = tag_to_id[tag_sequence[i]]
        raw_prod *= float(A[prev_t, cur_t] * B[cur_t, token_ids[i]])
        log_sum += float(math.log(A[prev_t, cur_t]) + math.log(B[cur_t, token_ids[i]]))

    return raw_prod, log_sum


def load_tsv_sentences(tsv_path: Path) -> list[tuple[int, list[str], list[str]]]:
    """Read sentence-level TSV (Sentence ID, Word, POS tag) into ordered sentences."""
    sentences: list[tuple[int, list[str], list[str]]] = []
    cur_id: int | None = None
    cur_words: list[str] = []
    cur_tags: list[str] = []

    with tsv_path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        assert header.startswith("Sentence ID\t")
        for line in fh:
            sid_str, word, tag = line.rstrip("\n").split("\t")
            sid = int(sid_str)
            if cur_id is None:
                cur_id = sid
            elif sid != cur_id:
                sentences.append((cur_id, cur_words, cur_tags))
                cur_id = sid
                cur_words = []
                cur_tags = []
            cur_words.append(word)
            cur_tags.append(tag)

    if cur_id is not None and cur_words:
        sentences.append((cur_id, cur_words, cur_tags))
    return sentences


def load_saved_model(models_dir: Path) -> tuple[list[str], dict[str, int], dict[str, object], dict[str, np.ndarray], Mapper]:
    """Load saved HMM arrays and metadata from disk without retraining."""
    meta = json.loads((models_dir / "hmm_meta.json").read_text(encoding="utf-8"))
    with np.load(models_dir / "hmm_model.npz") as data:
        arrays = dict(data)
    tags = list(meta["tags"])
    word_to_id = {w: i for i, w in enumerate(meta["vocab"])}
    if meta["unk_mode"] == "family":
        buckets = meta["vocab"][meta["vocab_size_known"]:]
        mapper = FamilyMapper.from_arrays(buckets, arrays)
    else:
        mapper = rule_mapper(meta["unk_mode"])
    return tags, word_to_id, meta, arrays, mapper


def run_mini_worked_example() -> dict[str, object]:
    """Check the teaching HMM against the hand trace in report §4.4, not the trained WIC model."""
    tags = ["N", "V", "PUNC"]
    words = ["ልጁ", "መጽሐፍ", "አነበበ", "።"]
    vocab = words + ["<UNK>"]
    word_to_id = {w: i for i, w in enumerate(vocab)}

    pi = np.array([0.70, 0.25, 0.05], dtype=np.float64)
    A = np.array([
        [0.40, 0.45, 0.15],
        [0.15, 0.15, 0.70],
        [0.60, 0.30, 0.10],
    ], dtype=np.float64)
    B = np.array([
        [0.35, 0.40, 0.10, 0.05, 0.10],
        [0.10, 0.15, 0.60, 0.05, 0.10],
        [0.02, 0.02, 0.02, 0.90, 0.04],
    ], dtype=np.float64)

    pred_tags, best_log_prob, trace = viterbi_decode(
        words, tags, np.log(pi), np.log(A), np.log(B), word_to_id,
        return_trace=True,
    )
    assert trace is not None
    # Compare every cell at the report's precision, including paths that did not win.
    v_matrix = trace.v_matrix.round(6).tolist()
    bp_matrix = [[tags[j] if j >= 0 else None for j in row] for row in trace.bp_matrix]
    expected_v = [
        [-1.406497, -3.239079, -6.457954, -9.441264],
        [-3.688879, -4.102125, -4.548412, -9.441264],
        [-6.907755, -7.215640, -8.370823, -5.010447],
    ]
    expected_bp = [[None, "N", "N", "V"], [None, "N", "N", "V"], [None, "N", "V", "V"]]
    expected_hand_prob = (0.70 * 0.35) * (0.40 * 0.40) * (0.45 * 0.60) * (0.70 * 0.90)
    matches_hand_trace = (
        v_matrix == expected_v and bp_matrix == expected_bp
        and pred_tags == ["N", "N", "V", "PUNC"]
        and math.isclose(best_log_prob, math.log(expected_hand_prob), rel_tol=1e-12)
    )
    assert matches_hand_trace, "Viterbi output differs from the worked example in §4.4"

    return {
        "words": words,
        "tags": tags,
        "vocab": vocab,
        "pi": pi.tolist(),
        "A": A.tolist(),
        "B": B.tolist(),
        "v_matrix": v_matrix,
        "bp_matrix": bp_matrix,
        "final_argmax": pred_tags[-1],
        "backtrack": pred_tags[::-1],
        "predicted_tags": pred_tags,
        "best_log_prob": best_log_prob,
        "linear_prob": expected_hand_prob,
        "matches_hand_trace": matches_hand_trace,
    }


def run_viterbi_demos(
    processed_dir: Path,
    models_dir: Path,
    outputs_dir: Path,
) -> dict[str, object]:
    """Generate Viterbi deliverables: compact trace verification, underflow demo, and 3+ Amharic sentences."""
    vit_dir = outputs_dir / "viterbi"
    vit_dir.mkdir(parents=True, exist_ok=True)
    tags, word_to_id, _, arrays, mapper = load_saved_model(models_dir)
    val_sentences = load_tsv_sentences(processed_dir / "val.tsv")

    mini_res = run_mini_worked_example()

    # Underflow demonstration: longest val sentence (near 1e-200) and a >=100-token compound sentence (exact 0.0)
    by_len = sorted(val_sentences, key=lambda s: len(s[1]), reverse=True)
    long_sid, long_words, _ = by_len[0]
    long_pred, long_log_prob, _ = viterbi_decode(
        long_words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
        word_to_id, mapper,
    )
    raw_prod_61, log_check_61 = raw_path_probability(
        long_words, long_pred, tags, arrays["pi"], arrays["A"], arrays["B"],
        word_to_id, mapper,
    )
    assert math.isclose(long_log_prob, log_check_61, rel_tol=1e-9)

    # Join two validation sentences for a synthetic stress test only; no training counts change.
    compound_words = by_len[0][1][:-1] + by_len[1][1]
    comp_pred, comp_log_prob, _ = viterbi_decode(
        compound_words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
        word_to_id, mapper,
    )
    comp_raw_prod, comp_log_check = raw_path_probability(
        compound_words, comp_pred, tags, arrays["pi"], arrays["A"], arrays["B"],
        word_to_id, mapper,
    )
    assert math.isclose(comp_log_prob, comp_log_check, rel_tol=1e-9)
    assert comp_raw_prod == 0.0

    # At least 3 Amharic sentences, including one containing an unknown word
    demo_inputs = [
        "ኢትዮጵያ በአፍሪካ ቀንድ ትገኛለች ።",
        "ተማሪዎቹ ትምህርት ቤት ሄዱ ።",
        "ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል ።",
    ]
    demo_outputs = []
    for raw_sent in demo_inputs:
        tokens = tokenize_raw_sentence(raw_sent)
        pred, log_p, trace = viterbi_decode(
            tokens, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
            word_to_id, mapper, return_trace=True,
        )
        assert trace is not None
        demo_outputs.append({
            "sentence": raw_sent,
            "log_prob": log_p,
            "tokens": [
                {
                    "word": w,
                    "tag": t,
                    "is_unk": u,
                    "mapped_token": m,
                }
                for w, t, u, m in zip(trace.words, pred, trace.is_unknown, trace.mapped_tokens)
            ],
        })

    payload = {
        "complexity": "O(n * |T|^2) time, O(n * |T|) tables + O(|T|^2) temporary space per step",
        "mini_worked_example": mini_res,
        "underflow_demo": {
            "single_long_val_sentence": {
                "sentence_id": long_sid,
                "length_tokens": len(long_words),
                "raw_probability_product": raw_prod_61,
                "log_space_score": long_log_prob,
            },
            "compound_long_sentence_underflow": {
                "synthetic": True,
                "source_val_ids": [by_len[0][0], by_len[1][0]],
                "length_tokens": len(compound_words),
                "raw_probability_product": comp_raw_prod,
                "log_space_score": comp_log_prob,
            },
        },
        "three_amharic_sentences": demo_outputs,
    }
    (vit_dir / "demos_and_underflow.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    result = run_viterbi_demos(
        processed_dir=root / "data" / "processed",
        models_dir=root / "models",
        outputs_dir=root / "outputs",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
