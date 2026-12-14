from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, f1_score

from text_norm import normalize_token, tokenize_raw_sentence
from viterbi import load_saved_model, viterbi_decode

DEFAULT_SEED = 42
ETHIOPIC_CHAR_RE = re.compile(r"[\u1200-\u137f]")
SENT_SPLIT_RE = re.compile(r"(?<=[።!?])\s*|[\r\n]+")


def is_clean_amharic_sentence(tokens: list[str], min_len: int = 6, max_len: int = 35) -> bool:
    """Keep complete, clean Ethiopic sentences of moderate length."""
    if not (min_len <= len(tokens) <= max_len):
        return False
    if tokens[-1] not in {"።", "!", "?"}:
        return False
    if any("\ufffd" in tok for tok in tokens):
        return False

    non_punc = [tok for tok in tokens if tok not in {"።", "፣", "፤", "፡", "!", "?", '"', "'", "(", ")", "/", "-"}]
    if len(non_punc) < 4:
        return False
    ethiopic_count = sum(1 for tok in non_punc if ETHIOPIC_CHAR_RE.search(tok))
    return (ethiopic_count / len(non_punc)) >= 0.80


def load_manual_sentences(manual_tsv: Path, tags: list[str]) -> dict[int, list[tuple[str, str, str, str]]]:
    """Read the fixed human annotations, keeping each word and its three labels together."""
    sentences: dict[int, list[tuple[str, str, str, str]]] = {}
    with manual_tsv.open(encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if header != ["Sentence ID", "Word", "Annotator_Tag", "annotator_Tag_2", "Adjudicated_Gold_Tag"]:
            raise ValueError(f"Unexpected annotation columns in {manual_tsv}")
        for row_num, line in enumerate(fh, 2):
            sid, word, a1, a2, gold = line.rstrip("\r\n").split("\t")
            word = normalize_token(word)
            if not gold.strip():
                raise ValueError(f"Missing gold tag on line {row_num} ({word})")
            if not word or any(tag not in tags for tag in (a1, a2, gold)):
                raise ValueError(f"Empty word or invalid WIC tag on line {row_num}")
            sentences.setdefault(int(sid), []).append((word, a1, a2, gold))

    if len(sentences) != 25:
        raise ValueError(f"Expected exactly 25 annotated GPAC sentences, found {len(sentences)}")
    # Compare normalized words, not IDs or labels, so both scoring and sampling reject duplicates.
    if len({tuple(row[0] for row in rows) for rows in sentences.values()}) != len(sentences):
        raise ValueError("Duplicate sentences in the manual GPAC evaluation")
    return sentences


def sample_gpac_sentences(
    gpac_path: Path,
    reserved: set[tuple[str, ...]],
    n_app: int = 500,
    seed: int = DEFAULT_SEED,
    n_chunks: int = 50,
    chunk_bytes: int = 120_000,
) -> tuple[list[list[str]], dict[str, int]]:
    """Sample automatic examples without reusing the manually labeled sentences."""
    file_size = gpac_path.stat().st_size
    pool: dict[tuple[str, ...], str] = {}
    candidates_scanned = 0

    with gpac_path.open("rb") as fh:
        for idx in range(n_chunks):
            offset = int((file_size - chunk_bytes) * idx / max(1, n_chunks - 1))
            offset = max(0, offset)
            fh.seek(offset)
            text = fh.read(chunk_bytes).decode("utf-8", errors="ignore")
            text = re.sub(r"፡\s*፡", "።", text)

            # Discard the first and last partial sentences inside a raw byte slice.
            first_end = text.find("።")
            last_end = text.rfind("።")
            if first_end == -1 or last_end <= first_end:
                continue
            trimmed = text[first_end + 1 : last_end + 1]

            for seg in SENT_SPLIT_RE.split(trimmed):
                seg = seg.strip()
                if not seg:
                    continue
                candidates_scanned += 1
                # Sample on the original annotation boundaries (15 / 2009), then tag the raw text.
                tokens = tokenize_raw_sentence(re.sub(r"(?<=\d)/(?=\d)", " / ", seg))
                if is_clean_amharic_sentence(tokens):
                    pool.setdefault(tuple(tokens), seg)

    if not reserved.issubset(pool):
        raise ValueError("Some manual sentences are absent from the GPAC pool. Check the corpus and tokenization.")
    if len(pool) - len(reserved) < n_app:
        raise ValueError(f"Not enough distinct GPAC sentences for {n_app} automatic examples")

    keys = list(pool)
    random.Random(seed).shuffle(keys)
    # Keep existing demo IDs stable: replace only overlaps with the next eligible sentences.
    replacements = (key for key in keys[n_app:] if key not in reserved)
    selected = [next(replacements) if key in reserved else key for key in keys[:n_app]]
    app_sentences = [tokenize_raw_sentence(pool[key]) for key in selected]

    extraction_info = {
        "gpac_file_bytes": file_size,
        "offsets_sampled": n_chunks,
        "chunk_bytes": chunk_bytes,
        "candidate_segments_scanned": candidates_scanned,
        "clean_dedup_pool_size": len(pool),
        "app_sentences_selected": len(app_sentences),
        "manual_sentences_excluded": len(reserved),
        "seed": seed,
    }
    return app_sentences, extraction_info


def run_gpac_application(
    gpac_path: Path,
    models_dir: Path,
    outputs_dir: Path,
) -> dict[str, object]:
    """Tag 500 GPAC sentences and log OOV statistics without modifying the human labels."""
    gpac_dir = outputs_dir / "gpac"
    gpac_dir.mkdir(parents=True, exist_ok=True)
    tags, word_to_id, _, arrays, mapper = load_saved_model(models_dir)

    manual = load_manual_sentences(gpac_dir / "gpac_manual_25.tsv", tags)
    reserved = {tuple(row[0] for row in rows) for rows in manual.values()}
    app_sents, extraction_info = sample_gpac_sentences(gpac_path, reserved)

    total_tokens = 0
    unk_tokens = 0
    unk_bucket_counts: Counter[str] = Counter()
    unk_word_counts: Counter[str] = Counter()
    unk_examples: list[dict[str, str]] = []
    pred_tag_counts: Counter[str] = Counter()

    tagged_path = gpac_dir / "gpac_500_tagged.tsv"
    with tagged_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("Sentence ID\tWord\tPredicted tag\n")
        for sid, words in enumerate(app_sents, 1):
            pred_tags, _, trace = viterbi_decode(
                words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
                word_to_id, mapper, return_trace=True,
            )
            assert trace is not None
            for w, p, m, u in zip(words, pred_tags, trace.mapped_tokens, trace.is_unknown):
                assert "\t" not in w and "\n" not in w
                fh.write(f"{sid}\t{w}\t{p}\n")
                total_tokens += 1
                pred_tag_counts[p] += 1
                if u:
                    unk_tokens += 1
                    unk_bucket_counts[m] += 1
                    unk_word_counts[w] += 1
                    if len(unk_examples) < 15:
                        unk_examples.append({
                            "sentence_id": str(sid),
                            "word": w,
                            "unk_bucket": m,
                            "predicted_tag": p,
                        })

    stats = {
        "extraction": extraction_info,
        "application_tokens": total_tokens,
        "unknown_tokens": unk_tokens,
        "unknown_share_pct": round(100.0 * unk_tokens / total_tokens, 4),
        "unknown_bucket_counts": dict(unk_bucket_counts.most_common()),
        "top_unknown_gpac_words": [
            {"word": w, "count": c} for w, c in unk_word_counts.most_common(20)
        ],
        "sample_unknown_predictions": unk_examples,
        "predicted_tag_distribution": dict(pred_tag_counts.most_common()),
    }
    (gpac_dir / "gpac_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stats


def score_manual_gpac(
    manual_tsv: Path,
    models_dir: Path,
    outputs_dir: Path,
) -> dict[str, object]:
    """Evaluate saved HMM against manually annotated GPAC sentences and report agreement."""
    tags, word_to_id, _, arrays, mapper = load_saved_model(models_dir)
    sentences = load_manual_sentences(manual_tsv, tags)
    gold_all: list[str] = []
    ann1_all: list[str] = []
    ann2_all: list[str] = []

    pred_all: list[str] = []
    known_flags: list[bool] = []
    mismatches: list[dict[str, object]] = []
    for sid in sorted(sentences):
        words, ann1, ann2, gold = zip(*sentences[sid])
        ann1_all.extend(ann1)
        ann2_all.extend(ann2)
        gold_all.extend(gold)
        pred, _, trace = viterbi_decode(
            words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
            word_to_id, mapper, return_trace=True,
        )
        assert trace is not None
        pred_all.extend(pred)
        known_flags.extend(not u for u in trace.is_unknown)
        for pos, (w, g, p, u, m) in enumerate(zip(words, gold, pred, trace.is_unknown, trace.mapped_tokens), 1):
            if g != p:
                mismatches.append({
                    "sentence_id": sid,
                    "position": pos,
                    "sentence": " ".join(words),
                    "word": w,
                    "gold": g,
                    "pred": p,
                    "is_unk": u,
                    "mapped_token": m,
                })

    active_tags = sorted(set(gold_all) | set(pred_all))
    total = len(gold_all)
    correct = sum(1 for g, p in zip(gold_all, pred_all) if g == p)
    known_tot = sum(1 for k in known_flags if k)
    known_cor = sum(1 for g, p, k in zip(gold_all, pred_all, known_flags) if k and g == p)
    unk_tot = total - known_tot
    unk_cor = correct - known_cor

    eval_summary = {
        "manual_sentences": len(sentences),
        "manual_tokens": total,
        "correct_tokens": correct,
        "known_tokens": known_tot,
        "unknown_tokens": unk_tot,
        "active_tags_count": len(active_tags),
        "accuracy": correct / total,
        "known_accuracy": known_cor / known_tot if known_tot else 0.0,
        "unknown_accuracy": unk_cor / unk_tot if unk_tot else 0.0,
        "unknown_share_pct": round(100.0 * unk_tot / total, 2),
        "macro_f1_active": float(f1_score(gold_all, pred_all, labels=active_tags, average="macro", zero_division=0)),
        "agreement": {
            "annotators_checked": 2,
            "raw_agreement": sum(a == b for a, b in zip(ann1_all, ann2_all)) / total,
            "cohens_kappa": float(cohen_kappa_score(ann1_all, ann2_all)),
        },
        "mismatches_sample": mismatches[:30],
    }
    gpac_dir = outputs_dir / "gpac"
    gpac_dir.mkdir(parents=True, exist_ok=True)
    (gpac_dir / "gpac_manual_eval.json").write_text(
        json.dumps(eval_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return eval_summary


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Apply saved HMM tagger to GPAC")
    parser.add_argument(
        "--score-manual",
        action="store_true",
        help="Score manually annotated outputs/gpac/gpac_manual_25.tsv",
    )
    args = parser.parse_args()

    if args.score_manual:
        res = score_manual_gpac(
            root / "outputs" / "gpac" / "gpac_manual_25.tsv",
            root / "models",
            root / "outputs",
        )
    else:
        res = run_gpac_application(
            root / "data" / "raw" / "GPAC.txt",
            root / "models",
            root / "outputs",
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
