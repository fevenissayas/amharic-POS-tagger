from __future__ import annotations

import csv
import gzip
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from text_norm import normalize_token

DEFAULT_SEED = 42
DOC_ID_RE = re.compile(r'^<doc\s+id="([^"]+)"\s*>$')


@dataclass
class Article:
    """One WIC news article containing ordered (words, tags) sentences."""

    doc_id: str
    sentences: list[tuple[list[str], list[str]]]


def parse_wic(raw_path: Path) -> tuple[list[Article], dict[str, int]]:
    """Parse vertical-format WIC into articles of sentence-level (words, tags)."""
    stats: dict[str, int] = {
        "raw_lines_total": 0,
        "raw_blank_lines_skipped": 0,
        "markup_doc_tags": 0,
        "markup_title_open_tags": 0,
        "markup_title_close_tags": 0,
        "markup_dateline_tags": 0,
        "raw_3col_lines": 0,
        "raw_2col_lines": 0,
        "fixed_missing_punc_tag": 0,
        "dropped_2col_footer_lines": 0,
        "dropped_empty_word_lines": 0,
        "dropped_empty_tag_lines": 0,
        "glued_sentence_end_tokens": 0,
        "multiword_tokens": 0,
        "full_stops_with_non_punc_tags": 0,
        "nfc_changed": 0,
        "homophone_folded": 0,
        "kept_tokens_total": 0,
        "kept_sentences_total": 0,
    }

    articles: list[Article] = []
    current_doc_id: str | None = None
    current_sentences: list[tuple[list[str], list[str]]] = []
    cur_words: list[str] = []
    cur_tags: list[str] = []

    def flush_sentence() -> None:
        nonlocal cur_words, cur_tags
        if cur_words:
            assert len(cur_words) == len(cur_tags)
            current_sentences.append((cur_words, cur_tags))
            stats["kept_sentences_total"] += 1
            cur_words = []
            cur_tags = []

    def flush_article() -> None:
        nonlocal current_doc_id, current_sentences
        flush_sentence()
        if current_doc_id is not None:
            articles.append(Article(doc_id=current_doc_id, sentences=current_sentences))
            current_sentences = []
            current_doc_id = None

    with gzip.open(raw_path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            stats["raw_lines_total"] += 1
            line = raw_line.rstrip("\r\n")

            if not line.strip():
                stats["raw_blank_lines_skipped"] += 1
                continue

            if line.startswith("<") and line.endswith(">"):
                doc_match = DOC_ID_RE.match(line)
                if doc_match:
                    flush_article()
                    current_doc_id = doc_match.group(1)
                    stats["markup_doc_tags"] += 1
                elif line == "<title>":
                    flush_sentence()
                    stats["markup_title_open_tags"] += 1
                elif line == "</title>":
                    flush_sentence()
                    stats["markup_title_close_tags"] += 1
                elif line.startswith("<dateline"):
                    stats["markup_dateline_tags"] += 1
                else:
                    raise ValueError(f"Unexpected markup line: {line!r}")
                continue

            parts = line.split("\t")
            if len(parts) == 2:
                stats["raw_2col_lines"] += 1
                if line == "።\t::":
                    word, tag = "።", "PUNC"
                    stats["fixed_missing_punc_tag"] += 1
                else:
                    stats["dropped_2col_footer_lines"] += 1
                    continue
            elif len(parts) == 3:
                stats["raw_3col_lines"] += 1
                word, tag, _ = parts
            else:
                raise ValueError(f"Unexpected column count ({len(parts)}): {line!r}")

            word = normalize_token(word, stats=stats)
            tag = tag.strip()

            if not word:
                stats["dropped_empty_word_lines"] += 1
                continue
            if not tag:
                stats["dropped_empty_tag_lines"] += 1
                continue

            if word != "።" and word.endswith("።"):
                stats["glued_sentence_end_tokens"] += 1
            if word == "።" and tag != "PUNC":
                stats["full_stops_with_non_punc_tags"] += 1
            if " " in word:
                stats["multiword_tokens"] += 1

            cur_words.append(word)
            cur_tags.append(tag)
            stats["kept_tokens_total"] += 1

            if word.endswith("።"):
                flush_sentence()

    flush_article()
    return articles, stats


def split_articles(
    articles: list[Article],
    seed: int = DEFAULT_SEED,
) -> dict[str, list[Article]]:
    """Split articles 80% / 10% / 10% without leaking any article across subsets."""
    shuffled = list(articles)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    n_train = int(round(0.8 * total))
    n_val = total // 10
    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    # Guard against accidental overlap or missing articles.
    seen_ids = [a.doc_id for subset in splits.values() for a in subset]
    assert len(seen_ids) == len(set(seen_ids)) == total
    return splits


def write_tsv(articles: list[Article], out_path: Path) -> None:
    """Write sentence-level TSV (Sentence ID, Word, POS tag) for one subset."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sent_id = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("Sentence ID\tWord\tPOS tag\n")
        for article in articles:
            for words, tags in article.sentences:
                sent_id += 1
                for w, t in zip(words, tags):
                    assert "\t" not in w and "\n" not in w and "\r" not in w
                    fh.write(f"{sent_id}\t{w}\t{t}\n")


def subset_metrics(articles: list[Article]) -> tuple[dict[str, int], Counter[str]]:
    """Compute exact sentence, token, word-type, and tag counts for a subset."""
    vocab: set[str] = set()
    tag_counts: Counter[str] = Counter()
    n_sentences = 0
    n_tokens = 0

    for article in articles:
        for words, tags in article.sentences:
            n_sentences += 1
            n_tokens += len(words)
            vocab.update(words)
            tag_counts.update(tags)

    summary = {
        "articles": len(articles),
        "sentences": n_sentences,
        "tokens": n_tokens,
        "word_types": len(vocab),
        "tags": len(tag_counts),
    }
    return summary, tag_counts


def run_preprocessing(
    raw_path: Path,
    processed_dir: Path,
    outputs_dir: Path,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Run full preprocessing pipeline and save processed splits, summary, and logs."""
    articles, stats = parse_wic(raw_path)
    splits = split_articles(articles, seed=seed)

    for name, subset in splits.items():
        write_tsv(subset, processed_dir / f"{name}.tsv")

    prep_dir = outputs_dir / "preprocessing"
    prep_dir.mkdir(parents=True, exist_ok=True)

    # Summary table (Train, Validation, Test, Overall)
    summary_rows: list[dict[str, object]] = []
    split_tag_counts: dict[str, Counter[str]] = {}
    for label, key in [("Train", "train"), ("Validation", "val"), ("Test", "test")]:
        metrics, tc = subset_metrics(splits[key])
        split_tag_counts[key] = tc
        summary_rows.append({"Subset": label, **metrics})

    overall_metrics, overall_tags = subset_metrics(articles)
    summary_rows.append({"Subset": "Overall", **overall_metrics})

    summary_path = prep_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["Subset", "articles", "sentences", "tokens", "word_types", "tags"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Tag inventory with counts and percentage shares
    total_tokens = sum(overall_tags.values())
    inventory_path = prep_dir / "tag_inventory.csv"
    with inventory_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["POS Tag", "Train", "Validation", "Test", "Overall", "Share (%)"])
        for tag, count in overall_tags.most_common():
            share = 100.0 * count / total_tokens
            writer.writerow([
                tag,
                split_tag_counts["train"][tag],
                split_tag_counts["val"][tag],
                split_tag_counts["test"][tag],
                count,
                f"{share:.4f}",
            ])

    # Different article IDs can repeat news text. Audit it without changing the split.
    train_text = {tuple(words) for article in splits["train"] for words, _ in article.sentences}
    repeated = [len(words) for article in splits["test"] for words, _ in article.sentences if tuple(words) in train_text]
    stats["test_sentences_repeated_in_train"] = len(repeated)
    stats["test_tokens_in_repeated_sentences"] = sum(repeated)

    log_payload = {
        "seed": seed,
        "token_policy": "Keep each annotated WIC word field as one token, including multiword spans",
        "punctuation_policy": "Keep punctuation with its original WIC tag, usually PUNC",
        "sentence_boundary_policy": "Break at <doc>, <title>, </title>, and word.endswith('።')",
        "normalization_policy": "Strip outer whitespace, Unicode NFC, \\x93->\", strip \\x91, log \\x97, fold ሐ/ኀ->ሀ, ሠ->ሰ, ዐ->አ, ፀ->ጸ",
        "counts": stats,
        "splits": {row["Subset"]: row for row in summary_rows},
    }
    log_path = prep_dir / "preprocessing_log.json"
    log_path.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return log_payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    result = run_preprocessing(
        raw_path=root / "data" / "raw" / "wic.vert.gz",
        processed_dir=root / "data" / "processed",
        outputs_dir=root / "outputs",
        seed=DEFAULT_SEED,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
