"""Shared Amharic text normalization utilities"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterator, MutableMapping

UNK_TOKEN = "<UNK>"
SURFACE_UNK_BUCKETS = (
    "<UNK_NUM>",
    "<UNK_PUNC>",
    "<UNK_YE>",
    "<UNK_PREP>",
    "<UNK_SUFF>",
    "<UNK_OTHER>",
)
MORPH14_UNK_BUCKETS = (
    "<UNK_PUNC>",
    "<UNK_NUMP>",
    "<UNK_NUM>",
    "<UNK_YE_VREL>",
    "<UNK_YE>",
    "<UNK_PREP_CONJ>",
    "<UNK_PREP_VP>",
    "<UNK_PREP>",
    "<UNK_SUB_VP>",
    "<UNK_VN>",
    "<UNK_CONJ_SUFF>",
    "<UNK_PLUR_N>",
    "<UNK_VSUFF>",
    "<UNK_OTHER>",
)
_DIGIT_RE = re.compile(r"[0-9\u1369-\u137c]")
_PUNC_ONLY_RE = re.compile(r"^[\u1360-\u1368\W_]+$", re.UNICODE)

# WIC uses the simplified Ethiopic series ሀ/ሰ/አ/ጸ and omits ሐ, ኀ (except ኋ),
# ሠ, ዐ, and ፀ-ፆ (while writing አመት/አለም for ዓመት/ዓለም). Folding those rare
# homophone series onto WIC's spelling makes 0 changes to WIC itself while
# preventing spurious <UNK> misses on GPAC and user text.
_HOMOPHONE_MAP = str.maketrans({
    # ሐ-series -> ሀ-series (ሗ -> ኋ)
    "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ", "ሗ": "ኋ",
    # ኀ-series -> ሀ-series (keep ኋ intact because WIC uses ኋ directly)
    "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    # ሠ-series -> ሰ-series
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ", "ሧ": "ሷ",
    # ዐ-series -> አ-series (ዓ -> አ to match WIC forms like አመት, አለም, ሰአት)
    "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "አ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
    # ፀ-series -> ጸ-series (0 ፀ-ፆ occurrences in WIC; prevents GPAC misses like ድምፅ)
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
})


def normalize_token(
    token: str,
    stats: MutableMapping[str, int] | None = None,
) -> str:
    """Apply consistent minimal normalization and WIC-matching homophone folding.

    Steps:
    1. Strip outer whitespace.
    2. Apply Unicode NFC normalization.
    3. Handle Windows-1252 control-byte artifacts found in WIC:
       - replace '\\x93' with '"'
       - strip '\\x91'
       - log '\\x97' without altering surrounding letters
    4. Fold Amharic homophones (ሐ/ኀ -> ሀ, ሠ -> ሰ, ዐ -> አ, ፀ -> ጸ).
    """
    cleaned = token.strip()

    nfc = unicodedata.normalize("NFC", cleaned)
    if nfc != cleaned and stats is not None:
        stats["nfc_changed"] = stats.get("nfc_changed", 0) + 1
    cleaned = nfc

    if "\x93" in cleaned:
        if stats is not None:
            stats["control_x93_to_quote"] = stats.get("control_x93_to_quote", 0) + cleaned.count("\x93")
        cleaned = cleaned.replace("\x93", '"')

    if "\x91" in cleaned:
        if stats is not None:
            stats["control_x91_stripped"] = stats.get("control_x91_stripped", 0) + cleaned.count("\x91")
        cleaned = cleaned.replace("\x91", "")

    if "\x97" in cleaned and stats is not None:
        stats["control_x97_logged_untouched"] = stats.get("control_x97_logged_untouched", 0) + cleaned.count("\x97")

    folded = cleaned.translate(_HOMOPHONE_MAP)
    if folded != cleaned and stats is not None:
        stats["homophone_folded"] = stats.get("homophone_folded", 0) + 1

    return folded


def _map_surface6(word: str) -> str:
    """Compact 6-bucket Amharic surface-feature classifier."""
    if _DIGIT_RE.search(word):
        return "<UNK_NUM>"
    if _PUNC_ONLY_RE.match(word):
        return "<UNK_PUNC>"
    if len(word) > 2 and word.startswith(("የሚ", "የተ", "የ")):
        return "<UNK_YE>"
    if len(word) > 2 and word.startswith(("እስከ", "በ", "ለ", "ከ")):
        return "<UNK_PREP>"
    if len(word) > 3 and word.endswith(("ኦች", "ዎች", "ዋል", "አል", "ቸው", "ና")):
        return "<UNK_SUFF>"
    return "<UNK_OTHER>"


def _map_morph14(word: str) -> str:
    """Amharic morphosyntactic 14-bucket classifier separating prepositional numerals,
    relative verbs, subordinate verbs, verbal nouns, plural nouns, and enclitics."""
    if _PUNC_ONLY_RE.match(word):
        return "<UNK_PUNC>"
    w = word.strip('"\'()[]{}/')
    if not w:
        return "<UNK_PUNC>"
    if _DIGIT_RE.search(w):
        if w.startswith(("እስከ", "በ", "ለ", "ከ", "የ", "ወደ", "ስለ")):
            return "<UNK_NUMP>"
        return "<UNK_NUM>"
    if len(w) > 3 and w.startswith(("የሚ", "የማይ", "የም")):
        return "<UNK_YE_VREL>"
    if len(w) > 2 and w.startswith(("የተ", "የ")):
        return "<UNK_YE>"
    if len(w) > 2 and w.startswith(("እስከ", "በ", "ለ", "ከ", "ወደ")):
        if len(w) > 3 and w.endswith(("ና", "ም")):
            return "<UNK_PREP_CONJ>"
        if w.startswith(("በሚ", "ለሚ", "ከሚ", "በማይ", "ለማይ", "ከማይ", "በተ", "ለተ", "ከተ")):
            return "<UNK_PREP_VP>"
        return "<UNK_PREP>"
    if len(w) > 3 and w.endswith(("ና", "ም")):
        return "<UNK_CONJ_SUFF>"
    if len(w) > 3 and w.startswith(("ስለ", "እየ", "ኢየ", "እንድ", "እንዲ", "እንደ", "ሊ", "ሲ", "ቢ", "ካል", "ባል", "ሳል", "ላል", "አይ", "አል")):
        return "<UNK_SUB_VP>"
    if len(w) > 2 and w.startswith(("መ", "ማ")) and not w.endswith(("ነት", "ዊ")):
        return "<UNK_VN>"
    if len(w) > 3 and w.endswith(("ኦች", "ዎች")):
        return "<UNK_PLUR_N>"
    if len(w) > 3 and w.endswith(("ዋል", "አል", "አች", "ችው")):
        return "<UNK_VSUFF>"
    return "<UNK_OTHER>"


def map_unknown_token(word: str, mode: str = "single") -> str:
    """Map an out-of-vocabulary or rare word to <UNK> or a morphological bucket."""
    if mode == "single":
        return UNK_TOKEN
    if mode == "surface6":
        return _map_surface6(word)
    if mode == "morph14":
        return _map_morph14(word)
    raise ValueError(f"Unknown unk_mode: {mode!r}")


_SENTENCE_ENDS = frozenset("።፧፨!?.")
_TERMINAL_CLUSTER = _SENTENCE_ENDS | frozenset("”’»)]}>")
_ABBREV_RE = r"(?:[ዓአ]/ም\.?|አ/አ|ዶ/ር|ት/ቤት|ጠ/ሚ)"
# Dotted initials, calendar abbreviations, and names such as ኤፍ.ንኮዶ.
_DOTTED_RE = r"(?:[ሀ-ፚ]{1,2}\.)+[ሀ-ፚ]\.?(?!\w)|(?:[ሀ-ፚ]|ኤፍ)\.[ሀ-ፚ]+"
# Only keep a slash or decimal point inside a number, as in በ1993/94 or 12.5.
_WORD_RE = r"""(?:[^\s።፣፤፡፧፨?!"'“”‘’«»()\[\]{}<>/;,.]|(?<=\d)[./](?=\d))+"""
_TOKENIZER_RE = re.compile(rf"\w*[0-9፩-፼][ዓአ][./]ም\.?|{_ABBREV_RE}|{_DOTTED_RE}|{_WORD_RE}|\S")


def tokenize_raw_sentence(text: str) -> list[str]:
    """Keep abbreviations and numbers intact and detach surrounding punctuation."""
    prepared = re.sub(r"፡\s*፡", "።", text)
    return [word for token in _TOKENIZER_RE.findall(prepared) if (word := normalize_token(token))]


def raw_sentences(text: str) -> Iterator[list[str]]:
    """Split after tokenization so decimal points and abbreviations stay internal."""
    for line in text.splitlines():
        words = tokenize_raw_sentence(line)
        start = 0
        open_quotes = set()
        ended = False
        for i, word in enumerate(words):
            if ended and word not in _TERMINAL_CLUSTER and word not in open_quotes:
                yield words[start:i]
                start = i
                ended = False
            if word in {'"', "'"}:
                open_quotes.symmetric_difference_update({word})
            if word not in _SENTENCE_ENDS:
                continue
            # WIC sometimes separates the dots in initials (እ . አ . አ).
            ended = not (
                word == "." and start < i < len(words) - 1
                and re.fullmatch("[ሀ-ፚ]", words[i - 1])
                and re.match("[ሀ-ፚ]", words[i + 1])
            )
        if start < len(words):
            yield words[start:]
