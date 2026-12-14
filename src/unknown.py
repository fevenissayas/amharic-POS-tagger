"""Unknown-word observations for the HMM. Only Viterbi selects the output tags."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from typing import Callable, Iterator

import numpy as np

from text_norm import MORPH14_UNK_BUCKETS, SURFACE_UNK_BUCKETS, UNK_TOKEN, map_unknown_token

Mapper = Callable[[str], str]
MORPH25 = MORPH14_UNK_BUCKETS + (
    "<UNK_ADJ>", "<UNK_ADJP>", "<UNK_ADJC>", "<UNK_ADJPC>", "<UNK_VERB_CONJ>",
    "<UNK_M>", "<UNK_PREP_M>", "<UNK_PROGRESSIVE>", "<UNK_YI>", "<UNK_YA>", "<UNK_GERUND>",
)

RULE_BUCKETS = {
    "single": (UNK_TOKEN,),
    "surface6": SURFACE_UNK_BUCKETS,
    "morph14": MORPH14_UNK_BUCKETS,
    "morph25": MORPH25,
}


def rule_mapper(mode: str) -> Mapper:
    return morph25 if mode == "morph25" else partial(map_unknown_token, mode=mode)


def morph25(w: str) -> str:
    """Refine morph14 observations; training counts still determine the tag probabilities."""
    b = map_unknown_token(w, "morph14")
    if len(w) < 3 or b in ("<UNK_NUM>", "<UNK_NUMP>", "<UNK_PUNC>"):
        return b
    prep = w.startswith(("የ", "በ", "ከ", "ለ", "ወደ", "ስለ", "እስከ", "ባለመ", "ባለማ", "ካለመ", "ላለመ"))
    rel = w.startswith(("የተ", "የሚ", "የማይ", "የም"))
    sub = (w.startswith(("እንድ", "ኢንድ", "እንዳ", "ኢንዳ", "እንደ", "ኢንደ", "እንዲ", "ኢንዲ"))
           or w.startswith(("ሊ", "ሲ", "ቢ", "ሳይ", "ሳያ", "ስላ", "ስለሚ", "ስለተ", "ስለማይ", "ወደሚ", "ወደማይ", "እስኪ")))

    # A negative verb ending in ም should not be grouped with a noun plus a conjunction.
    if w.startswith(("አል", "አይ")) and w.endswith("ም"):
        return "<UNK_VSUFF>"
    if w.endswith("ዊና"):
        return "<UNK_ADJPC>" if prep else "<UNK_ADJC>"
    if w.endswith(("ዊ", "ዊው")):
        return "<UNK_ADJP>" if prep else "<UNK_ADJ>"
    if len(w) > 3 and w.endswith(("ና", "ም")):
        if sub or rel or w.startswith(("ያ", "ይ")):
            return "<UNK_VERB_CONJ>"
        if w.endswith("ም"):
            return "<UNK_PREP_M>" if prep else "<UNK_M>"
        return "<UNK_PREP_CONJ>" if prep else "<UNK_CONJ_SUFF>"
    if sub:
        return "<UNK_SUB_VP>"
    if w.startswith(("እየ", "ኢየ", "እያ", "ኢያ")):
        return "<UNK_PROGRESSIVE>"
    if w.endswith(("ነት", "ነትን", "ነቱ", "ቻቸው", "ቹን", "ቹ")) or " " in w:
        return "<UNK_PREP>" if prep else "<UNK_OTHER>"

    # The last three bits approximate vowel order for common Ethiopic series.
    pen, last = (ord(c) % 8 if "ሀ" <= c <= "ፚ" else -1 for c in w[-2:])
    if prep:
        verb = (rel or b == "<UNK_PREP_VP>" or w.endswith(("ትን", "ችው", "በት"))
                or (pen == 1 and w.endswith("ት")) or (pen == 0 and (w.endswith("ው") or last == 0)))
        if verb and not w.endswith(("ች", "ችን")):
            return "<UNK_YE_VREL>" if w.startswith("የ") else "<UNK_PREP_VP>"
        return "<UNK_YE>" if w.startswith("የ") else "<UNK_PREP>"
    if (pen in (3, 7) and w.endswith(("ል", "ሉ"))) or (pen == 0 and w.endswith("ች")):
        return "<UNK_VSUFF>"
    if w.startswith(("ይ", "ያ")):
        return "<UNK_YI>" if w.startswith("ይ") else "<UNK_YA>"
    if b == "<UNK_VN>" and (len(w) < 4 or w.endswith(("ች", "ችን")) or last == 3):
        return "<UNK_OTHER>"
    if w.startswith(("አለመ", "አለማ")):
        return "<UNK_VN>"
    if b == "<UNK_OTHER>":
        if w.endswith("ና"):
            return "<UNK_CONJ_SUFF>"
        if w.startswith(("ባ", "ካ", "ላ")) and len(w) > 4:
            return "<UNK_PREP_VP>"
        if (pen == 0 and w.endswith("ው") and not w.endswith("ቸው")) or (pen, last) == (5, 6):
            return "<UNK_GERUND>"
    return b


def features(word: str, lex: dict[str, str]) -> Iterator[str]:
    """Combine surface cues with evidence from other training forms, not the word's own tag."""
    shape = morph25(word)
    yield shape
    w = re.sub(r"[0-9፩-፼]+", "0", word)
    # Proper affixes only: never include the entire word as a feature.
    for n in range(1, min(4, len(w))):
        yield "^" + w[:n]
        yield w[-n:] + "$"

    if len(word) > 2:
        for n in range(1, min(4, len(word) - 1)):
            for side, stem, affix in (("start", word[n:], word[:n]), ("end", word[:-n], word[-n:])):
                if stem in lex:
                    yield f"relative:{side}:{n}:{lex[stem]}"
                    yield f"affix:{side}:{affix}:{lex[stem]}"
        if word[1:-1] in lex:
            yield f"relative:both:{lex[word[1:-1]]}"
        if " " in word:
            yield f"relative:last_word:{lex.get(word.split()[-1], '-')}"

        # Try the other vowel orders of the same final Ethiopic series.
        if "ሀ" <= word[-1] <= "ፚ":
            last = ord(word[-1])
            variants = (word[:-1] + chr(last - last % 8 + i) for i in range(7) if i != last % 8)
            modes = Counter(lex[v] for v in variants if v in lex)
            if modes:
                yield f"relative:vowel:{modes.most_common(1)[0][0]}"

        preps = ("የ", "በ", "ከ", "ለ", "ስለ", "እስከ", "ወደ")
        for p in preps:
            if word.startswith(p) and len(word) - len(p) >= 2:
                root = word[len(p):]
                modes = Counter(lex[q + root] for q in preps if q != p and q + root in lex)
                if modes:
                    yield f"relative:prep:{modes.most_common(1)[0][0]}"

        if all("ሀ" <= c <= "ፚ" for c in word):
            orders = "".join(str(ord(c) % 8) for c in word)
            yield f"orders:{orders}"
            yield f"first:{word[0]}:{orders[1:]}"
            yield f"last:{orders[:-1]}:{word[-1]}"
            yield f"shape:{shape}:{orders}"

    if len(word) >= 2 and " " not in word:
        # The reverse direction can help when the shorter form itself is rare.
        for p in ("በ", "ለ", "የ", "ከ", "ስለ", "ወደ", "እስከ", "ሲ", "ይ", "ያ", "ተ", "መ", "አ", "እንደ", "እንዲ", "ሊ", "ቢ", "ሳይ", "እየ"):
            if p + word in lex:
                yield f"add_prefix:{p}:{lex[p + word]}"
        for s in ("ም", "ና", "ው", "ን", "ት", "ች", "ውን", "ነት", "ዎች", "ኦች", "ቸው", "ኛ", "ዋ", "ዊ", "ል", "ሉ", "ቱ", "ኛው", "ነቱ", "ኞች"):
            if word + s in lex:
                yield f"add_suffix:{s}:{lex[word + s]}"


@dataclass
class FamilyMapper:
    buckets: list[str]
    lexicon: dict[str, str]
    weights: dict[str, np.ndarray]
    bias: np.ndarray

    def __call__(self, word: str) -> str:
        if map_unknown_token(word, "morph14") == "<UNK_PUNC>":
            return "<UNK_PUNC>"
        scores = self.bias.copy()
        for feature in features(word, self.lexicon):
            if feature in self.weights:
                scores += self.weights[feature]
        # A bucket name describes the evidence, not a constraint on the decoded tag.
        return self.buckets[scores.argmax()]

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Store the fitted mapper alongside the HMM using plain arrays, not pickle."""
        return {
            "family_words": np.array(list(self.lexicon)),
            "family_tags": np.array(list(self.lexicon.values())),
            "family_features": np.array(list(self.weights)),
            "family_weights": np.array(list(self.weights.values())),
            "family_bias": self.bias,
        }

    @classmethod
    def from_arrays(cls, buckets: list[str], arrays: dict[str, np.ndarray]) -> FamilyMapper:
        lexicon = dict(zip(arrays["family_words"].tolist(), arrays["family_tags"].tolist()))
        weights = dict(zip(arrays["family_features"].tolist(), arrays["family_weights"]))
        return cls(buckets, lexicon, weights, arrays["family_bias"])


def fit_family(train, tags: list[str]) -> FamilyMapper:
    """Fit one map on training types, independent of the HMM cutoff and smoothing."""
    ids = {tag: i for i, tag in enumerate(tags)}
    counts = defaultdict(lambda: np.zeros(len(tags)))
    for _, words, labels in train:
        for word, tag in zip(words, labels):
            counts[word][ids[tag]] += 1

    # Sorted tags break ties consistently. Only other forms are probed in features().
    lexicon = {word: tags[row.argmax()] for word, row in counts.items()}
    total = np.ones(len(tags))
    support = Counter()
    votes = defaultdict(lambda: np.zeros(len(tags)))
    for word, row in counts.items():
        # One vote per type, divided among its observed tags.
        share = row / row.sum()
        total += share
        for feature in features(word, lexicon):
            votes[feature] += share
            support[feature] += 1

    # These feature weights affect the observation only, not HMM smoothing.
    prior = total / total.sum()
    weights = {}
    for feature, vote in votes.items():
        if support[feature] >= 5:
            weights[feature] = np.log1p(vote / (3 * prior))
            if feature.startswith("relative:"):
                weights[feature] *= 1.5
    buckets = [f"<UNK_FAMILY_{tag}>" for tag in tags] + ["<UNK_PUNC>"]
    return FamilyMapper(buckets, lexicon, weights, 3 * np.log(prior))
