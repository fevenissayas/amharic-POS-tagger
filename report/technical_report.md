# Amharic Part-of-Speech Tagging Using a Supervised First-Order Hidden Markov Model and Log-Space Viterbi Decoding

## 1. Introduction

### 1.1 Background
Part-of-speech (POS) tagging assigns a grammatical category (noun, verb, adjective, preposition, punctuation, etc.) to each word in a sentence based on both the word itself and its syntactic context. POS tagging is a foundational disambiguation task in Natural Language Processing (NLP) because words frequently belong to multiple syntactic classes depending on surrounding context. Downstream NLP applications, including speech synthesis (disambiguating stress/pronunciation), speech recognition language modeling, information retrieval/stemming, shallow parsing, and named entity extraction, depend directly on accurate POS labels.

For morphologically rich, low-resource languages such as **Amharic**, POS tagging presents distinct challenges. Prefixes (e.g., prepositions `በ-`, `ለ-`, `ከ-`, relativizer `የ-`/`የሚ-`) and suffixes (e.g., plural `-ኦች`/`-ዎች`, possessive pronouns, conjunction clitics `-ና`/`-ም`) combine with verbal and nominal stems to produce a large number of inflected word types, yielding high out-of-vocabulary (OOV) rates when moving across text domains.

### 1.2 Problem Statement
Given an Amharic sentence $W = (w_1, w_2, \dots, w_n)$ and a predefined WIC tagset $T$, the objective is to recover the optimal hidden tag sequence $\hat{T} = (t_1, t_2, \dots, t_n)$ maximizing the joint probability $P(W, T)$ under a supervised first-order Hidden Markov Model (HMM), and to evaluate how well a news-trained Amharic HMM generalizes both within domain (WIC) and out of domain (GPAC).

### 1.3 Objectives
1. Inspect, clean, normalize, and split the vertical-format Walta Information Center (`wic.vert.gz`) corpus at the **article level** (`80%` train / `10%` validation / `10%` test) with full preprocessing audit logs.
2. Estimate initial (π), transition (A), and emission (B) parameters from the training set using Maximum Likelihood Estimation (MLE) with add-α smoothing and rare/unknown-word handling tuned strictly on the validation set.
3. Implement **log-space Viterbi** from scratch using NumPy arrays, verify the scores and backpointers against a hand calculation, and demonstrate `float64` underflow avoidance.
4. Build an integrated CLI and local Web GUI tagger that loads saved parameters from disk without retraining.
5. Evaluate the selected model on held-out WIC articles against a Most-Frequent-Tag (MFT) baseline, apply it to 500 unannotated GPAC sentences and a separate manually annotated sample, and analyze errors in both corpora.

### 1.4 Scope
We estimate the first-order HMM parameters ($\pi, A, B$) by counting events in tagged training sentences and applying add-α smoothing. We compare surface rules for unknown words with a supervised extension that learns from affixes and related training forms. The extension changes the observation for a rare word, not the set of possible tags or the Viterbi recurrence.

---

## 2. Literature Review

### 2.1 Part-of-Speech Tagging Paradigms
Rule-based taggers restrict a word’s candidate tags using a lexicon and grammatical constraints. Transformation-based taggers start from a preliminary labeling and learn corrections. Probabilistic taggers such as HMMs instead score complete sequences. An HMM models the joint probability of words and tags; a discriminative model such as a CRF models the tags conditional on the words.

A most-frequent-tag (MFT) baseline ignores context. It is a useful comparison because it shows how far lexical counts alone can go. Our HMM also changes how rare words are represented, so the difference between systems is not a measure of transitions alone.

### 2.2 Hidden Markov Models and Viterbi Decoding
A first-order HMM models a sentence as a sequence of hidden states $t_1, \dots, t_n \in T$ emitting observed words $w_1, \dots, w_n \in V$ under two simplifying assumptions:
- **First-order Markov assumption:** $P(t_i \mid t_1, \dots, t_{i-1}) = P(t_i \mid t_{i-1})$.
- **Output independence:** $P(W\mid T)=\prod_{i=1}^n P(w_i\mid t_i)$. Given the tags, a word’s emission depends only on its own tag.

The gold tags are visible during supervised training, so we estimate the parameters by counting. At inference the tags are hidden. For a fixed sentence, $P(W)$ is constant across candidate paths, so maximizing $P(T\mid W)$ is equivalent to maximizing $P(W,T)$. Viterbi keeps the best path into each state and follows backpointers to recover the whole sequence.

### 2.3 Prior Amharic POS Tagging Work
[Gambäck et al. (2009), Table 3](https://aclanthology.org/W09-0715.pdf#page=6) evaluated Amharic taggers on WIC using ten-fold cross-validation. Their trigram HMM (TnT) achieved 85.56% with the original ELRC tagset, but accuracy differed sharply between known words (90.00%) and unknown words (52.13%). This motivates reporting the two groups separately.

[Tachbelie, Abate & Besacier (2011), Tables 1–2](https://aflat.org/sites/default/files/files/HLTD201109.pdf#page=4) reported TnT accuracy of 83.49% before segmentation and 91.67% after separating attached morphemes. Segmentation also reduced their inventory from 30 to 16 tags. We instead preserve all 31 labels in our WIC copy and split by article. The different units, tagsets and evaluation splits preclude a direct ranking.

---

## 3. Data and Preprocessing

### 3.1 Raw WIC Format Inspection
Direct inspection of `data/raw/wic.vert.gz` (`204,821` lines total) established the structural layout and formatting anomalies summarized below:

**Structural Markup Summary in `wic.vert.gz`**

| Structural Element | Count / Format | Notes |
| :--- | ---: | :--- |
| Total raw lines | 204,821 | Vertical format (one token or XML-like tag per line) |
| Standard token lines (3-col) | 200,545 | `Word \t POS_tag \t Transliteration` |
| Malformed token lines (2-col) | 16 | Missing POS tag column (`1` punctuation + `15` footers) |
| `<doc id="...">` headers | 1,065 | Sorted chronologically (`mes01a1.htm` to `mia03a1.htm`) |
| `<title>...</title>` blocks | 1,065 + 1,065 tags | Separate opening and closing title tags |
| `<dateline ... />` tags | 1,065 | Article metadata (`4,260` markup lines total) |
| Explicit `<s>` or `</doc>` tags | 0 | Absent in `wic.vert.gz`; boundaries inferred from markup and `።` |

**Malformed Lines and Corpus Artifacts Detected**

| Anomaly / Artifact | Count | Exact Pattern & Handling |
| :--- | ---: | :--- |
| Empty word column | 31 | `\tPUNC\t` (28), `\tV\t` (2), `\tVN\t` (1) → dropped |
| Missing `PUNC` tag (2-col) | 1 | `።\t::` → fixed to `('።', 'PUNC')` |
| Trailing HTML footer numbers (2-col) | 15 | `1\t1` (13), `1 298\t1 298` (1), `75\t75` (1) before `<doc>` → dropped |
| Windows-1252 control bytes | 8 | `\x93` → `"` (2), `\x91` stripped (1), `\x97` logged untouched (5) |
| Tokens ending in an attached `።` | 19 | Kept as supplied; no fabricated sub-token labels |
| Tokens containing spaces | 5,438 | Spans such as `ስህፈት ቤት` and `በአዲስ አበባ` retained as one token |

### 3.2 Preprocessing & Logged Counts
1. **Sentence boundaries:** With no explicit sentence tags, infer boundaries at `<doc>`, `<title>`, `</title>` and tokens ending in `።`. Never count transitions across those boundaries.
2. **Punctuation:** Retain punctuation with its original WIC label, usually `PUNC` (6.87% of all tokens). Five standalone `።` carry other labels and are not relabeled.
3. **Malformed Line Handling:**
   - Fixed `'።\t::' → ('።', 'PUNC')` (`1` fix); dropped `31` empty-word lines and `15` stray footer numbers (`46` drops total).
   - Left the `19` glued `።` tokens intact without fabricating sub-token gold labels, logging them for error analysis.
4. **Normalization & Homophone Folding:**
   - Stripped outer whitespace and applied Unicode NFC normalization (`0` WIC tokens changed).
   - Replaced Windows-1252 `\x93 → "` (`2`), stripped `\x91` (`1`), and logged `\x97` untouched (`5`).
   - Folded `ሐ/ኀ → ሀ` (keeping `ኋ`), `ሠ → ሰ`, `ዐ → አ` (including `ዓ → አ`), and `ፀ → ጸ`. This changed no WIC tokens, but maps raw spelling variants such as `ዓመት` to WIC’s `አመት`.
5. **Article-Level Split (`seed = 42`):** Shuffled the `1,065` unique article IDs and partitioned `80% / 10% / 10%` (`852 / 106 / 107` articles) into `train.tsv`, `val.tsv`, and `test.tsv` (`Sentence ID`, `Word`, `POS tag`).

No article ID occurs in more than one split. However, [10 test sentences (189 tokens)](../outputs/preprocessing/preprocessing_log.json) repeat the exact word sequences of sentences in other training articles. We retained the fixed split, so the test measures performance on held-out articles, not exclusively new text.

### 3.3 Corpus Summary & Tag Inventory

| Subset | Articles | Sentences | Tokens | Word Types | Unique Tags |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train (80%)** | 852 | 6,447 | 160,153 | 29,409 | 31 |
| **Validation (10%)** | 106 | 771 | 19,151 | 7,112 | 29 |
| **Test (10%)** | 107 | 852 | 21,211 | 7,514 | 29 |
| **Overall** | **1,065** | **8,070** | **200,515** | **33,910** | **31** |

All `31` original WIC POS tags appear in Training (`PREPC`: 5 and `INT`: 2 do not appear in Validation or Test). Top tags overall (`outputs/preprocessing/tag_inventory.csv`): `N` (`71,283`, 35.55%), `NP` (`33,456`, 16.69%), `VP` (`15,411`, 7.69%), `PUNC` (`13,783`, 6.87%), `V` (`12,535`, 6.25%), `ADJ` (`8,925`, 4.45%), and `VREL` (`7,481`, 3.73%).

---

## 4. Method

### 4.1 Parameter Estimation & Add-α Smoothing
The training set contributes 6,447 sentence starts, 160,153 emissions and 153,706 within-sentence transitions (tokens minus sentences). Initial counts estimate how often each tag starts a sentence. Transition counts estimate which tag follows a given tag, excluding positions without a successor. Emission counts estimate which words a tag generates, not which tag a word takes. We add the same $\alpha$ to each possible outcome before normalizing:

$$\pi_\alpha(t) = \frac{C(\text{sentences starting with } t) + \alpha}{C(\text{sentences}) + \alpha |T|}$$

$$A_\alpha(t' \to t) = \frac{C(t', t) + \alpha}{C(t', \cdot) + \alpha |T|}$$

$$B_\alpha(t, w) = \frac{C(t, w) + \alpha}{C(t) + \alpha(|V| + |U|)}$$

Here $|T| = 31$, $|V|$ counts distinct training words occurring more than $k$ times, and $|U|$ counts the reserved unknown-word symbols. The selected model has 7,978 known words and 32 reserved symbols, so each row of $B$ covers 8,010 observations.

### 4.2 Unknown-Word Handling & Validation Tuning
We used **Morph25 with learned affixes and word families**. The saved model calls this mapping `family`. Words seen at least three times in training keep their own emission entries. For rarer words and words never seen in training, the model combines a Morph25 class with evidence from the word’s spelling and related training forms. It then selects **one** observation for the HMM.

#### Morph25 spelling rules

[Morph25](../src/unknown.py) groups words into **25 classes** based on prefixes, endings and vowel patterns. These classes describe how a word looks, not its final POS tag. When patterns overlap, the order of the rules matters. For example, `አይገኝም` matches the negative verb pattern `አይ…ም` before the general rule for words ending in `ም`.

- **Numbers and punctuation (3):** `<UNK_NUM>` covers tokens containing an ASCII digit or Ethiopic numeral, including mixed forms such as `88ኛ`. If the token starts with `በ`, `ለ`, `ከ`, `የ`, `እስከ`, `ወደ` or `ስለ`, it gets `<UNK_NUMP>` instead (e.g. `ከ350`). Tokens made up of punctuation or symbols get `<UNK_PUNC>` (e.g. `።`).
- **Relative and prepositional forms (4):** `<UNK_YE_VREL>` marks relative-verb patterns such as `የሚ-`, `የማይ-` and `የተ-` (e.g. `የሚገኙ`), while `<UNK_YE>` covers other `የ-` forms such as `የልማት`. Other prefixed forms are divided into verb-like `<UNK_PREP_VP>` (`በሚገኙ`) and general `<UNK_PREP>` (`ከምቹ`).
- **Verb forms (7):** `<UNK_SUB_VP>` covers subordinate patterns (`ሲሆን`), `<UNK_PROGRESSIVE>` progressive forms (`እየተሰራ`), `<UNK_VN>` verbal nouns (`መስጠት`) and `<UNK_GERUND>` gerund-like endings (`ጀምሮ`). `<UNK_VSUFF>` covers verb endings and negative forms (`አይገኝም`). `<UNK_YI>` and `<UNK_YA>` capture remaining `ይ-` and `ያ-` patterns (`ይሰጥ`, `ያለው`).
- **Adjective forms (4):** `<UNK_ADJ>` and `<UNK_ADJP>` distinguish endings such as `-ዊ` or `-ዊው` without and with a prefix (`ዘመናዊ`, `በዘመናዊ`). With `-ዊና`, the corresponding classes are `<UNK_ADJC>` (`ዘመናዊና`) and `<UNK_ADJPC>` (`በዘመናዊና`).
- **Attached conjunctions (5):** `<UNK_VERB_CONJ>` covers verb-like forms ending in `-ና` or `-ም` (`የሚገኙትና`). For other patterns, `<UNK_CONJ_SUFF>` and `<UNK_PREP_CONJ>` distinguish `ልማትና` from `የልማትና`. The corresponding classes for `-ም` are `<UNK_M>` (`ህዝብም`) and `<UNK_PREP_M>` (`በዚህም`).
- **Plurals and other forms (2):** `<UNK_PLUR_N>` covers plural patterns such as `-ኦች` and `-ዎች` (`ስራዎች`). `<UNK_OTHER>` is the fallback (`ልማት`).

#### How the learned mapping uses Morph25

The `family` mapping uses the Morph25 class as one clue. From the tagged training words, it learns which tags tend to occur with each class, prefix, suffix and syllable pattern. We use prefixes and suffixes of one to three characters, always shorter than the word itself. We also look for related words in the training vocabulary by adding, removing or exchanging affixes or changing the final vowel.

Consider `ከምቹ` in validation sentence 5. It never appeared in training. Morph25 assigns `<UNK_PREP>` because of `ከ-`. Removing that prefix reveals `ምቹ`, which appeared 20 times as `ADJ` and five times as `N`. The mapper uses the relative’s most frequent tag, `ADJ`, as another clue and selects `<UNK_FAMILY_ADJP>`. Viterbi then predicts `ADJP` in this sentence. We keep `ከምቹ` as one token throughout.

Each distinct training form, including rare forms, contributes one vote to each of its features, divided according to its observed tags. For `ምቹ` that means 0.8 for `ADJ` and 0.2 for `N`. We retain features supported by at least five distinct training forms.

For a candidate class indexed by tag $t$, let $p_t$ be its share of training-form votes after adding one vote per tag, and $v_{f,t}$ the votes for $t$ among forms with feature $f$. The class score is

$$s_t(w) = 3\ln p_t + \sum_{f \in F(w)} \lambda_f \ln\left(1 + \frac{v_{f,t}}{3p_t}\right).$$

Here $F(w)$ contains the retained features. We give features marked `relative` a weight of 1.5 and all others a weight of 1. These weights and the factor 3 are choices for grouping words, not the HMM smoothing parameter.

**From 25 spelling classes to 32 unknown symbols.** For each word outside the retained vocabulary, the highest score selects one of 31 tag-based symbols. Punctuation goes directly to `<UNK_PUNC>`. These 32 symbols occupy the unknown-word columns of the emission matrix. Their names do not force a tag. For instance, in validation sentence 7, `ተወልደ` mapped to `<UNK_FAMILY_V>`, but Viterbi correctly chose `N`. Each training token contributes one emission count under its gold tag, and Viterbi still considers all 31 tags.

Two ideas informed this design. [Brants (2000), §2.3](https://aclanthology.org/A00-1031.pdf#page=2) uses endings of infrequent words to estimate how unknown words behave. [Mikheev (1997), §3.1](https://aclanthology.org/J97-3003.pdf#page=7) learns affix rules from pairs of related dictionary entries. We adapted these ideas to Amharic. The Morph25 rules, support threshold and scoring weights are our choices, not parameters taken from either paper.

**Selected validation results (11 of 50 combinations).** The table shows all ten settings for Morph25 with learned affixes and word families (`family`), plus Morph25 alone (`morph25`) at the selected threshold and smoothing value. The [full validation results](../outputs/hmm/validation_tuning.csv) cover five mappings, two thresholds and five smoothing values. Macro F1 averages over all 31 WIC tags.

| UNK Mode | $k$ | $\alpha$ | Known types | Val Overall Acc | Val Known Acc | Val Unknown Acc | Val Macro F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `morph25` | 2 | 0.0001 | 7,978 | 87.94% | 90.76% | 77.81% | 0.6286 |
| `family` | 1 | 1.0 | 12,279 | 85.33% | 86.53% | 79.99% | 0.4876 |
| `family` | 1 | 0.1 | 12,279 | 88.49% | 89.87% | 82.28% | 0.5911 |
| `family` | 1 | 0.01 | 12,279 | 88.84% | 90.22% | 82.68% | 0.6347 |
| `family` | 1 | 0.001 | 12,279 | 88.88% | 90.24% | 82.79% | 0.6573 |
| `family` | 1 | 0.0001 | 12,279 | 88.86% | 90.22% | 82.79% | 0.6704 |
| `family` | 2 | 1.0 | 7,978 | 86.40% | 88.09% | 80.31% | 0.5130 |
| `family` | 2 | 0.1 | 7,978 | 88.78% | 90.56% | 82.38% | 0.6030 |
| `family` | 2 | 0.01 | 7,978 | 88.99% | 90.74% | 82.69% | 0.6403 |
| `family` | 2 | 0.001 | 7,978 | 89.01% | 90.76% | 82.71% | 0.6627 |
| **`family`** | **2** | **0.0001** | **7,978** | **89.03%** | **90.78%** | **82.74%** | **0.6830** |

#### Choice of threshold and smoothing
We selected **`family`, $k=2$, $\alpha=0.0001$** by validation token accuracy: 17,050 of 19,151 tags were correct (89.03%). At this threshold, $\alpha=1$ adds 8,010 pseudo-counts to each emission denominator but only 31 to each transition row and the initial distribution. This can overwhelm rare tags such as `VC` (152 training tokens). The two smallest smoothing values differed by only four correct predictions.

Raising $k$ from 1 to 2 moves 661 validation tokens from known to unknown. To measure what the learned features add to Morph25, we compared the rules alone with the full mapping at the same $k=2$ and $\alpha=0.0001$. The full mapping got 3,441 of 4,159 unknown tokens right, compared with 3,236 for the rules alone. That accounts for 205 of the 208 additional correct predictions. These are selection results, not test scores.

![HMM Transition Matrix Heatmap](../outputs/hmm/A_heatmap.png)

### 4.3 Log-Space Viterbi Decoding & Complexity
We implemented Viterbi from scratch in **natural log-probability space** (`V_1(t) = log π(t) + log B(t, w_1)`, `V_i(t) = max_{t'} [V_{i-1}(t') + log A(t'→t)] + log B(t, w_i)`, `bp_i(t) = argmax_{t'} [...]`, `t_n* = argmax_t V_n(t)`, and backtracking `t_{i-1}* = bp_i(t_i*)`). Adding log probabilities instead of multiplying probabilities avoids numerical underflow.

For $n$ tokens and a tagset $T$, decoding takes $O(n \cdot |T|^2)$ time. The score and backpointer tables use $O(n \cdot |T|)$ space. At each step, NumPy also forms a temporary $|T| \times |T|$ matrix of scores for all previous and current tag pairs. These matrices are not saved across the sentence, so peak working memory is $O(n \cdot |T| + |T|^2)$, excluding the model.

- **Underflow demonstration:** On validation sentence `#581` (61 tokens), the probability product is `4.181e-189` and the log score is `−433.7581`. For a synthetic 110-token stress test, we removed the last mark of `#581` and appended validation sentence `#611`. The product for the winning path becomes **0.0** in `float64`, while the sum of logs remains **−781.9789**. This is a numerical test, not a new training or evaluation sentence.

### 4.4 Worked Example (Compact 3-Tag Sentence)
For the three words and final punctuation in `ልጁ መጽሐፍ አነበበ ።`, we use a small **teaching HMM** with three states. Its parameters below are defined for hand calculation, not extracted from the 31-tag WIC model.

**Initial Probabilities (π)**

| Tag $t$ | $\pi(t)$ |
| :--- | ---: |
| `N` | 0.70 |
| `V` | 0.25 |
| `PUNC` | 0.05 |

**Transition Matrix (A(t′ → t))**

| From $t'$ \ To $t$ | `N` | `V` | `PUNC` |
| :--- | ---: | ---: | ---: |
| `N` | 0.40 | 0.45 | 0.15 |
| `V` | 0.15 | 0.15 | 0.70 |
| `PUNC` | 0.60 | 0.30 | 0.10 |

**Emission Matrix (B(t, w))**

| Tag $t$ \ Word $w$ | `ልጁ` | `መጽሐፍ` | `አነበበ` | `።` | `<UNK>` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `N` | 0.35 | 0.40 | 0.10 | 0.05 | 0.10 |
| `V` | 0.10 | 0.15 | 0.60 | 0.05 | 0.10 |
| `PUNC` | 0.02 | 0.02 | 0.02 | 0.90 | 0.04 |

**Viterbi Score Matrix ($V$, log space) & Backpointers (`bp`)**

| Tag | $i=1$ (`ልጁ`) | $i=2$ (`መጽሐፍ`) | $bp_2$ | $i=3$ (`አነበበ`) | $bp_3$ | $i=4$ (`።`) | $bp_4$ |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | :--- |
| `N` | **-1.406497** | **-3.239079** | `N` | -6.457954 | `N` | -9.441264 | `V` |
| `V` | -3.688879 | -4.102125 | `N` | **-4.548412** | `N` | -9.441264 | `V` |
| `PUNC` | -6.907755 | -7.215640 | `N` | -8.370823 | `V` | **-5.010447** | `V` |

The first column contains the initial scores. For example, $V_1(N)=\ln(0.70\times0.35)=-1.406497$. Each later column compares three predecessors. For `መጽሐፍ` ending in `N`, the incoming products are $0.245\times0.40$, $0.025\times0.15$ and $0.001\times0.60$. The first is largest, so $bp_2(N)=N$ and $V_2(N)=\ln(0.098\times0.40)=-3.239079$.

| Step | Result |
| :--- | :--- |
| Final argmax | max(−9.441264, −9.441264, **−5.010447**) gives `PUNC` |
| Backtrack | PUNC₄ → V₃ → N₂ → N₁ |
| Tagged sentence | `ልጁ/N መጽሐፍ/N አነበበ/V ።/PUNC` |
| Joint probability | (0.70 × 0.35)(0.40 × 0.40)(0.45 × 0.60)(0.70 × 0.90) = **0.00666792** |

[Decoder output](../outputs/viterbi/demos_and_underflow.json) records these tables and the reverse path. The verification checks every score to six decimal places, every backpointer, the winning tags and the log probability.

### 4.5 Integrated Tagger Architecture
The CLI and local Web GUI load the HMM and the fitted word-family mapping from [the saved model](../models/hmm_model.npz) without retraining. Both mark unknown words and show their emission symbols. For multi-sentence input, Viterbi starts each sentence from the initial tag distribution. The total log score is the sum of the sentence scores. The [five non-WIC demonstrations](../outputs/tagger/demo_5_sentences.md) use the same raw tokenizer as the automatic GPAC tagger. It preserves common abbreviations, decimals and slash-separated numbers like `በ1993/94`, separates surrounding punctuation and applies the normalization from §3.2.

WIC supplies token boundaries that cannot always be inferred from raw text. For example, WIC sometimes treats `በአዲስ አበባ` as one token, while demo 4 splits it into two. WIC accuracy measures tagging with the supplied boundaries, not end-to-end segmentation.

---

## 5. Results

### 5.1 WIC Test Set Evaluation & Baseline Comparison
We selected the model settings on validation and evaluated the final HMM on 852 WIC test sentences. The test split was used more than once.

Full MFT chooses the most frequent training tag for each word, breaks ties alphabetically and uses `N` for unseen words. Vocabulary-matched MFT also defaults to `N` for words that the HMM treats as rare.

| System | Overall Acc | Known Acc | Unknown Acc | Macro F1 (all 31) | Macro F1 (active 30) | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HMM + Viterbi (`family`, `k=2`, `α=0.0001`)** | **88.71%** | 90.01% | **83.83%** | **0.6638** | **0.6860** | **0.8864** |
| Full MFT (frequency ≥ 1) | 82.21% | 90.05% | 27.74% | 0.5531 | 0.5715 | 0.8150 |
| Vocabulary-matched MFT (frequency ≥ 3) | 77.68% | 91.02% | 27.73% | 0.5069 | 0.5238 | 0.7656 |

We use all 31 WIC tags for the main macro F1 comparison, assigning zero to undefined scores. The [active-tag comparison](../outputs/evaluation/baseline_comparison.csv) uses the same 30 tags for all three systems: the 29 in the test annotations plus `PREPC`, which the HMM predicted once. Only `INT` was absent from both the annotations and all predictions.

**Matched comparison.** Full MFT treats 2,671 tokens as unknown. The HMM and vocabulary-matched MFT also include 1,081 tokens seen once in training and 719 seen twice. The [frequency breakdown](../outputs/evaluation/results.json) compares the same positions:

| Word frequency in training | Test tokens | HMM correct | Full MFT correct |
| :--- | ---: | ---: | ---: |
| Never seen | 2,671 | 2,192 (82.07%) | 741 (27.74%) |
| Once | 1,081 | 924 (85.48%) | 862 (79.74%) |
| Twice | 719 | 632 (87.90%) | 598 (83.17%) |
| Three or more | 16,740 | 15,068 (90.01%) | 15,236 (91.02%) |

The HMM tagged **18,816 of 21,211 tokens correctly**, 1,379 more than full MFT (+6.50 percentage points). It gained 1,451 on unseen words and 96 on words seen once or twice, but lost 168 on words seen at least three times.

Full MFT’s known accuracy rises from 90.05% to 91.02% when we exclude words seen only once or twice. On the remaining 16,740 tokens, the most frequent tag was correct in [298 cases where Viterbi was wrong](../outputs/evaluation/wic_errors.tsv). Viterbi corrected 130 MFT errors. Section 5.4 illustrates the difference with `ሲሆን`.

### 5.2 Per-Tag Performance & Confusion Matrix
We scored all **21,211 WIC test tokens** (16,740 known and 4,471 unknown). **Support** counts how often a tag occurs in the gold annotations, not how often the model predicts it. For example, 7,542 test tokens are labeled `N`. The model identified 94.83% of them (recall), and 95.59% of its `N` predictions were correct (precision).

The table shows the eight highest and seven lowest F1 scores among tags with test support. The [full per-tag results](../outputs/evaluation/per_tag_metrics.csv) include all 31 tags.

| Group | Tag | Support (gold tokens) | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Strongest** | `PUNC` | 1,431 | 0.9986 | 0.9965 | 0.9976 |
| **Strongest** | `N` | 7,542 | 0.9559 | 0.9483 | 0.9521 |
| **Strongest** | `NUMCR` | 607 | 0.9168 | 0.9621 | 0.9389 |
| **Strongest** | `NUMP` | 269 | 0.8958 | 0.9591 | 0.9264 |
| **Strongest** | `PREP` | 638 | 0.8852 | 0.9185 | 0.9015 |
| **Strongest** | `V` | 1,326 | 0.9061 | 0.8808 | 0.8933 |
| **Strongest** | `NC` | 474 | 0.8466 | 0.9430 | 0.8922 |
| **Strongest** | `NP` | 3,480 | 0.8683 | 0.8980 | 0.8829 |
| **Weakest** | `ADV` | 305 | 0.6259 | 0.5541 | 0.5878 |
| **Weakest** | `NUMC` | 4 | 0.6667 | 0.5000 | 0.5714 |
| **Weakest** | `VC` | 19 | 0.5294 | 0.4737 | 0.5000 |
| **Weakest** | `NUMPC` | 9 | 0.5000 | 0.3333 | 0.4000 |
| **Weakest** | `ADJPC` | 6 | 0.2000 | 0.5000 | 0.2857 |
| **Weakest** | `PRONPC` | 7 | 0.2500 | 0.1429 | 0.1818 |
| **Weakest** | `UNC` | 15 | 0.1538 | 0.1333 | 0.1429 |

A rare tag can have a large change in F1 from just one prediction. For example, `NUMC` occurs only four times. For the more frequent `VP`, recall is 0.7228: the model often chose `VREL` or `NP` instead. Both the [row-normalized CSV](../outputs/evaluation/confusion_matrix_norm.csv) and heatmap include all 31 tags. Rows with no gold instances contain zeros.

**Five most frequent directed confusions** (ranked by [raw counts](../outputs/evaluation/results.json), with percentage of the gold row):

1. `VP → VREL`: 164 (10.70% of gold `VP`)
2. `VP → NP`: 133 (8.68%)
3. `N → ADJ`: 121 (1.60%)
4. `NP → VP`: 109 (3.13%)
5. `ADJ → N`: 93 (10.46%)

![WIC Test Confusion Matrix](../outputs/evaluation/confusion_matrix.png)

### 5.3 GPAC Application & Manual Evaluation
**Automatic application.** The [GPAC corpus](https://doi.org/10.3390/info12010020) is untagged. We sampled 50 evenly spaced 120,000-byte windows, normalized doubled `፡` to `።`, removed partial window edges and split on `።`, `!`, `?` or line breaks. We kept sentences with 6–35 tokens including punctuation, a final `።`, `!` or `?`, and no replacement character (`U+FFFD`).

For the language check only, we excluded standalone tokens from a fixed list: `። ፣ ፤ ፡ ! ? " ' ( ) / -`. At least four tokens had to remain, and at least 80% of them had to contain a character in the Ethiopic block (`U+1200–U+137F`). This list does not cover all punctuation: `፥`, for example, counts as Ethiopic.

For sampling, we kept numeric slashes separate to match the original annotations (e.g., `15 / 2009` in sentence 25). Deduplication yielded 22,950 candidates. We shuffled with seed 42 and selected 500, replacing any overlap with the fixed manual sample using the next eligible candidate. We then tokenized the 500 raw sentences for tagging without changing the manual annotations. All 525 selected sentences (500 automatic and 25 manual) also met the 80% threshold when we rechecked them excluding all punctuation-only tokens.

The [automatic output](../outputs/gpac/gpac_500_tagged.tsv) has **7,799 tokens, of which 3,505 (44.94%) are unknown** to the model. Examples include `?` (35), `(` (28), `ብዬ` (7) and `እኔ` (6). The [statistics](../outputs/gpac/gpac_stats.json) describe vocabulary coverage, not accuracy. These 500 sentences do not have reference tags.

**Manual annotation.** We worked in two groups to tag the same [25 GPAC sentences](../outputs/gpac/gpac_manual_25.tsv):

- **Group 1** (`Annotator_Tag`): Feven Issayas, Eyasu Getaneh and Dagmawi Kassa.
- **Group 2** (`annotator_Tag_2`): Abel Tesfa and Abenezer Solomon.

The groups agreed on 413 of 421 tokens (98.10%; Cohen’s κ = 0.9782). We resolved the eight disagreements to produce the final reference tags.

**Manual evaluation.** Against those tags, the [HMM scored](../outputs/gpac/gpac_manual_eval.json) **352/421 correct (83.61%)** and **0.6695 macro F1** across 26 active tags. Accuracy was 225/248 (90.73%) on known words and 127/173 (73.41%) on unknown words.

Both sets contained unseen sentences, but unknown words were nearly twice as common in the GPAC sample as in the WIC test set (41.09% vs. 21.08%). The HMM also tagged them less accurately (73.41% vs. 83.83%). The 25 sentences are too few to estimate accuracy for GPAC as a whole.

### 5.4 Error Analysis & Improvement Suggestions

The [error analysis](../outputs/error_analysis/error_analysis.md) examines eight examples. The [WIC error table](../outputs/evaluation/wic_errors.tsv) lists all 2,395 HMM errors.

**Known words and context.** Of the 1,672 errors on known test tokens, 1,506 involved a word with multiple training tags. In WIC #38, both systems tagged `ውጭ` as a noun in `ከቁጥጥር ውጭ`, where the annotation was `PREP`. In #473, the model chose `AUX` for `ሲሆን` rather than `VP`. Although `ሲሆን` occurs 165 times as `VP` and only 20 times as `AUX`, it accounts for a larger share of all `AUX` tokens (20/800) than of all `VP` tokens (165/12,433). The HMM scores the word given the tag, not the reverse.

**Transition probabilities.** In #473, the punctuation after `ሲሆን` also favors `AUX`. The model assigns a probability of 0.6025 to `AUX → PUNC`, compared with 0.0323 for `VP → PUNC`. Both the emission and the transition favor the wrong tag in this sentence.

**Rare words and tags.** In WIC #1, the unseen verbal noun `መሟገት` received `N` instead of `VN`. In #118, `ተተክሎና` received `NC` instead of the less frequent `VC`. A shared ending alone cannot tell us whether the attached conjunction follows a noun or a verb. For `family` at $k=2$, reducing $\alpha$ from 1 to 0.0001 raised validation accuracy from 86.40% to 89.03%. We varied the smoothing of $\pi$, $A$ and $B$ together, so this comparison cannot isolate one distribution.

**Domain and token boundaries.** In manual GPAC #1, `አለች` mapped to `<UNK_FAMILY_V>`, yet Viterbi chose `NP` rather than the gold `V`. A bucket does not force the output. In #8, `ቀደም` and `ሲል` are separate tokens, whereas WIC often treats the expression as one. This changes the evidence available to the model.

---

## 6. Conclusion

The first-order HMM achieved **88.71% WIC test accuracy**, compared with **82.21% for full MFT**. Its advantage came from rare and unseen words. On words seen at least three times in training, full MFT was more accurate. The **83.61%** result on 25 manually annotated GPAC sentences illustrates why vocabulary coverage matters when applying the model outside WIC news.

For future work, we would collect more labeled contexts for ambiguous forms, review repeated sentences with conflicting labels and test a tagger that can use neighboring words directly. A first-order HMM considers the full path through tag transitions, but it cannot learn a separate transition just for a particular pair of words.

## References

- Fantahun B. *Parts of Speech Tagging and Sequence Labeling*. NLP Chapter 4, Addis Ababa University.
- Jurafsky, D. & Martin, J. H. (2023). *Speech and Language Processing*, third-edition draft, January 7, Chapter 8, §8.4.
- Gambäck, B., Olsson, F., Argaw, A. A. & Asker, L. (2009). [Methods for Amharic Part-of-Speech Tagging](https://aclanthology.org/W09-0715/). *First Workshop on Language Technologies for African Languages*, 104–111.
- Tachbelie, M. Y., Abate, S. T. & Besacier, L. (2011). [Part-of-Speech Tagging for Under-Resourced and Morphologically Rich Languages – The Case of Amharic](https://aflat.org/sites/default/files/files/HLTD201109.pdf). *Human Language Technology for Development*, 50–55.
- Brants, T. (2000). [TnT: A Statistical Part-of-Speech Tagger](https://aclanthology.org/A00-1031/). *Sixth Applied Natural Language Processing Conference*.
- Mikheev, A. (1997). [Automatic Rule Induction for Unknown-Word Guessing](https://aclanthology.org/J97-3003/). *Computational Linguistics*, 23(3).
- Gereme, F. et al. (2021). [Combating Fake News in “Low-Resource” Languages: Amharic Fake News Detection Accompanied by Resource Crafting](https://doi.org/10.3390/info12010020). *Information*, 12(1), 20.
