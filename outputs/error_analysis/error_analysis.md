# Error Analysis (WIC Test Set & GPAC)

These eight errors come from the validation-selected HMM (Morph25, learned affixes and word families; $k=2$, $\alpha=0.0001$). The [WIC error log](../evaluation/wic_errors.tsv) and [GPAC mismatches](../gpac/gpac_manual_eval.json) record the model’s actual predictions. Positions start at 1 and include punctuation. We show GPAC words after normalization, so the spelling `ድምፅ` in the manual file appears as `ድምጽ` here. We used the [supplied WIC boundaries](../../data/processed/test.tsv) and the [adjudicated GPAC labels](../gpac/gpac_manual_25.tsv).

The [saved model](../../models/hmm_model.npz) supplies the probabilities below. A bucket such as `<UNK_FAMILY_V>` is an observation, not a forced tag. Viterbi chooses the best complete path.

---

## 1. Ambiguous Known Words Depending on Context
- **Source:** WIC Test Sentence `#38`
- **Sentence:** `በመሆኑም በርካታ ሰዎች በበሽታው ሊጠቁ የሚችሉ ቢሆንም ከቁጥጥር ውጭ ሊወጣና ሊያሰጋ እንደማይችል ከፍተኛ ባለሙያው አመልክተዋል ።`
- **Target word:** `ውጭ` (known word, position 9)
- **Gold tag:** `PREP` | **Predicted tag:** `N` (both HMM and MFT)
- **Likely cause:** In `ከቁጥጥር ውጭ` (“out of control”), WIC labels `ውጭ` as `PREP`. The word appears more often as `N` than `PREP` in training (16 vs 2), but $B$ divides by each tag’s smoothed total: the emission actually favors `PREP` (0.000456 vs 0.000281). The much stronger transition from `NP` to `N` (0.5408 vs 0.0451 to `PREP`) outweighs that advantage.

- **Source:** WIC Test Sentence `#115`
- **Sentence:** `በመሆኑም መሳሪያው የባንኩን አሰራር ወደ ላቀ ደረጃ ለማድረስና የአለማቀፍ የባንክ አሰራሮችን በተሟላ ሁኔታ ለመተግበር ጉልህ አስተዋጾ እንደሚያበረክት ባንኩ አመልክቷል ።`
- **Target word:** `ደረጃ` (known word, position 7)
- **Gold tag:** `ADJ` | **Predicted tag:** `N`
- **Likely cause:** Training contains 312 instances of `ደረጃ/N` and just one of `ደረጃ/ADJ`. Here both the emission and the transition from the preceding prediction `ላቀ/N` favor `N`.

---

## 2. Unknown Words from Rich Amharic Morphology
- **Source:** WIC Test Sentence `#1`
- **Sentence:** `ለመብቱ መከበር በዋናነት መሟገት ያለበት ህዝቡ መሆኑን ፍትህ ሚኒስትሩ ገለጹ ።`
- **Target word:** `መሟገት` (`<UNK_FAMILY_N>`, position 4)
- **Gold tag:** `VN` | **Predicted tag:** `N`
- **Likely cause:** This form never appeared in training. The initial `መ-` led the Morph25 rules to suggest a verbal noun, but the learned mapper also considered affixes and related forms. It chose a noun-like bucket. That bucket has a much higher emission probability under `N` (0.0975) than under `VN` (0.0080), and the preceding `NP` also favors `N`.

---

## 3. Domain Shift from WIC News to GPAC
- **Source:** Manual GPAC Sentence `#1`
- **Sentence:** `አለች ነገሩን እንዳልሰማችው ላይሆን ፤ ሰምታ እንደናቀችው በሚያሳይ የእልህኝነት ድምጽ ።`
- **Target word:** `አለች` (`<UNK_FAMILY_V>`, position 1)
- **Gold tag:** `V` | **Predicted tag:** `NP`
- **Likely cause:** This narrative sentence opens with “she said”, a form absent from WIC training. The bucket favors `V`, but news sentences in WIC start much more often with `NP` than with `V` ($\pi$ of 0.4588 vs 0.0047). The next prediction is `N`, and `NP → N` is also more probable than `V → N` (0.5408 vs 0.0479). Together these factors outweigh the emission advantage for `V`.

Unknown words account for 173 of 421 tokens (41.09%) in the [manual GPAC sample](../gpac/gpac_manual_eval.json), compared with 4,471 of 21,211 (21.08%) in [WIC test](../evaluation/results.json). Accuracy on those words was 73.41% on GPAC and 83.83% on WIC. The vocabulary difference helps explain the gap, but 25 sentences cannot represent all of GPAC.

---

## 4. Rare Tags with Few Training Examples
- **Source:** WIC Test Sentence `#118`
- **Sentence:** `መሳሪያው በተጠቀሱት ቦታዎች ተተክሎና ትቅም ላይ ውሎ የሚያሳየው ውጤት ተገምግሞ በሌሎቹ የከተማዋ ክፍሎችና በክልሎች የማስፋፋት ስራ እንደሚቀጥል ባንኩ አመልክቷል ።`
- **Target word:** `ተተክሎና` (`<UNK_FAMILY_NC>`, position 4)
- **Gold tag:** `VC` | **Predicted tag:** `NC`
- **Likely cause:** The ending `-ና` can attach to a verb or a noun. [Training](../preprocessing/tag_inventory.csv) contains only 152 `VC` tokens against 3,661 `NC` tokens. The learned bucket is more likely under `NC` than `VC` (0.4001 vs 0.1113). The preceding `N` also leads to `NC` more often than `VC` (0.01903 vs 0.00135).

- **Second target in the same sentence:** `ውሎ` (`<UNK_FAMILY_N>`, position 7)
- **Gold tag:** `V` | **Predicted tag:** `N`
- **Likely cause:** Unlike `ተተክሎና`, this word did occur in training, once as `V`. With $k=2$ that single example contributes to a shared bucket rather than a separate emission for `ውሎ`. The bucket favors `N` over `V` (0.0975 vs 0.0120). The full most-frequent-tag baseline remembered the word and got it right.

---

## 5. First-Order Markov Limit ($t_i$ depends only on $t_{i-1}$)
- **Source:** WIC Test Sentence `#473`
- **Sentence:** `ትምህርት ቤቶቹ እያንዳንዳቸው 4 የመማሪያና የአስተዳደር ክፍል የያዙ ሲሆን ፤ የመማሪያ ቁሳቁስ ፣ ወንበርና ጠረጴዛ እንደተሟላላቸው ሃላፊው መግለጻቸውን ዋልታ ኢንፎርሜሽን ማእከል ዘግቧል ።`
- **Target word:** `ሲሆን` (known word, position 8)
- **Gold tag:** `VP` | **Predicted tag:** `AUX`
- **Likely cause:** Training contains 165 instances of `ሲሆን/VP` but only 20 of `ሲሆን/AUX`. But `ሲሆን` accounts for a larger share of all `AUX` tokens (20 of 800) than of all `VP` tokens (165 of 12,433), so its emission probability is higher for `AUX`. The path also benefits from `AUX → PUNC` (0.6025 vs 0.0323 for `VP → PUNC`). Viterbi considers both sides, but the transition to punctuation cannot directly take account of the earlier `VREL` or distinguish this `፤` from another punctuation mark.

---

## 6. Tokenisation and Preprocessing Effects
- **Source:** Manual GPAC Sentence `#8`
- **Sentence:** `በአሁኑ ወቅት ያለው ሁኔታ ቀደም ሲል ባስቀመጥነው እቅዳችን ላይ ከፍተኛ ለውጥ ነው ያመጣው ።`
- **Target word:** `ቀደም` (known word, position 5)
- **Gold tag:** `ADV` | **Predicted tag:** `V`
- **Likely cause:** [WIC training](../../data/processed/train.tsv) records `ቀደም ሲል` as one token 75 times. In GPAC the words are separate, so the model looks up `ቀደም` alone. Its standalone training examples favor `V` (24) over `ADV` (6).

---

## 7. Effect of $\pi$, $A$, and $B$ Smoothing (Validation Findings)
For `family` at $k=2$, add-$\alpha$ smoothing adds $31\alpha$ to the initial denominator and each transition denominator, but $8{,}010\alpha$ to each emission denominator (7,978 retained words plus 32 buckets). At $\alpha=1$, those 8,010 pseudo-counts far exceed the 152 observed `VC` tokens. The [Task 2 validation sweep](../hmm/validation_tuning.csv) varies all three distributions together, so it cannot isolate any one of them.

| α | Accuracy (19,151 tokens) | Macro F1 (31 tags) |
|---:|---:|---:|
| 1 | 86.40% | 0.5130 |
| 0.1 | 88.78% | 0.6030 |
| 0.01 | 88.99% | 0.6403 |
| 0.001 | 89.01% | 0.6627 |
| **0.0001** | **89.03%** | **0.6830** |

We selected 0.0001 by accuracy. It produced only four more correct validation predictions than 0.001 (17,050 vs 17,046).

---

## Concrete Improvement Suggestions
1. Compare the current mapper with a morphological analyzer that distinguishes a verb stem plus `-ና` from a noun plus `-ና`. Keep one prediction per original token and measure `VC` precision and recall on validation.
2. Identify multiword expressions from training alone and measure both correct and incorrect merges before changing raw tokenization. Preserve supplied token boundaries for scoring.
3. Beyond the required first-order HMM, compare a second-order HMM with the same vocabulary and emissions. Check whether additional tag history improves known-word ambiguity across held-out training articles.
