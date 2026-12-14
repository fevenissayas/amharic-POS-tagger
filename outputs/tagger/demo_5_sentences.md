# Integrated Tagger Demo (5 Non-WIC Amharic Sentences)

## Sentence 1
**Input:** `ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል።`
**Viterbi log score:** `-54.7045` | **`<UNK>` tokens:** `4`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ሰውሰራሽ | **ADJ** | `<UNK>` (`<UNK_FAMILY_ADJ>`) |
| አስተውሎት | **N** | `<UNK>` (`<UNK_FAMILY_N>`) |
| በዘመናዊው | **ADJP** | `<UNK>` (`<UNK_FAMILY_ADJP>`) |
| አለም | **N** | known |
| ፈጣን | **ADJ** | known |
| ለውጥ | **N** | known |
| እያመጣ | **V** | `<UNK>` (`<UNK_FAMILY_V>`) |
| ይገኛል | **V** | known |
| ። | **PUNC** | known |

## Sentence 2
**Input:** `ተማሪዎቹ ጠዋት ወደ ዩኒቨርሲቲ ቤተመጻህፍት ሄዱ።`
**Viterbi log score:** `-37.3727` | **`<UNK>` tokens:** `3`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ተማሪዎቹ | **N** | known |
| ጠዋት | **N** | `<UNK>` (`<UNK_FAMILY_N>`) |
| ወደ | **PREP** | known |
| ዩኒቨርሲቲ | **N** | known |
| ቤተመጻህፍት | **N** | `<UNK>` (`<UNK_FAMILY_N>`) |
| ሄዱ | **V** | `<UNK>` (`<UNK_FAMILY_V>`) |
| ። | **PUNC** | known |

## Sentence 3
**Input:** `አዲሱ የቴክኖሎጂ ስልጠና ከ350 በላይ ወጣቶችን ተጠቃሚ አድርጓል።`
**Viterbi log score:** `-64.0347` | **`<UNK>` tokens:** `1`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| አዲሱ | **ADJ** | known |
| የቴክኖሎጂ | **NP** | known |
| ስልጠና | **N** | known |
| ከ350 | **NUMP** | `<UNK>` (`<UNK_FAMILY_NUMP>`) |
| በላይ | **PREP** | known |
| ወጣቶችን | **N** | known |
| ተጠቃሚ | **N** | known |
| አድርጓል | **V** | known |
| ። | **PUNC** | known |

## Sentence 4
**Input:** `ዛሬ ጠዋት በአዲስ አበባ ከባድ ዝናብ ዘነበ።`
**Viterbi log score:** `-53.2932` | **`<UNK>` tokens:** `2`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ዛሬ | **ADV** | known |
| ጠዋት | **N** | `<UNK>` (`<UNK_FAMILY_N>`) |
| በአዲስ | **ADJP** | known |
| አበባ | **N** | known |
| ከባድ | **ADJ** | known |
| ዝናብ | **N** | known |
| ዘነበ | **N** | `<UNK>` (`<UNK_FAMILY_N>`) |
| ። | **PUNC** | known |

## Sentence 5
**Input:** `ኢትዮጵያዊው አትሌት በ2025 ዓ.ም በማራቶን ውድድር አሸነፈ!`
**Viterbi log score:** `-69.9258` | **`<UNK>` tokens:** `1`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ኢትዮጵያዊው | **ADJ** | known |
| አትሌት | **N** | known |
| በ2025 | **NUMP** | `<UNK>` (`<UNK_FAMILY_NUMP>`) |
| አ.ም | **N** | known |
| በማራቶን | **NP** | known |
| ውድድር | **N** | known |
| አሸነፈ | **V** | known |
| ! | **PUNC** | known |
