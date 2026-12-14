"""Single-command reproducibility runner"""

from __future__ import annotations

import json
from pathlib import Path

from evaluate import run_test_evaluation
from gpac_apply import run_gpac_application, score_manual_gpac
from gui.tagger import LoadedPOSTagger, run_demo5
from preprocess import DEFAULT_SEED, run_preprocessing
from train_hmm import run_training_and_tuning
from viterbi import run_viterbi_demos

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    raw_wic = ROOT / "data" / "raw" / "wic.vert.gz"
    raw_gpac = ROOT / "data" / "raw" / "GPAC.txt"
    processed_dir = ROOT / "data" / "processed"
    models_dir = ROOT / "models"
    outputs_dir = ROOT / "outputs"
    manual_tsv = outputs_dir / "gpac" / "gpac_manual_25.tsv"
    for path in (raw_wic, raw_gpac, manual_tsv):
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing: {path}. See README.md for setup.")

    print("=== [1/6] Preprocessing WIC corpus ===")
    t1 = run_preprocessing(raw_wic, processed_dir, outputs_dir, seed=DEFAULT_SEED)
    print(f"Splits: {t1['splits']}")

    print("\n=== [2/6] Training HMM & tuning on validation ===")
    t2 = run_training_and_tuning(processed_dir, models_dir, outputs_dir)
    print("Best config:", json.dumps(t2["best_config"], indent=2))

    print("\n=== [3/6] Running Viterbi demos & underflow verification ===")
    t3 = run_viterbi_demos(processed_dir, models_dir, outputs_dir)
    print("Mini worked trace match:", t3["mini_worked_example"]["matches_hand_trace"])
    print("Synthetic underflow check:", t3["underflow_demo"]["compound_long_sentence_underflow"])

    print("\n=== [4/6] Running Integrated Tagger 5-sentence demo ===")
    tagger = LoadedPOSTagger(models_dir)
    t4 = run_demo5(tagger, outputs_dir)
    print(f"Tagged {len(t4)} non-WIC sentences -> outputs/tagger/demo_5_sentences.md")

    print("\n=== [5/6] Evaluating once on WIC Test Set + MFT baseline ===")
    t5 = run_test_evaluation(processed_dir, models_dir, outputs_dir)
    print("HMM test scores:", json.dumps(t5["hmm_scores"], indent=2))
    print("MFT (freq>=1) test scores:", json.dumps(t5["mft_freq1_scores"], indent=2))

    print("\n=== [6/6] Applying saved HMM to GPAC ===")
    t6 = run_gpac_application(raw_gpac, models_dir, outputs_dir)
    print(
        f"GPAC application: {t6['application_tokens']} tokens, "
        f"{t6['unknown_tokens']} unknown ({t6['unknown_share_pct']}%)"
    )

    manual = score_manual_gpac(manual_tsv, models_dir, outputs_dir)
    print(f"Manual GPAC: {manual['correct_tokens']}/{manual['manual_tokens']} correct "
          f"({manual['accuracy']:.2%}), macro F1 = {manual['macro_f1_active']:.4f}")

    print("\nReproducibility run completed cleanly.")


if __name__ == "__main__":
    main()
