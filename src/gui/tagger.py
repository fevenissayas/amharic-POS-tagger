from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
if __name__ == "__main__":
    # Running this file directly puts gui/ on the import path, not its parent src/.
    sys.path.insert(0, str(GUI_DIR.parent))

from text_norm import raw_sentences
from viterbi import load_saved_model, viterbi_decode

DEMO_NON_WIC_SENTENCES = [
    "ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል።",
    "ተማሪዎቹ ጠዋት ወደ ዩኒቨርሲቲ ቤተመጻህፍት ሄዱ።",
    "አዲሱ የቴክኖሎጂ ስልጠና ከ350 በላይ ወጣቶችን ተጠቃሚ አድርጓል።",
    "ዛሬ ጠዋት በአዲስ አበባ ከባድ ዝናብ ዘነበ።",
    "ኢትዮጵያዊው አትሌት በ2025 ዓ.ም በማራቶን ውድድር አሸነፈ!",
]


class LoadedPOSTagger:
    """Wrapper holding pre-trained HMM parameters loaded once from disk."""

    def __init__(self, models_dir: Path) -> None:
        self.tags, self.word_to_id, self.meta, self.arrays, self.mapper = load_saved_model(models_dir)
        self.tag_to_id = {t: i for i, t in enumerate(self.tags)}

    def tag_text(self, text: str) -> dict[str, object]:
        """Restart Viterbi at each sentence and add the independent log scores."""
        items = []
        total = 0.0
        for tokens in raw_sentences(text):
            sentence, log_prob = self._tag_tokens(tokens)
            items.extend(sentence)
            total += log_prob
        return {
            "text": text,
            "log_prob": total,
            "unk_count": sum(1 for x in items if x["is_unk"]),
            "tokens": items,
        }

    tag_sentence = tag_text  # Preserve the single-sentence API.

    def _tag_tokens(self, tokens: list[str]) -> tuple[list[dict], float]:
        pred_tags, log_prob, trace = viterbi_decode(
            tokens,
            self.tags,
            self.arrays["log_pi"],
            self.arrays["log_A"],
            self.arrays["log_B"],
            self.word_to_id,
            self.mapper,
            return_trace=True,
        )
        assert trace is not None

        items = []
        for i, (w, m, u, t) in enumerate(
            zip(trace.words, trace.mapped_tokens, trace.is_unknown, pred_tags)
        ):
            t_idx = self.tag_to_id[t]
            bp_str = "START" if i == 0 else self.tags[int(trace.bp_matrix[t_idx, i])]
            items.append({
                "word": w,
                "tag": t,
                "is_unk": u,
                "mapped_token": m,
                "v_score": float(trace.v_matrix[t_idx, i]),
                "backpointer": bp_str,
            })

        return items, log_prob


def format_cli_output(result: dict[str, object]) -> str:
    """Format tagged tokens cleanly for terminal display, marking <UNK> words."""
    lines = [f"Input: {result['text']}", f"Log score: {result['log_prob']:.4f} | <UNK> count: {result['unk_count']}"]
    for item in result["tokens"]:  # type: ignore[attr-defined]
        unk_note = f"  [UNK -> {item['mapped_token']}]" if item["is_unk"] else ""
        lines.append(f"  {item['word']:<20} {item['tag']:<8}{unk_note}")
    return "\n".join(lines)


def run_demo5(tagger: LoadedPOSTagger, outputs_dir: Path) -> list[dict[str, object]]:
    """Run and export the required demonstration on 5 sentences not in WIC."""
    tagger_dir = outputs_dir / "tagger"
    tagger_dir.mkdir(parents=True, exist_ok=True)
    results = [tagger.tag_sentence(sent) for sent in DEMO_NON_WIC_SENTENCES]

    md = ["# Integrated Tagger Demo (5 Non-WIC Amharic Sentences)", ""]
    for idx, res in enumerate(results, 1):
        md.append(f"## Sentence {idx}")
        md.append(f"**Input:** `{res['text']}`")
        md.append(f"**Viterbi log score:** `{res['log_prob']:.4f}` | **`<UNK>` tokens:** `{res['unk_count']}`")
        md.append("")
        md.append("| Word | Predicted Tag | Unknown Status |")
        md.append("| :--- | :--- | :--- |")
        for tok in res["tokens"]:  # type: ignore[attr-defined]
            status = f"`<UNK>` (`{tok['mapped_token']}`)" if tok["is_unk"] else "known"
            md.append(f"| {tok['word']} | **{tok['tag']}** | {status} |")
        md.append("")

    (tagger_dir / "demo_5_sentences.md").write_text("\n".join(md), encoding="utf-8")
    return results


def launch_gui(tagger: LoadedPOSTagger, html_path: Path, port: int = 8765) -> None:
    """Serve a lightweight zero-dependency local Web GUI for the live demo."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: object) -> None:
            self._send(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                self._send(html_path.read_bytes(), "text/html; charset=utf-8")
            elif self.path in ("/fonts/Inter.woff2", "/fonts/NotoSerifEthiopic.woff2", "/fonts/JetBrainsMono.woff2"):
                self._send((html_path.parent / self.path[1:]).read_bytes(), "font/woff2")
            elif self.path == "/api/meta":
                self._send_json({
                    "demos": DEMO_NON_WIC_SENTENCES,
                    "num_tags": tagger.meta["num_tags"],
                    "vocab_size_known": tagger.meta["vocab_size_known"],
                    "unk_mode": tagger.meta["unk_mode"],
                    "k": tagger.meta["k"],
                    "alpha": tagger.meta["alpha"],
                })
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/tag":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            self._send_json(tagger.tag_text(str(payload.get("text", ""))))

        def log_message(self, format: str, *args: object) -> None:  # quiet HTTP logs
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Amharic POS Tagger Web GUI running at {url} (Ctrl+C to stop)")
    threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Web GUI server.")
    finally:
        server.server_close()


def main() -> None:
    root = GUI_DIR.parent.parent
    parser = argparse.ArgumentParser(description="Amharic HMM + Viterbi POS Tagger (no retraining)")
    parser.add_argument("--text", type=str, help="Tag Amharic text from the CLI.")
    parser.add_argument("--demo5", action="store_true", help="Run & save the 5 non-WIC demo sentences.")
    parser.add_argument("--gui", action="store_true", help="Launch local Web GUI for live tagging.")
    parser.add_argument("--port", type=int, default=8765, help="Port for --gui (default: 8765).")
    args = parser.parse_args()

    tagger = LoadedPOSTagger(root / "models")

    if args.demo5:
        results = run_demo5(tagger, root / "outputs")
        for res in results:
            print(format_cli_output(res))
            print("-" * 50)
    elif args.text:
        print(format_cli_output(tagger.tag_text(args.text)))
    elif args.gui:
        launch_gui(tagger, GUI_DIR / "tagger.html", port=args.port)
    else:
        print("Amharic HMM POS Tagger (loaded from disk; type 'quit' to exit)")
        while True:
            try:
                line = input("\nSentence> ").strip()
            except EOFError:
                break
            if not line or line.lower() in {"quit", "exit", "q"}:
                break
            print(format_cli_output(tagger.tag_text(line)))


if __name__ == "__main__":
    main()
