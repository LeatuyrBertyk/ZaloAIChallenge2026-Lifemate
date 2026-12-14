"""Source A: Extract standalone multi-turn training samples from `history` turns in `train.jsonl`.

Every `(user, assistant)` pair inside conversation `history` that includes both `audio_text`
and aligned `tool_calls`/`tool_results` is unpacked into an independent training record with its
preceding conversation context preserved. Runs locally in a few seconds with zero external API calls.

Usage:
    python3 -X utf8 scripts/data/extract_history_data.py --data-root ../train+public_test --out outputs/sft/source_a_history.jsonl
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = (
    WORKSPACE.parent / "train+public_test"
    if (WORKSPACE.parent / "train+public_test").exists()
    else WORKSPACE / "train+public_test" / "train+public_test"
)


def extract_history_samples(train_jsonl: Path, only_with_tools: bool = False) -> list[dict]:
    extracted: list[dict] = []
    with open(train_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            hist = item.get("history") or []
            # Iterate through adjacent (user_turn at i, assistant_turn at i+1) pairs in history
            for i in range(len(hist) - 1):
                u_turn = hist[i]
                a_turn = hist[i + 1]
                if u_turn.get("role") != "user" or a_turn.get("role") != "assistant":
                    continue
                u_text = (u_turn.get("audio_text") or "").strip()
                if not u_text:
                    continue

                tcalls = a_turn.get("tool_calls") or []
                tresults = a_turn.get("tool_results") or []
                if only_with_tools and not tcalls:
                    continue
                if len(tcalls) != len(tresults):
                    continue

                sub_sample = {
                    "id": f"{item['id']}_hist_{i}",
                    "audio": u_turn.get("audio") or f"audio/{item['id']}_h{i}.wav",
                    "audio_text": u_text,
                    "context": copy.deepcopy(item["context"]),
                    "history": copy.deepcopy(hist[:i]),
                    "label": {
                        "tool_calls": copy.deepcopy(tcalls),
                        "tool_results": copy.deepcopy(tresults),
                        "final_state": {},
                    },
                }
                extracted.append(sub_sample)
    return extracted


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="Source A: Extract multi-turn training samples from train.jsonl conversation history."
    )
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Root directory containing train/train.jsonl")
    ap.add_argument("--input", default=None, help="Optional explicit path to train.jsonl (overrides --data-root)")
    ap.add_argument("--out", default=str(WORKSPACE / "outputs" / "sft" / "source_a_history.jsonl"), help="Output JSONL path")
    ap.add_argument("--only-with-tools", action="store_true", help="Keep only turns with at least one tool call")
    ap.add_argument("--seed", type=int, default=42, help="Reserved for deterministic pipeline CLI symmetry")
    args = ap.parse_args()

    input_path = Path(args.input) if args.input else Path(args.data_root) / "train" / "train.jsonl"
    samples = extract_history_samples(input_path, only_with_tools=args.only_with_tools)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out_f:
        for s in samples:
            out_f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with_tools = sum(1 for s in samples if s["label"]["tool_calls"])
    print(f"[Source A] Extracted {len(samples)} history samples ({with_tools} with tool_calls) -> {out_path}")


if __name__ == "__main__":
    main()
