"""Випадкові чанки акта для ручної перевірки.

    python scripts/sample_chunks.py --act A13 --n 10 [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

CHUNKS_DIR = Path(__file__).resolve().parent.parent / "data" / "chunks"
PREVIEW_CHARS = 200


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Випадкові чанки акта для ручної перевірки")
    p.add_argument("--act", required=True, help="id акта, напр. A13")
    p.add_argument("--n", type=int, default=10, help="скільки чанків показати")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    path = args.chunks_dir / f"{args.act}.jsonl"
    if not path.exists():
        print(f"Немає {path}: спершу python -m src.chunker --act {args.act}", file=sys.stderr)
        return 1
    with path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(args.seed)
    picked = sorted(rng.sample(chunks, min(args.n, len(chunks))),
                    key=lambda c: int(c["chunk_id"].rsplit(":", 1)[1]))
    print(f"{args.act}: показано {len(picked)} з {len(chunks)} чанків\n")
    for c in picked:
        fb = " [fallback]" if c.get("fallback") else ""
        print(f"{c['chunk_id']} | {c.get('point')} | {c.get('anchor')}{fb}")
        print(f"  розділ: {c.get('section')}")
        print(f"  {c.get('source_url')}")
        if c.get("parent_lead"):
            print(f"  контекст: {c['parent_lead']}")
        preview = c["text"][:PREVIEW_CHARS].replace("\n", " ⏎ ")
        print(f"  {preview}{'…' if len(c['text']) > PREVIEW_CHARS else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
