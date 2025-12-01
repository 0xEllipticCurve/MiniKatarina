#!/usr/bin/env python3
"""
MiniKatarina Command-Line Interface
-----------------------------------

Calls the full analysis pipeline implemented in `katarina.pipeline`.
"""

from katarina.pipeline import run_pipeline
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(
        description="MiniKatarina — Solidity Vulnerability Analysis"
    )
    parser.add_argument("sol", help="Path to Solidity file")
    parser.add_argument("--model", required=True, help="Path to FusionModel .pt")
    parser.add_argument("--embed-model",
                        default="sentence-transformers/all-MiniLM-L6-v2",
                        help="SentenceTransformer model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    try:
        run_pipeline(
            sol_path=args.sol,
            model_path=args.model,
            embed_model=args.embed_model,
            device=args.device,
            batch_size=args.batch_size,
            keep_temp=args.keep_temp
        )
    except Exception as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
