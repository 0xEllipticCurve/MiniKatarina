#!/usr/bin/env python3
"""
MiniKatarina — Prediction Script (Reusable + CLI)
"""

import argparse
import json
import pickle
import numpy as np
from pathlib import Path

import torch
from katarina.models import FusionModel


# ============================================================
# Utility used by both CLI and pipeline
# ============================================================
def extract_fusion_embedding(graph_pkl: str):
    """Returns 768-d vector = [graph_emb ; text_emb]"""
    G = pickle.load(open(graph_pkl, "rb"))

    node_embs = []
    for _, data in G.nodes(data=True):
        emb = data.get("emb")
        if emb is None:
            node_embs.append(np.zeros(384, dtype=np.float32))
        else:
            arr = emb.cpu().numpy() if hasattr(emb, "cpu") else np.array(emb)
            node_embs.append(arr.astype(np.float32))

    graph_emb = np.mean(np.stack(node_embs, axis=0), axis=0)

    txt_path = f"{graph_pkl}.text.npy"
    if Path(txt_path).exists():
        text_emb = np.load(txt_path).astype(np.float32)
    else:
        text_emb = np.zeros_like(graph_emb)

    return np.concatenate([graph_emb, text_emb], axis=0)


# ============================================================
# Exported for pipeline use
# ============================================================
def run_predict(model_path: str, graph_path: str, device: str = "cpu") -> str:
    """Loads model + embedding and returns prediction result as a text string."""
    device = torch.device(device)

    # Load config.json
    config_path = Path(model_path).with_name("config.json")
    cfg = json.load(open(config_path))

    # Load model
    model = FusionModel(
        input_dim=cfg["input_dim"],
        hidden=cfg["hidden"],
        num_classes=cfg["num_classes"]
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Embedding
    emb = extract_fusion_embedding(graph_path)
    xt = torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(xt)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred = int(np.argmax(probs))

    s = []
    s.append(f"Prediction: {pred}")
    s.append(f"Probabilities: {probs}")
    return "\n".join(s)


# ============================================================
# CLI entry point (optional)
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="MiniKatarina — Predict on enriched graph")
    parser.add_argument("--model", required=True)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    out = run_predict(args.model, args.graph, args.device)
    print(out)


if __name__ == "__main__":
    main()
