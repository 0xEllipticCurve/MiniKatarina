#!/usr/bin/env python3
"""
MiniKatarina — Fusion Model Training Script
-------------------------------------------

This trains the FusionModel classifier on enriched smart-contract graphs.

Each graph contains:
    - node["emb"]: 384-dim structural embedding (MiniLM)
    - optional text embedding: <graph>.text.npy (384-dim)

Final input to the classifier = concat(graph_emb, text_emb) = 768 dims.

The classifier is intentionally tiny:
    Linear → ReLU → LayerNorm → Dropout → Linear(num_classes)

This script is designed to be:
    - reproducible
    - minimal
    - research-ready
    - compatible with the MiniKatarina prediction pipeline
"""

import argparse, json, pickle, os
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from katarina.models import FusionModel


# ============================================================
# Dataset
# ============================================================
class FusionDataset(Dataset):
    """
    Loads a single enriched graph (.pkl with node['emb']) plus optional .text.npy file.
    Produces a 768-dim input vector + label.
    """
    def __init__(self, file_list, label_map):
        self.files = file_list
        self.labels = label_map

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fp = self.files[idx]
        G = pickle.load(open(fp, "rb"))

        # ---- Graph embedding: mean pool node embeddings ----
        node_embs = []
        for _, data in G.nodes(data=True):
            emb = data.get("emb")
            if emb is None:
                node_embs.append(np.zeros(384, dtype=np.float32))
            else:
                node_embs.append(
                    emb.cpu().numpy() if hasattr(emb, "cpu") else np.array(emb, dtype=np.float32)
                )

        graph_emb = np.mean(np.stack(node_embs, axis=0), axis=0)

        # ---- Text embedding (optional) ----
        txt_path = fp + ".text.npy"
        if os.path.exists(txt_path):
            text_emb = np.load(txt_path).astype(np.float32)
        else:
            text_emb = np.zeros_like(graph_emb)

        x = np.concatenate([graph_emb, text_emb], axis=0)

        # ---- Numeric label ----
        stem = Path(fp).stem
        y = self.labels.get(stem, self.labels.get(stem.lower()))
        if y is None:
            raise KeyError(f"No label for graph file: {fp}")

        return torch.tensor(x, dtype=torch.float32), torch.tensor(int(y))


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    return xs, ys


# ============================================================
# Training
# ============================================================
def main(args):

    # -------------------------
    # Load labels
    # -------------------------
    labels = json.load(open(args.labels))
    graph_files = sorted(Path(args.graphs).rglob("*.pkl"))

    usable = []
    for fp in graph_files:
        stem = fp.stem
        if stem in labels or stem.lower() in labels:
            usable.append(str(fp))

    print(f"[info] usable graphs: {len(usable)}")

    # label frequency
    y_all = [labels.get(Path(f).stem, labels.get(Path(f).stem.lower())) for f in usable]
    counts = Counter(y_all)
    print("[info] class distribution:", counts)

    # -------------------------
    # Train/Val/Test split
    # (stratified only if classes have >=3 samples)
    # -------------------------
    rare_classes = [c for c,v in counts.items() if v < 3]

    if len(rare_classes) == 0:
        print("[split] stratified train/test")
        train_files, test_files = train_test_split(
            usable, test_size=args.test_frac, random_state=42, stratify=y_all
        )
    else:
        print("[split] WARNING: rare classes present → non-stratified")
        train_files, test_files = train_test_split(
            usable, test_size=args.test_frac, random_state=42
        )

    # now train/val
    y_train = [labels.get(Path(f).stem, labels.get(Path(f).stem.lower())) for f in train_files]
    counts_train = Counter(y_train)

    if all(v >= 2 for v in counts_train.values()):
        print("[split] stratified train/val")
        train_files, val_files = train_test_split(
            train_files, test_size=args.val_frac, random_state=42, stratify=y_train
        )
    else:
        print("[split] unstratified train/val (rare classes)")
        train_files, val_files = train_test_split(
            train_files, test_size=args.val_frac, random_state=42
        )

    print(f"[split] train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

    # -------------------------
    # DataLoaders
    # -------------------------
    ds_train = FusionDataset(train_files, labels)
    ds_val   = FusionDataset(val_files,   labels)
    ds_test  = FusionDataset(test_files,  labels)

    dl_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, collate_fn=collate)
    dl_val   = DataLoader(ds_val,   batch_size=args.batch, collate_fn=collate)
    dl_test  = DataLoader(ds_test,  batch_size=args.batch, collate_fn=collate)

    # input dimension = 768 for MiniLM fusion
    x0, _ = ds_train[0]
    input_dim = x0.shape[0]
    print(f"[model] input_dim = {input_dim}")

    model = FusionModel(input_dim=input_dim, hidden=args.hidden, num_classes=args.classes)
    device = torch.device(args.device)
    model.to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val_f1 = -1

    os.makedirs(args.out, exist_ok=True)

    # -------------------------
    # Training loop
    # -------------------------
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for X, Y in tqdm(dl_train, desc=f"epoch {epoch}"):
            X, Y = X.to(device), Y.to(device)

            optim.zero_grad()
            logits = model(X)
            loss = torch.nn.functional.cross_entropy(logits, Y)
            loss.backward()
            optim.step()

            total_loss += loss.item() * X.size(0)

        train_loss = total_loss / len(ds_train)

        # ---- Validation ----
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X, Y in dl_val:
                X, Y = X.to(device), Y.to(device)
                preds = model(X).argmax(1).cpu().numpy()
                y_pred.extend(preds)
                y_true.extend(Y.cpu().numpy())

        val_f1 = f1_score(y_true, y_pred, average="macro")
        print(f"Epoch {epoch} | train_loss={train_loss:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), f"{args.out}/model.pt")
            json.dump(
                {"input_dim": input_dim, "hidden": args.hidden, "classes": args.classes},
                open(f"{args.out}/config.json", "w"), indent=4
            )
            print("[saved best]")

    # -------------------------
    # Final test evaluation
    # -------------------------
    model.load_state_dict(torch.load(f"{args.out}/model.pt", map_location=device))
    model.eval()

    yt, yp = [], []
    with torch.no_grad():
        for X, Y in dl_test:
            X = X.to(device)
            preds = model(X).argmax(1).cpu().numpy()
            yp.extend(preds)
            yt.extend(Y.numpy())

    test_f1 = f1_score(yt, yp, average="macro")
    test_acc = accuracy_score(yt, yp)
    print(f"[final test] acc={test_acc:.4f}, f1={test_f1:.4f}")


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--graphs", default="data/graphs_emb/smartbugs")
    p.add_argument("--labels", default="data/raw/smartbugs/labels_smartbugs_numeric.json")

    p.add_argument("--out",     default="models/fusion_tiny")
    p.add_argument("--epochs",  type=int, default=10)
    p.add_argument("--batch",   type=int, default=8)
    p.add_argument("--lr",      type=float, default=1e-3)
    p.add_argument("--hidden",  type=int, default=128)
    p.add_argument("--classes", type=int, default=10)

    p.add_argument("--device",  default="cpu")
    p.add_argument("--val-frac",  type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)

    args = p.parse_args()
    main(args)

