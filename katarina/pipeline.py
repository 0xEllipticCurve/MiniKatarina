"""
MiniKatarina — Main Pipeline (replaces old system.py)
"""

import tempfile
import time
import shutil
from pathlib import Path
import traceback

from katarina.extractor.graph_builder import build_multiview_graph, atomic_pickle_dump
from katarina.encoder.node_encoder import NodeEncoder
from katarina.scripts.predict import run_predict


def run_pipeline(sol_path, model_path, embed_model, device, batch_size, keep_temp):
    sol = Path(sol_path)
    if not sol.exists():
        raise FileNotFoundError(f"Solidity file not found: {sol}")

    tmpdir = Path(tempfile.mkdtemp(prefix="mk_"))
    raw_graph = tmpdir / f"{sol.stem}.pkl"
    enriched_graph = tmpdir / f"{sol.stem}.enriched.pkl"

    print(f"[INFO] Processing: {sol.name}")
    print(f"[INFO] Temporary directory: {tmpdir}")

    t0 = time.time()

    try:
        # 1. Graph building
        print("[STEP] Building structural graph (AST + IR)...")
        G = build_multiview_graph(str(sol))
        if G.number_of_nodes() == 0:
            raise RuntimeError("Empty graph extracted.")

        atomic_pickle_dump(G, raw_graph)
        print(f"[OK] Graph saved: {raw_graph}")

        # 2. Embedding
        print(f"[STEP] Embedding nodes using: {embed_model}")
        encoder = NodeEncoder(model_name=embed_model, device=device, batch_size=batch_size)
        G = encoder.encode_graph(G)
        atomic_pickle_dump(G, enriched_graph)
        print(f"[OK] Enriched graph saved: {enriched_graph}")

        # 3. Prediction
        print("[STEP] Running FusionModel prediction...")
        stdout = run_predict(model_path, str(enriched_graph), device)
        print(stdout)

        print(f"[DONE] Total time: {time.time() - t0:.2f}s")

    finally:
        if keep_temp:
            print(f"[INFO] Temporary files kept: {tmpdir}")
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)

