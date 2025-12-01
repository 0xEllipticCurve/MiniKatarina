# katarina/encoder/node_encoder.py
"""
MiniKatarina — Node Embedding Encoder
-------------------------------------

This module converts each graph node's textual representation into a dense
numerical embedding using a SentenceTransformer encoder.

A node’s text is defined as:
    - its "code" field when present
    - otherwise its "name" or "value"
    - fallback: "<empty>"

The output embedding is stored in:
    G.nodes[nid]["emb"] = np.ndarray (float32)

Two encoding modes are supported:

    safe_mode=True
        Encodes nodes one-by-one.
        Lowest memory usage, slowest speed.
        Good for laptops or CPU-only systems.

    safe_mode=False
        Encodes nodes in small batches.
        Faster but slightly higher memory use.

This module is intentionally simple and deterministic to satisfy research
requirements for reproducibility.
"""

from typing import List
import numpy as np
import networkx as nx
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class NodeEncoder:
    """
    Lightweight node text embedding encoder.
    """

    def __init__(self,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str = None,
                 batch_size: int = 8,
                 safe_mode: bool = True):
        """
        Parameters
        ----------
        model_name : str
            HuggingFace sentence-transformers model.
        device : str
            "cpu" or "cuda". Defaults to auto-detect.
        batch_size : int
            Used only in batch mode.
        safe_mode : bool
            If True, embed nodes one-by-one.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self.safe_mode = bool(safe_mode)

        print(f"[NodeEncoder] Loading {model_name} on {self.device} "
              f"(safe_mode={self.safe_mode}, batch={self.batch_size})")

        self.model = SentenceTransformer(model_name, device=self.device)

    # -------------------------------------------------------------------------

    def _text_of(self, data: dict) -> str:
        """Return canonical text for a graph node."""
        txt = (data.get("code") or "").strip()
        if not txt:
            txt = data.get("name") or data.get("value") or "<empty>"
        return txt

    # -------------------------------------------------------------------------

    def encode_graph(self, G: nx.MultiDiGraph) -> nx.MultiDiGraph:
        """
        Add 'emb' fields to each graph node using text embeddings.

        Parameters
        ----------
        G : nx.MultiDiGraph
            Graph whose nodes contain textual metadata.

        Returns
        -------
        G : nx.MultiDiGraph
            Same graph with 'emb' numpy vectors added.
        """
        nodes = list(G.nodes(data=True))
        if not nodes:
            return G

        if self.safe_mode:
            self._encode_safe(G, nodes)
        else:
            self._encode_batch(G, nodes)

        return G

    # -------------------------------------------------------------------------

    def _encode_safe(self, G, nodes):
        """Encode nodes one by one (lowest memory)."""
        for nid, data in tqdm(nodes, desc="Encoding nodes"):
            text = self._text_of(data)
            emb = self.model.encode(text, convert_to_numpy=True)
            G.nodes[nid]["emb"] = emb.astype(np.float32)

    # -------------------------------------------------------------------------

    def _encode_batch(self, G, nodes):
        """Encode nodes in small batches."""
        texts = [self._text_of(d) for _, d in nodes]
        ids = [nid for nid, _ in nodes]

        for i in tqdm(range(0, len(texts), self.batch_size), desc="Encoding batches"):
            batch = texts[i:i + self.batch_size]
            embs = self.model.encode(batch, convert_to_numpy=True)
            embs = embs.astype(np.float32)

            for j, emb in enumerate(embs):
                nid = ids[i + j]
                G.nodes[nid]["emb"] = emb

    # -------------------------------------------------------------------------

    def encode_graphs(self, graphs: List[nx.MultiDiGraph]) -> List[nx.MultiDiGraph]:
        """Encode a list of graphs sequentially."""
        return [self.encode_graph(g) for g in graphs]

