# katarina/extractor/graph_builder.py
"""
MiniKatarina — Graph Extraction Module
--------------------------------------

This module converts a Solidity contract into a multiview graph used for
downstream ML-based vulnerability detection.

Views included:
    • AST view — parsed via solc (standard-json)
    • IR view — Slither IR nodes (if available)
    • Fallback IR — simple function-level blocks when Slither not available
    • MAP edges — approximate AST ↔ IR mapping based on text-span overlap
    • CFG/PDG — optional control-flow and branch reachability (Slither only)

The goal is NOT to perfectly reflect the EVM, but to extract a structural
representation suitable for machine learning.

This implementation is intentionally:
    - Lightweight
    - Deterministic
    - Slither-optional
    - Publication-ready
"""

from pathlib import Path
from typing import Optional, Tuple, Dict, List
import subprocess
import tempfile
import json
import shutil
import logging
import networkx as nx
import traceback
import re

logger = logging.getLogger("MiniKatarina.GraphBuilder")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


# =============================================================================
# Utility Helpers
# =============================================================================

def atomic_pickle_dump(obj, path: Path):
    """Atomic safe write to .pkl (avoids corrupted partial writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent))
    try:
        with open(tmp_path, "wb") as f:
            import pickle
            pickle.dump(obj, f)
        shutil.move(tmp_path, path)
    finally:
        try: shutil.rmtree(tmp_path)
        except Exception: pass


def span_from_src(src: str) -> Tuple[int, int]:
    """Parse solc src field: 'start:length:fileIndex'."""
    try:
        parts = src.split(":")
        return int(parts[0]), int(parts[1])
    except Exception:
        return 0, 0


def overlap_ratio(a_start, a_len, b_start, b_len) -> float:
    """Compute intersection-over-union between two spans."""
    a_end = a_start + a_len
    b_end = b_start + b_len

    inter_start = max(a_start, b_start)
    inter_end = min(a_end, b_end)
    if inter_end <= inter_start:
        return 0.0

    inter = inter_end - inter_start
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union


# =============================================================================
# AST Extraction (standard-json)
# =============================================================================

def extract_ast_with_solc(source: str) -> Optional[Dict]:
    """
    Extract AST using a system solc via --standard-json.
    Returns a dict with {"ast": ...} or None if extraction fails.
    """
    solc_bin = shutil.which("solc")
    if solc_bin is None:
        logger.warning("solc not found in PATH — AST view disabled.")
        return None

    std_input = {
        "language": "Solidity",
        "sources": {"stdin.sol": {"content": source}},
        "settings": {"outputSelection": {"*": {"*": ["ast"]}}}
    }

    try:
        proc = subprocess.run(
            [solc_bin, "--standard-json"],
            input=json.dumps(std_input).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20
        )
        out = proc.stdout.decode()
        j = json.loads(out)

        ast = j.get("sources", {}).get("stdin.sol", {}).get("ast")
        if ast:
            return {"stdin.sol": {"ast": ast}}

        return None

    except Exception:
        return None


def insert_ast_nodes(G, ast_root, source: str, node_id: int) -> int:
    """
    Recursively walk Solidity AST and insert AST nodes into the graph.
    Returns updated node_id.
    """
    def walk(node, parent=None):
        nonlocal node_id

        start, length = span_from_src(node.get("src", "0:0:0"))
        code = source[start:start + length].strip() if length > 0 else ""

        G.add_node(node_id,
                   view="AST",
                   type="AST",
                   ast_type=node.get("nodeType", ""),
                   name=node.get("name", "") or node.get("value", "") or "",
                   code=code,
                   span_start=start,
                   span_len=length)

        current = node_id
        node_id += 1

        if parent is not None:
            G.add_edge(parent, current, type="AST")

        for k, v in node.items():
            if isinstance(v, dict):
                walk(v, current)
            elif isinstance(v, list):
                for it in v:
                    if isinstance(it, dict):
                        walk(it, current)

    walk(ast_root)
    return node_id


# =============================================================================
# IR Extraction (Slither or fallback)
# =============================================================================

def extract_slither_ir(contract_path: str):
    """
    Try to extract Slither IR nodes.
    Returns list of IR nodes or empty list if Slither unavailable.
    """
    try:
        from slither import Slither
        from crytic_compile import CryticCompile
    except Exception:
        logger.warning("Slither not available — using fallback IR.")
        return []

    try:
        cc = CryticCompile(contract_path)
        sl = Slither(cc)
    except Exception:
        logger.warning("Slither failed for this file — using fallback IR.")
        return []

    nodes = []
    for contract in sl.contracts:
        for func in contract.functions_declared + contract.modifiers:
            for n in func.nodes:
                sm = getattr(n, "source_mapping", None)
                start = int(getattr(sm, "start", 0))
                length = int(getattr(sm, "length", 0))
                code = (sm.content[start:start + length].strip()
                        if sm and sm.content else "")

                nodes.append({
                    "start": start,
                    "len": length,
                    "code": code,
                    "contract": contract.name,
                    "function": func.name,
                    "ir_type": n.__class__.__name__,
                })
    return nodes


def extract_fallback_ir(source: str):
    """
    Very lightweight fallback IR: detect function {...} blocks.
    """
    pattern = re.compile(r"\b(function|constructor)\b", re.IGNORECASE)
    nodes = []

    for match in pattern.finditer(source):
        start = match.start()

        # find body start
        brace = source.find("{", match.end())
        if brace == -1:
            continue

        # match braces
        depth = 0
        end = None
        for i in range(brace, len(source)):
            if source[i] == "{": depth += 1
            if source[i] == "}": depth -= 1
            if depth == 0:
                end = i + 1
                break

        if end is None:
            end = min(len(source), brace + 800)

        code = source[start:end]
        nodes.append({
            "start": start,
            "len": end - start,
            "code": code[:1000],
            "contract": "(unknown)",
            "function": "",
            "ir_type": "Function"
        })

    return nodes


# =============================================================================
# Main Builder
# =============================================================================

def build_multiview_graph(contract_path: str) -> nx.MultiDiGraph:
    """
    End-to-end graph builder used by MiniKatarina.
    Returns a MultiDiGraph with AST and IR views.
    """
    path = Path(contract_path)
    source = path.read_text(encoding="utf-8", errors="ignore")

    G = nx.MultiDiGraph()
    node_id = 0

    # --------------------------------------------
    # (1) AST
    # --------------------------------------------
    compiled = extract_ast_with_solc(source)
    if compiled:
        ast_root = list(compiled.values())[0]["ast"]
        node_id = insert_ast_nodes(G, ast_root, source, node_id)
        logger.info(f"AST nodes added: {node_id}")
    else:
        logger.warning("AST extraction failed — AST view omitted.")

    # --------------------------------------------
    # (2) IR (Slither or fallback)
    # --------------------------------------------
    ir_nodes = extract_slither_ir(contract_path)
    if not ir_nodes:
        ir_nodes = extract_fallback_ir(source)

    for ir in ir_nodes:
        G.add_node(node_id,
                   view="IR",
                   type="IR",
                   ir_type=ir["ir_type"],
                   contract=ir["contract"],
                   function=ir["function"],
                   code=ir["code"],
                   span_start=ir["start"],
                   span_len=ir["len"])
        node_id += 1

    logger.info(f"IR nodes added: {len(ir_nodes)}")

    # --------------------------------------------
    # (3) MAP edges (AST ↔ IR span overlap)
    # --------------------------------------------
    ast_list = [n for n, d in G.nodes(data=True) if d["view"] == "AST"]
    ir_list = [n for n, d in G.nodes(data=True) if d["view"] == "IR"]

    for a in ast_list:
        a_s, a_l = G.nodes[a]["span_start"], G.nodes[a]["span_len"]
        best = None
        best_r = 0.0

        for r in ir_list:
            r_s, r_l = G.nodes[r]["span_start"], G.nodes[r]["span_len"]
            r_overlap = overlap_ratio(a_s, a_l, r_s, r_l)
            if r_overlap > best_r:
                best_r = r_overlap
                best = r

        if best and best_r > 0.05:
            G.add_edge(a, best, type="MAP", overlap=best_r)
            G.add_edge(best, a, type="MAP", overlap=best_r)

    logger.info(f"Graph built: Nodes={G.number_of_nodes()}  Edges={G.number_of_edges()}")
    return G

