

# **MiniKatarina: A Lightweight Multi-View Framework for Machine Learning–Based Smart Contract Analysis**

## Overview

MiniKatarina is a compact and modular research prototype for detecting smart contract vulnerabilities using a combination of multi-view code analysis and lightweight neural models.
It demonstrates how graph-structured representations of Solidity code can be fused with semantic embeddings to perform early-stage vulnerability classification.

The system aims to be:

* **Deterministic** – extraction and encoding produce stable results
* **Minimal** – suitable for laptops and low-resource environments
* **Extensible** – designed so more advanced models (GNNs, larger transformers, etc.) can be plugged in later
* **Educational/Research-oriented** – not a production scanner, but a clear demonstration of methodology

MiniKatarina is the result of a practical “build-it-from-scratch” research exercise: how far can a small ML pipeline go in capturing both structure and semantics of Solidity contracts without heavy compute?
The answer: a functional baseline that builds the entire pipeline — extraction → embedding → fusion → prediction — but still requires significant dataset growth and architectural improvements before matching large academic systems.

---

## Key Features

Even as a lightweight prototype, MiniKatarina implements a full end-to-end pipeline:

### **Graph Extraction**

* AST via `solc` (when available)
* IR via Slither (optional) or robust fallback IR extractor
* Heterogeneous multiview `NetworkX` graph
* Cross-view "MAP edges" based on span overlap

### **Semantic Encoding**

* Node-level text embedding with SentenceTransformers
* Deterministic node canonicalization
* CPU-friendly batch embedding

### **Fusion Classification**

* Tiny but functional MLP classifier
* Input: mean-pooled node embeddings
* Output: multi-class vulnerability prediction

### **CLI-first Design**

* `minikatarina` command-line tool
* Automatic temporary directory handling
* Reproducible logs and behavior

### **Training Utilities**

* Baseline training script for experimentation
* Stratified splits, macro-F1 evaluation
* JSON label support

---

## System Architecture

MiniKatarina is inspired by hybrid multi-view program analysis — systems that encode structural and semantic views of code — but implements a minimal and approachable prototype suitable for research and reproducibility.

### Pipeline Summary

1. **Graph Builder (`extractor/graph_builder.py`)**

   * Extract AST
   * Extract IR
   * Build fused heterogeneous graph

2. **Node Encoder (`encoder/node_encoder.py`)**

   * Canonicalize text
   * Encode with SentenceTransformers
   * Insert embeddings into graph

3. **Fusion Model (`models/fusion_model.py`)**

   * Mean-pool embeddings
   * Shallow, interpretable MLP classifier

4. **Pipeline Orchestration (`pipeline.py`)**

   * Ties extraction → encoding → prediction under a unified CLI

### Data Flow Diagram

```mermaid
graph TD
    A[Solidity Source] --> B[Graph Builder]
    B --> C[Fused AST/IR Graph]
    C --> D[Node Encoder]
    D --> E[Enriched Graph]
    E --> F[Fusion MLP]
    F --> G[Prediction]
```

---

## Installation

### Requirements

* Python 3.10+
* `solc` available in PATH
* (Optional) **Slither** for richer IR extraction

### Setup

```bash
git clone https://github.com/0xEllipticCurve/MiniKatarina.git
cd MiniKatarina

python3 -m venv venv
source venv/bin/activate

pip install -e .
```

Test installation:

```bash
minikatarina --help
```

---

## Docker Support (Optional)

MiniKatarina includes an optional Docker environment for fully reproducible execution.

### Build the Image

```bash
docker build -t minikatarina .
```

### Analyze a Solidity Contract with Docker

```bash
docker run --rm -v $(pwd):/workspace minikatarina \
    minikatarina /workspace/contract.sol --model /workspace/models/fusion_tiny/model.pt
```

### Show CLI Help

```bash
docker run --rm minikatarina minikatarina --help
```

Notes:

* Slither may not be available inside Docker; MiniKatarina automatically falls back to its internal IR extractor.
* Docker is recommended for users who want a guaranteed consistent environment.

---

## Usage

### Analyze a Solidity Contract

```bash
minikatarina contract.sol --model models/fusion_tiny/model.pt
```

This outputs:

* Extraction logs
* Embedding logs
* Graph summary
* Predicted class and probabilities

### Predict on an Already-Enriched Graph

```bash
python katarina/scripts/predict.py \
   --model my_model.pt \
   --graph enriched.pkl
```

### Train the Fusion Model

```bash
python katarina/scripts/train_fusion.py \
    --graphs data/enriched_graphs \
    --labels data/labels.json \
    --out models/my_fusion \
    --epochs 20 \
    --classes 10
```

---

## Current Limitations

MiniKatarina is intentionally minimal and still evolving:

### **Model performance is limited**

* Trained on a very small dataset
* Predictions should **not** be considered security-critical

### **Extraction is incomplete**

* No CFG or DFG
* Relies on AST + IR only

### **Classifier is intentionally tiny**

* Mean-pooling + shallow MLP
* No graph neural networks (yet)

### **Not production-ready**

* No explanations
* No multi-label classification
* No cross-contract analysis

---

## Future Work

MiniKatarina provides a strong foundation for experimentation, and several improvements are planned:

1. **Larger and more diverse datasets**
2. **Richer graph extraction** (CFG/DFG, SSA IR)
3. **More advanced models** (GNNs, hybrid LLM–GNN architectures)
4. **Explainability features**
5. **Deployment improvements** (REST API, full Docker service, CI/CD integration)

---

## Why MiniKatarina Matters

Modern smart contract security increasingly requires **hybrid approaches** —
neither classical static analyzers nor pure ML are sufficient.

MiniKatarina shows how:

* **structural information** (graphs) and
* **semantic information** (embeddings)

can be combined in a small, interpretable system.
While still an early-stage prototype, it demonstrates the full methodology behind end-to-end ML-based smart contract analysis and serves as a foundation for future research and experimentation.


