# -------------------------------------------------------------------
# MiniKatarina — Full Docker Environment with Slither + solc-select
# Base image: Ubuntu + Python 3.10 + system dependencies
# -------------------------------------------------------------------

FROM python:3.10-slim

# Avoid interactive apt issues
ENV DEBIAN_FRONTEND=noninteractive

# -------------------------------------------------------------------
# Install system tools, solc-select, Slither dependencies
# -------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl build-essential python3-dev \
    libssl-dev libffi-dev \
    && rm -rf /var/lib/apt/lists/*


# -------------------------------------------------------------------
# Install solc-select
# -------------------------------------------------------------------
RUN pip install solc-select

# Install a commonly used Solidity version (you can add more)
RUN solc-select install 0.8.20 && solc-select use 0.8.20

# -------------------------------------------------------------------
# Install Slither
# -------------------------------------------------------------------
RUN pip install slither-analyzer

# -------------------------------------------------------------------
# Copy MiniKatarina source into the container
# -------------------------------------------------------------------
WORKDIR /app
COPY . /app

# -------------------------------------------------------------------
# Install MiniKatarina as a Python package
# -------------------------------------------------------------------
RUN pip install -e .

# -------------------------------------------------------------------
# Pre-download the SentenceTransformer model to avoid re-downloads
# -------------------------------------------------------------------
RUN python3 - <<EOF
from sentence_transformers import SentenceTransformer
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
EOF

# -------------------------------------------------------------------
# Entry point (default command)
# -------------------------------------------------------------------
ENTRYPOINT ["minikatarina"]

