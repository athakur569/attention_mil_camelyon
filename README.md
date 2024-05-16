# Attention-MIL on Camelyon16

This repo demonstrates an Attention-based Multiple Instance Learning (MIL) model for Whole Slide Image (WSI) classification using Camelyon16 patches.

The pipeline:
1. Pre-extract features from patches using a CNN (e.g., ResNet).
2. Train an Attention-MIL model to aggregate patch features into a slide-level prediction.

## Usage
```bash
python -m src.train --config experiments/config.yaml