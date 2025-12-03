
# Feature 9 – Crop Yield & Growth Forecasting (No GPT)

This is the same architecture as the GPT-enabled version, but **completely without GPT**.
All outputs (numbers + text) are generated from:

- Synthetic NDVI, weather, soil, and historical yield generators
- Multimodal feature encoder
- RandomForest-based yield model (trainable via `train.py`)
- Temporal growth stage estimator
- Spatial grid-based smoothing (GNN-style)
- Ensemble-style uncertainty metrics
- RL-style management recommendation
- Deterministic narrative generator (no external APIs)

## Setup

```bash
cd feature9_crop_yield_no_gpt
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

## Run the Flask app

```bash
python app.py
```

Open `http://localhost:5009` in your browser.
