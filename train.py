
"""Train the yield model on synthetic multimodal features (no GPT)."""
import os
from datetime import datetime, timedelta
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from models.config import Config
from models.data_loader import YieldDataManager, FieldContext
from models.multimodal_encoder import MultimodalEncoder

def generate_training_sample(ctx, mgr: YieldDataManager, enc: MultimodalEncoder):
    ndvi = mgr.generate_ndvi_series(ctx, days=180)
    weather = mgr.generate_weather_series(ctx, days=180)
    soil = mgr.generate_soil_and_terrain(ctx)
    hist = mgr.load_historical_yield_stats(ctx)
    feat = enc.encode_global_features(ctx, ndvi, weather, soil, hist)

    typical = hist["typical_yield_t_ha"]
    management_bonus = 0.0
    if ctx.irrigation_level == "high":
        management_bonus += 0.5
    if ctx.nitrogen_level == "high":
        management_bonus += 0.4
    if ctx.seed_type == "hybrid":
        management_bonus += 0.3
    noise = np.random.normal(0, 0.3)
    true_yield = max(0.5, typical + management_bonus + noise)
    return feat, true_yield

def main():
    mgr = YieldDataManager(Config)
    enc = MultimodalEncoder()

    X = []
    y = []
    crops = ["Maize", "Wheat", "Rice", "Soybean", "Cotton"]
    irrigation_levels = ["low", "medium", "high"]
    nitrogen_levels = ["low", "medium", "high"]
    seeds = ["traditional", "improved", "hybrid"]

    for _ in range(600):
        crop = np.random.choice(crops)
        ctx = FieldContext(
            region="Train-Region",
            crop=crop,
            planting_date=datetime.today() - timedelta(days=int(np.random.randint(0, 60))),
            irrigation_level=np.random.choice(irrigation_levels),
            nitrogen_level=np.random.choice(nitrogen_levels),
            seed_type=np.random.choice(seeds),
            farm_size_ha=float(np.random.uniform(2, 20)),
            notes="",
        )
        feat, target = generate_training_sample(ctx, mgr, enc)
        X.append(feat)
        y.append(target)

    X = np.vstack(X)
    y = np.array(y, dtype=float)

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=8,
        random_state=42,
    )
    model.fit(X, y)

    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(Config.CHECKPOINT_DIR, "yield_model.pkl")
    joblib.dump(model, path)
    print(f"Trained yield model saved to {path}")

if __name__ == "__main__":
    main()
