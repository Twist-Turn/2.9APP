
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from .config import Config

MODEL_PATH = os.path.join(Config.CHECKPOINT_DIR, "yield_model.pkl")

class YieldModel:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                f"Yield model checkpoint not found at {MODEL_PATH}. Please run train.py first."
            )
        self.model: RandomForestRegressor = joblib.load(MODEL_PATH)

    def predict_zone_yield(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
