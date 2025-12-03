
from typing import Dict
import numpy as np
import pandas as pd
from .data_loader import FieldContext

class MultimodalEncoder:
    def encode_global_features(
        self,
        ctx: FieldContext,
        ndvi: pd.DataFrame,
        weather: pd.DataFrame,
        soil: Dict,
        hist_yield: Dict,
    ) -> np.ndarray:
        ndvi_vals = ndvi["ndvi"].values
        w_temp = weather["temp"].values
        w_rain = weather["rain"].values

        ndvi_mean = float(ndvi_vals.mean())
        ndvi_max = float(ndvi_vals.max())
        ndvi_min = float(ndvi_vals.min())
        ndvi_std = float(ndvi_vals.std())
        ndvi_trend = float(ndvi_vals[-30:].mean() - ndvi_vals[:30].mean())

        temp_mean = float(w_temp.mean())
        rain_total = float(w_rain.sum())
        rain_mean = float(w_rain.mean())

        soil_ph = soil["soil_ph"]
        soil_org = soil["soil_organic"]
        slope = soil["slope"]
        elev = soil["elevation"]

        crop_map = {"Maize": 0, "Wheat": 1, "Rice": 2, "Soybean": 3, "Cotton": 4}
        crop_idx = crop_map.get(ctx.crop, 0)
        crop_one_hot = np.zeros(5, dtype="float32")
        crop_one_hot[crop_idx] = 1.0

        irrigation_map = {"low": 0.0, "medium": 0.5, "high": 1.0}
        nitrogen_map = {"low": 0.0, "medium": 0.5, "high": 1.0}
        seed_map = {"traditional": 0.0, "improved": 0.5, "hybrid": 1.0}

        irrigation_score = irrigation_map.get(ctx.irrigation_level, 0.5)
        nitrogen_score = nitrogen_map.get(ctx.nitrogen_level, 0.5)
        seed_score = seed_map.get(ctx.seed_type, 0.7)

        typical_yield = hist_yield["typical_yield_t_ha"]

        features = np.concatenate(
            [
                np.array(
                    [
                        ndvi_mean,
                        ndvi_max,
                        ndvi_min,
                        ndvi_std,
                        ndvi_trend,
                        temp_mean,
                        rain_total,
                        rain_mean,
                        soil_ph,
                        soil_org,
                        slope,
                        elev,
                        irrigation_score,
                        nitrogen_score,
                        seed_score,
                        typical_yield,
                        ctx.farm_size_ha,
                    ],
                    dtype="float32",
                ),
                crop_one_hot,
            ]
        )
        return features

    def encode_zone_features(self, global_features: np.ndarray, zone_i: int, zone_j: int, nx: int, ny: int) -> np.ndarray:
        zone_factor = 1.0 + 0.02 * (zone_i - nx / 2) + 0.02 * (zone_j - ny / 2)
        feat = global_features.copy()
        feat[0:5] *= zone_factor
        return feat
