
from typing import Dict
import pandas as pd

class TemporalGrowthModel:
    def estimate_growth_stages(self, ndvi: pd.DataFrame) -> Dict:
        vals = ndvi["ndvi"].values
        n = len(vals)
        stages = []
        for i, _ in enumerate(vals):
            t = i / max(1, n - 1)
            if t < 0.15:
                stage = "Emergence"
            elif t < 0.45:
                stage = "Vegetative"
            elif t < 0.7:
                stage = "Reproductive"
            elif t < 0.9:
                stage = "Grain filling"
            else:
                stage = "Maturity"
            stages.append(stage)
        ndvi = ndvi.copy()
        ndvi["stage"] = stages
        return {"timeline": ndvi, "current_stage": stages[-1]}
