
from typing import Dict, Tuple
import numpy as np

class EnsembleUncertainty:
    def estimate_uncertainty(self, zone_yields: Dict[Tuple[int, int], float]) -> Dict:
        vals = np.array(list(zone_yields.values()), dtype=float)
        mean = float(vals.mean())
        std = float(vals.std() + 1e-6)
        cv = float(std / max(1e-3, mean))
        return {
            "mean_yield": mean,
            "std_yield": std,
            "cv": cv,
            "uncertainty_level": "high" if cv > 0.25 else ("medium" if cv > 0.1 else "low"),
        }
