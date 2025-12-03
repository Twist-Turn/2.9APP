
import os
from typing import Dict, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import Config

class YieldVisualizer:
    def __init__(self):
        self.img_dir = Config.IMG_DIR

    def make_figure(
        self,
        ndvi: pd.DataFrame,
        growth_timeline: pd.DataFrame,
        zone_yields: Dict[Tuple[int, int], float],
        ensemble_info: Dict,
        output_name: str,
        nx_z: int,
        ny_z: int,
    ) -> str:
        fig, axes = plt.subplots(2, 2, figsize=(11, 6))
        ax1, ax2, ax3, ax4 = axes.ravel()

        ax1.plot(ndvi["date"], ndvi["ndvi"])
        ax1.set_title("NDVI time series")
        ax1.set_ylabel("NDVI")
        ax1.grid(True, alpha=0.3)

        stages = growth_timeline["stage"].values
        unique_stages = list(dict.fromkeys(stages))
        counts = [stages.tolist().count(s) for s in unique_stages]
        ax2.bar(range(len(unique_stages)), counts)
        ax2.set_xticks(range(len(unique_stages)))
        ax2.set_xticklabels(unique_stages, rotation=45)
        ax2.set_title("Growth stage distribution")
        ax2.set_ylabel("Days in stage")

        grid = np.zeros((ny_z, nx_z), dtype=float)
        for (i, j), y in zone_yields.items():
            grid[ny_z - 1 - j, i] = y
        im = ax3.imshow(grid, aspect="auto")
        ax3.set_title("Zone-specific yield (t/ha)")
        fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

        ax4.axis("off")
        txt_lines = [
            f"Mean yield: {ensemble_info['mean_yield']:.2f} t/ha",
            f"Std dev: {ensemble_info['std_yield']:.2f} t/ha",
            f"Coeff. of variation: {ensemble_info['cv']:.2f}",
            f"Uncertainty level: {ensemble_info['uncertainty_level']}",
        ]
        ax4.text(0.02, 0.98, "\n".join(txt_lines), va="top", ha="left")

        plt.tight_layout()
        os.makedirs(self.img_dir, exist_ok=True)
        path = os.path.join(self.img_dir, output_name)
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path
