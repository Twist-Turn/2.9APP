
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import random
import math
import pandas as pd

@dataclass
class FieldContext:
    region: str
    crop: str
    planting_date: datetime
    irrigation_level: str
    nitrogen_level: str
    seed_type: str
    farm_size_ha: float
    notes: str

class YieldDataManager:
    def __init__(self, cfg_cls):
        self.cfg = cfg_cls

    def build_context(self, form) -> FieldContext:
        region = form.get("region") or "Region-001"
        crop = form.get("crop") or "Maize"
        from datetime import datetime
        planting_date_str = form.get("planting_date") or datetime.today().strftime("%Y-%m-%d")
        try:
            planting_date = datetime.strptime(planting_date_str, "%Y-%m-%d")
        except Exception:
            planting_date = datetime.today()
        irrigation_level = form.get("irrigation_level") or "medium"
        nitrogen_level = form.get("nitrogen_level") or "medium"
        seed_type = form.get("seed_type") or "hybrid"
        farm_size_ha = float(form.get("farm_size_ha") or 5.0)
        notes = form.get("notes") or ""
        return FieldContext(
            region=region,
            crop=crop,
            planting_date=planting_date,
            irrigation_level=irrigation_level,
            nitrogen_level=nitrogen_level,
            seed_type=seed_type,
            farm_size_ha=farm_size_ha,
            notes=notes,
        )

    def generate_ndvi_series(self, ctx: FieldContext, days: int = 180) -> pd.DataFrame:
        start = ctx.planting_date
        dates = [start + timedelta(days=i) for i in range(days)]
        vals = []
        for i in range(days):
            t = i / max(1, days - 1)
            if t < 0.1:
                base = 0.15 + 0.4 * t
            elif t < 0.5:
                base = 0.2 + 0.6 * t
            elif t < 0.8:
                base = 0.7 - 0.3 * (t - 0.5)
            else:
                base = 0.5 - 0.4 * (t - 0.8)
            weather_noise = random.uniform(-0.03, 0.03)
            management_bonus = 0.0
            if ctx.irrigation_level == "high":
                management_bonus += 0.03
            if ctx.nitrogen_level == "high":
                management_bonus += 0.03
            if ctx.seed_type == "hybrid":
                management_bonus += 0.02
            ndvi = max(0.05, min(0.9, base + weather_noise + management_bonus))
            vals.append(ndvi)
        return pd.DataFrame({"date": dates, "ndvi": vals})

    def generate_weather_series(self, ctx: FieldContext, days: int = 180) -> pd.DataFrame:
        start = ctx.planting_date
        dates = [start + timedelta(days=i) for i in range(days)]
        rows = []
        for d in dates:
            doy = d.timetuple().tm_yday
            temp = 25 + 7 * math.sin(2 * math.pi * doy / 365.0) + random.uniform(-2, 2)
            rain = max(0.0, random.gauss(3, 4))
            humidity = min(100, max(20, random.gauss(60, 10)))
            rows.append({"date": d, "temp": temp, "rain": rain, "humidity": humidity})
        return pd.DataFrame(rows)

    def generate_soil_and_terrain(self, ctx: FieldContext) -> Dict:
        import random
        return {
            "soil_ph": random.uniform(5.5, 7.8),
            "soil_organic": random.uniform(0.8, 3.5),
            "soil_texture": random.choice(["sandy", "loam", "clay"]),
            "slope": random.uniform(0, 8),
            "elevation": random.uniform(100, 400),
        }

    def load_historical_yield_stats(self, ctx: FieldContext) -> Dict:
        base = {
            "Maize": 4.5,
            "Wheat": 3.8,
            "Rice": 5.2,
            "Soybean": 2.6,
            "Cotton": 2.1,
        }.get(ctx.crop, 3.5)
        return {
            "typical_yield_t_ha": base,
            "p10": base * 0.7,
            "p90": base * 1.3,
        }

    def build_zone_grid(self, ctx: FieldContext, nx: int, ny: int) -> List[Tuple[int, int]]:
        return [(i, j) for i in range(nx) for j in range(ny)]
