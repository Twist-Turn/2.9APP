
import os
import uuid
from flask import Flask, render_template, request, flash
from models.config import Config
from models.data_loader import YieldDataManager
from models.multimodal_encoder import MultimodalEncoder
from models.yield_model import YieldModel
from models.temporal_model import TemporalGrowthModel
from models.gnn_spatial import SpatialGNN
from models.ensemble import EnsembleUncertainty
from models.rl_optimizer import YieldRLAdvisor
from models.insight_generator import generate_report_insight
from models.viz import YieldVisualizer

def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")

    data_mgr = YieldDataManager(Config)
    encoder = MultimodalEncoder()
    temporal = TemporalGrowthModel()
    spatial = SpatialGNN()
    ensemble = EnsembleUncertainty()
    rl_advisor = YieldRLAdvisor()
    visualizer = YieldVisualizer()

    try:
        yield_model = YieldModel()
        yield_model_error = None
    except RuntimeError as e:
        yield_model = None
        yield_model_error = str(e)

    @app.route("/", methods=["GET", "POST"])
    def index():
        nonlocal yield_model, yield_model_error
        regions = ["Region-001", "Region-002", "Highland-belt", "Irrigated-plain"]
        crops = ["Maize", "Wheat", "Rice", "Soybean", "Cotton"]
        irrigation_levels = [("low", "Low"), ("medium", "Medium"), ("high", "High")]
        nitrogen_levels = [("low", "Low"), ("medium", "Medium"), ("high", "High")]
        seed_types = [("traditional", "Traditional"), ("improved", "Improved"), ("hybrid", "Hybrid")]

        if request.method == "POST":
            try:
                if yield_model is None:
                    raise RuntimeError(yield_model_error or "Yield model not initialized. Run train.py first.")

                ctx = data_mgr.build_context(request.form)
                ndvi = data_mgr.generate_ndvi_series(ctx, days=180)
                weather = data_mgr.generate_weather_series(ctx, days=180)
                soil = data_mgr.generate_soil_and_terrain(ctx)
                hist = data_mgr.load_historical_yield_stats(ctx)

                global_feat = encoder.encode_global_features(ctx, ndvi, weather, soil, hist)

                nx_z = Config.N_ZONES_X
                ny_z = Config.N_ZONES_Y
                zones = data_mgr.build_zone_grid(ctx, nx_z, ny_z)

                import numpy as np
                X_zone = []
                zone_keys = []
                for (i, j) in zones:
                    zone_feat = encoder.encode_zone_features(global_feat, i, j, nx_z, ny_z)
                    X_zone.append(zone_feat)
                    zone_keys.append((i, j))
                X_zone = np.vstack(X_zone)

                preds = yield_model.predict_zone_yield(X_zone)
                zone_yields = {zone_keys[i]: float(preds[i]) for i in range(len(zone_keys))}

                smoothed = spatial.smooth_yields(zone_yields, nx_z, ny_z, iters=1)

                ens_info = ensemble.estimate_uncertainty(smoothed)

                growth_info = temporal.estimate_growth_stages(ndvi)
                growth_timeline = growth_info["timeline"]

                mean_yield = ens_info["mean_yield"]
                typical_yield = hist["typical_yield_t_ha"]
                rl_rec = rl_advisor.recommend(mean_yield, typical_yield, ens_info["uncertainty_level"])

                deviation_pct = (mean_yield - typical_yield) / max(0.1, typical_yield) * 100.0
                if deviation_pct < -20:
                    alert_level = "low_yield_risk"
                elif deviation_pct > 20:
                    alert_level = "high_yield_opportunity"
                else:
                    alert_level = "normal"

                img_name = f"yield_dashboard_{uuid.uuid4().hex}.png"
                img_rel = os.path.join("generated", img_name)
                visualizer.make_figure(
                    ndvi=ndvi,
                    growth_timeline=growth_timeline,
                    zone_yields=smoothed,
                    ensemble_info=ens_info,
                    output_name=img_name,
                    nx_z=nx_z,
                    ny_z=ny_z,
                )

                ctx_summary = f"Region={ctx.region}, crop={ctx.crop}, farm_size={ctx.farm_size_ha} ha, irrigation={ctx.irrigation_level}, nitrogen={ctx.nitrogen_level}, seed={ctx.seed_type}"
                numeric_summary = {
                    "mean_yield": round(mean_yield, 2),
                    "typical_yield": round(typical_yield, 2),
                    "deviation_pct": round(deviation_pct, 1),
                    "uncertainty_level": ens_info["uncertainty_level"],
                    "current_stage": growth_info["current_stage"],
                }
                insight_text = generate_report_insight(ctx_summary, numeric_summary, rl_rec["text"])

                metrics = {
                    "mean_yield": round(mean_yield, 2),
                    "typical_yield": round(typical_yield, 2),
                    "deviation_pct": round(deviation_pct, 1),
                    "uncertainty_level": ens_info["uncertainty_level"],
                    "current_stage": growth_info["current_stage"],
                    "alert_level": alert_level,
                }

                return render_template(
                    "results.html",
                    ctx=ctx,
                    metrics=metrics,
                    rl_rec=rl_rec,
                    insight_text=insight_text,
                    image_path=img_rel,
                )
            except Exception as e:
                flash(f"Yield forecasting failed: {e}", "danger")

        return render_template(
            "index.html",
            regions=regions,
            crops=crops,
            irrigation_levels=irrigation_levels,
            nitrogen_levels=nitrogen_levels,
            seed_types=seed_types,
        )

    @app.route("/api/health")
    def health():
        return {"status": "ok", "feature": "crop_yield_growth_forecasting_no_gpt"}

    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5009)), debug=True)
