
from typing import Dict

def generate_report_insight(ctx_summary: str, numeric_summary: Dict, rec_text: str) -> str:
    return (
        "Crop yield forecast summary based on NDVI, weather, soil and historical yields. "
        f"Context: {ctx_summary}. "
        f"Numbers: {numeric_summary}. "
        "Interpretation: " + rec_text
    )
