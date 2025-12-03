
from typing import Dict

class YieldRLAdvisor:
    def recommend(self, mean_yield: float, hist_typical: float, uncertainty_level: str) -> Dict:
        deviation = mean_yield - hist_typical
        if deviation < -0.8:
            rec = "Significant yield risk – prioritize drought-tolerant varieties, irrigation scheduling, and early pest scouting."
        elif deviation < -0.3:
            rec = "Yield likely below usual – improve nitrogen management, consider supplemental irrigation, and reduce plant stress."
        elif deviation < 0.3:
            rec = "Yield near historical norm – maintain current practices but monitor critical growth stages closely."
        else:
            rec = "Yield above historical trend – maintain practices and capture upside with timely harvest and storage planning."

        if uncertainty_level == "high":
            rec += " Uncertainty is high – plan conservative input investments and update decisions with new data."
        elif uncertainty_level == "medium":
            rec += " Uncertainty is moderate – track mid-season signals and adjust if needed."

        return {"deviation": deviation, "text": rec}
