from person_risk import PersonRiskManager
from safe_direction import SafeDirectionManager


person_risk_manager = PersonRiskManager()
safe_direction_manager = SafeDirectionManager()


zone_risks = {
    "Zone A": {
        "risk": "LOW",
        "occupancy_ratio": 0.30
    },
    "Zone B": {
        "risk": "MEDIUM",
        "occupancy_ratio": 0.60
    },
    "Zone C": {
        "risk": "HIGH",
        "occupancy_ratio": 0.90
    }
}


current_zone = "Zone B"
direction = "Right"


person_risk_info = person_risk_manager.calculate_person_risk(
    current_zone,
    direction,
    zone_risks
)

safe_info = safe_direction_manager.recommend(
    current_zone,
    direction,
    zone_risks
)


print("Current Zone:", current_zone)
print("Direction:", direction)
print("Target Zone:", person_risk_info["target_zone"])
print("Person Risk:", person_risk_info["risk"])
print("Safe Direction:", safe_info["safe_direction"])
print("Safe Zone:", safe_info["safe_zone"])