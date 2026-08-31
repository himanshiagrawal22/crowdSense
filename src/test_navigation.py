from map_config import MapConfig
from navigation import CrowdAwareAStar


map_config = MapConfig()

navigator = CrowdAwareAStar(
    graph=map_config.graph,
    coordinates=map_config.coordinates,
    risk_weight=1.0
)


# Simulated real-time crowd risks
zone_risks = {
    "Zone A": {
        "risk": "LOW"
    },

    "Zone B": {
        "risk": "MEDIUM"
    },

    "Zone C": {
        "risk": "HIGH"
    }
}


start_zone = "Zone A"

start_node = map_config.get_map_node(
    start_zone
)

goal_node = "Exit"


path, cost = navigator.find_path(
    start_node,
    goal_node,
    zone_risks
)


print("Start Zone:", start_zone)
print("Start Map Node:", start_node)

print(
    "Zone Risks:",
    {
        zone: info["risk"]
        for zone, info in zone_risks.items()
    }
)

print("Recommended Path:", path)
print("Total Route Cost:", cost)