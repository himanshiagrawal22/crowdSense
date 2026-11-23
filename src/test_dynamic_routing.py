from map_config import MapConfig
from navigation import CrowdAwareAStar
from dynamic_routing import DynamicRouteManager


map_config = MapConfig()

navigator = CrowdAwareAStar(
    graph=map_config.graph,
    coordinates=map_config.coordinates,
    risk_weight=1.0
)

route_manager = DynamicRouteManager(
    navigator
)


start_node = "A"
goal_node = "Exit"


# --------------------------------
# Situation 1
# Zone C is HIGH risk
# --------------------------------

risks_t1 = {
    "Zone A": {"risk": "LOW"},
    "Zone B": {"risk": "MEDIUM"},
    "Zone C": {"risk": "HIGH"}
}


result_t1 = route_manager.update_route(
    start_node,
    goal_node,
    risks_t1
)


print("----- TIME T1 -----")
print("Risks:", risks_t1)
print("Path:", result_t1["path"])
print("Cost:", result_t1["cost"])
print("Rerouted:", result_t1["rerouted"])


# --------------------------------
# Situation 2
# Crowd conditions improve
# --------------------------------

risks_t2 = {
    "Zone A": {"risk": "LOW"},
    "Zone B": {"risk": "LOW"},
    "Zone C": {"risk": "LOW"}
}


result_t2 = route_manager.update_route(
    start_node,
    goal_node,
    risks_t2
)


print("\n----- TIME T2 -----")
print("Risks:", risks_t2)
print("Path:", result_t2["path"])
print("Cost:", result_t2["cost"])
print("Rerouted:", result_t2["rerouted"])


# Test: Starting location changes, risks remain the same
print("\n----- START NODE CHANGE TEST -----")

result_new_start = route_manager.update_route(
    "B",
    "Exit",
    risks_t2
)

print("New Start:", "B")
print("Path:", result_new_start["path"])
print("Cost:", result_new_start["cost"])
print("Rerouted:", result_new_start["rerouted"])

assert result_new_start["path"] is not None
assert result_new_start["path"][0] == "B"

print("Start node change test: PASS")
