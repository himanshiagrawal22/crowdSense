from map_config import MapConfig
from navigation import CrowdAwareAStar


def calculate_distance_cost(path, graph):
    if path is None:
        return float("inf")

    total = 0

    for i in range(len(path) - 1):
        current_node = path[i]
        next_node = path[i + 1]

        total += graph[current_node][next_node]

    return total


def calculate_high_risk_nodes(path, navigator, zone_risks):
    if path is None:
        return 0

    count = 0

    # Start node is already occupied,
    # so evaluate nodes entered after start.
    for node in path[1:]:
        risk = navigator.get_node_risk(
            node,
            zone_risks
        )

        if risk == "HIGH":
            count += 1

    return count


def run_scenario(
    scenario_name,
    navigator,
    graph,
    zone_risks,
    start,
    goal
):
    path, weighted_cost = navigator.find_path(
        start,
        goal,
        zone_risks
    )

    distance_cost = calculate_distance_cost(
        path,
        graph
    )

    high_risk_nodes = calculate_high_risk_nodes(
        path,
        navigator,
        zone_risks
    )

    print("\n------------------------------------------")
    print(f"Scenario: {scenario_name}")
    print("------------------------------------------")

    print(f"Zone Risks: {zone_risks}")
    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print(f"Selected Path: {' -> '.join(path)}")

    print(f"Travel Cost: {distance_cost:.2f}")
    print(f"Crowd-Aware Weighted Cost: {weighted_cost:.2f}")
    print(f"HIGH-Risk Nodes Entered: {high_risk_nodes}")

    return {
        "path": path,
        "distance_cost": distance_cost,
        "weighted_cost": weighted_cost,
        "high_risk_nodes": high_risk_nodes
    }


def main():

    map_config = MapConfig()

    navigator = CrowdAwareAStar(
        map_config.graph,
        map_config.coordinates,
        risk_weight=1.0
    )

    print("\n==========================================")
    print("      CROWD-AWARE A* EVALUATION")
    print("==========================================")

    # Scenario 1:
    # No crowd risk. Shortest route should be preferred.
    scenario_1_risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "LOW"},
        "Zone C": {"risk": "LOW"}
    }

    result_1 = run_scenario(
        "All Zones LOW",
        navigator,
        map_config.graph,
        scenario_1_risks,
        "A",
        "Exit"
    )

    # Scenario 2:
    # Direct route contains MEDIUM/HIGH-risk zones.
    scenario_2_risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "MEDIUM"},
        "Zone C": {"risk": "HIGH"}
    }

    result_2 = run_scenario(
        "B MEDIUM and C HIGH",
        navigator,
        map_config.graph,
        scenario_2_risks,
        "A",
        "Exit"
    )

    # Scenario 3:
    # B is HIGH but C is LOW.
    scenario_3_risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "HIGH"},
        "Zone C": {"risk": "LOW"}
    }

    result_3 = run_scenario(
        "B HIGH and C LOW",
        navigator,
        map_config.graph,
        scenario_3_risks,
        "A",
        "Exit"
    )

    print("\n==========================================")
    print("              SUMMARY")
    print("==========================================")

    print(
        "Scenario 1 Path:",
        " -> ".join(result_1["path"])
    )

    print(
        "Scenario 2 Path:",
        " -> ".join(result_2["path"])
    )

    print(
        "Scenario 3 Path:",
        " -> ".join(result_3["path"])
    )

    print("==========================================")


if __name__ == "__main__":
    main()