
from map_config import MapConfig
from navigation import CrowdAwareAStar
from dynamic_routing import DynamicRouteManager


def format_path(path):
    if path is None:
        return "NO PATH"

    return " -> ".join(path)


def main():
    map_config = MapConfig()

    navigator = CrowdAwareAStar(
        map_config.graph,
        map_config.coordinates,
        risk_weight=1.0
    )

    route_manager = DynamicRouteManager(navigator)

    start = "A"
    goal = "Exit"

    test_cases = [
        {
            "name": "Initial risky condition",
            "risks": {
                "Zone A": {"risk": "LOW"},
                "Zone B": {"risk": "MEDIUM"},
                "Zone C": {"risk": "HIGH"}
            },
            "expected_path": [
                "A", "B", "E", "Exit"
            ],
            "expected_rerouted": False
        },
        {
            "name": "Same risks - no unnecessary reroute",
            "risks": {
                "Zone A": {"risk": "LOW"},
                "Zone B": {"risk": "MEDIUM"},
                "Zone C": {"risk": "HIGH"}
            },
            "expected_path": [
                "A", "B", "E", "Exit"
            ],
            "expected_rerouted": False
        },
        {
            "name": "Crowd clears - shorter path becomes safe",
            "risks": {
                "Zone A": {"risk": "LOW"},
                "Zone B": {"risk": "LOW"},
                "Zone C": {"risk": "LOW"}
            },
            "expected_path": [
                "A", "B", "C", "Exit"
            ],
            "expected_rerouted": True
        },
        {
            "name": "Risk changes but optimal path remains same",
            "risks": {
                "Zone A": {"risk": "LOW"},
                "Zone B": {"risk": "HIGH"},
                "Zone C": {"risk": "LOW"}
            },
            "expected_path": [
                "A", "D", "E", "Exit"
            ],
            "expected_rerouted": True
        }
    ]

    correct = 0

    print("\n==============================================")
    print("       DYNAMIC REROUTING EVALUATION")
    print("==============================================")

    for index, case in enumerate(test_cases, start=1):

        result = route_manager.update_route(
            start,
            goal,
            case["risks"]
        )

        path = result["path"]
        rerouted = result["rerouted"]
        cost = result.get("cost", "REUSED")

        passed = (
            path == case["expected_path"]
            and rerouted == case["expected_rerouted"]
        )

        if passed:
            correct += 1

        print(f"\nScenario {index}: {case['name']}")
        print("Path:", format_path(path))
        print(
            "Expected Path:",
            format_path(case["expected_path"])
        )
        print("Rerouted:", rerouted)
        print(
            "Expected Rerouted:",
            case["expected_rerouted"]
        )
        print("Cost:", cost)
        print("Result:", "PASS" if passed else "FAIL")

    accuracy = (correct / len(test_cases)) * 100

    print("\n==============================================")
    print(f"Correct Cases: {correct}/{len(test_cases)}")
    print(f"Rule Consistency Accuracy: {accuracy:.2f}%")
    print("==============================================")

    return correct == len(test_cases)


def additional_navigation_tests():
    print("\n===== UPDATED NAVIGATION VERIFICATION =====")

    map_config = MapConfig()

    navigator = CrowdAwareAStar(
        graph=map_config.graph,
        coordinates=map_config.coordinates,
        risk_weight=1.0
    )

    route_manager = DynamicRouteManager(navigator)

    risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "MEDIUM"},
        "Zone C": {"risk": "HIGH"}
    }

    # Test 1: Initial route
    result_1 = route_manager.update_route(
        "A", "Exit", risks
    )

    assert result_1["path"] is not None
    assert result_1["path"][0] == "A"
    assert result_1["path"][-1] == "Exit"
    assert result_1["rerouted"] is False

    print("Initial route:", result_1["path"])
    print("Initial route test: PASS")

    # Test 2: Route caching
    result_2 = route_manager.update_route(
        "A", "Exit", risks
    )

    assert result_2["path"] == result_1["path"]
    assert result_2["cost"] == result_1["cost"]
    assert result_2["rerouted"] is False

    print("Route caching test: PASS")

    # Test 3: Starting location changes
    result_3 = route_manager.update_route(
        "B", "Exit", risks
    )

    assert result_3["path"] is not None
    assert result_3["path"][0] == "B"

    print("Starting location change test: PASS")

    # Test 4: UNKNOWN risk classification
    for node in ["D", "E", "Entrance", "Exit"]:
        assert (
            navigator.get_node_risk(node, risks)
            == "UNKNOWN"
        )

    print("Unknown-risk classification test: PASS")

    # Test 5: HIGH-risk avoidance
    high_risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "HIGH"},
        "Zone C": {"risk": "LOW"}
    }

    result_5 = route_manager.update_route(
        "A", "Exit", high_risks
    )

    assert result_5["path"] is not None
    assert "B" not in result_5["path"]

    print("High-risk avoidance test: PASS")

    print("\nAll additional navigation checks passed!")


if __name__ == "__main__":
    original_passed = main()
    additional_navigation_tests()

    if not original_passed:
        raise SystemExit(
            "Original dynamic rerouting evaluation failed."
        )
