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

    route_manager = DynamicRouteManager(
        navigator
    )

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
                "A", "D", "E", "Exit"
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
                "A", "D", "E", "Exit"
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

    for index, case in enumerate(
        test_cases,
        start=1
    ):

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
        print(
            "Path:",
            format_path(path)
        )
        print(
            "Expected Path:",
            format_path(
                case["expected_path"]
            )
        )
        print(
            f"Rerouted: {rerouted}"
        )
        print(
            "Expected Rerouted:",
            case["expected_rerouted"]
        )
        print(
            f"Cost: {cost}"
        )
        print(
            "Result:",
            "PASS" if passed else "FAIL"
        )

    accuracy = (
        correct / len(test_cases)
    ) * 100

    print("\n==============================================")
    print(
        f"Correct Cases: "
        f"{correct}/{len(test_cases)}"
    )
    print(
        f"Rule Consistency Accuracy: "
        f"{accuracy:.2f}%"
    )
    print("==============================================")


if __name__ == "__main__":
    main()