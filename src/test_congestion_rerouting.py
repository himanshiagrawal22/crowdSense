
from risk import RiskManager
from navigation import CrowdAwareAStar
from dynamic_routing import DynamicRouteManager


def main():

    # Controlled venue graph
    graph = {
        "A": {"B": 2, "D": 3},
        "B": {"A": 2, "C": 2},
        "C": {"B": 2, "Exit": 2},
        "D": {"A": 3, "E": 3},
        "E": {"D": 3, "Exit": 2},
        "Exit": {"C": 2, "E": 2}
    }

    coordinates = {
        "A": (0, 0),
        "B": (2, 0),
        "C": (4, 0),
        "D": (0, 3),
        "E": (3, 3),
        "Exit": (6, 0)
    }

    risk_manager = RiskManager(
        zone_capacities={
            "Zone A": 8,
            "Zone B": 8,
            "Zone C": 8
        }
    )

    navigator = CrowdAwareAStar(
        graph=graph,
        coordinates=coordinates,
        risk_weight=1.0
    )

    route_manager = DynamicRouteManager(navigator)

    # Scenario 1: Normal movement
    normal_risks = risk_manager.calculate_all_zones(
        {
            "Zone A": 2,
            "Zone B": 2,
            "Zone C": 2
        },
        {
            "Zone A": 30.0,
            "Zone B": 30.0,
            "Zone C": 30.0
        }
    )

    route1 = route_manager.update_route(
        "A", "Exit", normal_risks
    )

    print("Normal route:", route1["path"])

    assert route1["path"] == [
        "A", "B", "C", "Exit"
    ]

    # Scenario 2: Zone B becomes congested
    congested_risks = risk_manager.calculate_all_zones(
        {
            "Zone A": 2,
            "Zone B": 4,
            "Zone C": 2
        },
        {
            "Zone A": 30.0,
            "Zone B": 5.0,
            "Zone C": 30.0
        }
    )

    assert congested_risks["Zone B"]["risk"] == "HIGH"

    route2 = route_manager.update_route(
        "A", "Exit", congested_risks
    )

    print("Congested route:", route2["path"])
    print("Rerouted:", route2["rerouted"])

    assert route2["path"] == [
        "A", "D", "E", "Exit"
    ]

    assert route2["rerouted"] is True

    # Scenario 3: No changes - reuse route
    route3 = route_manager.update_route(
        "A", "Exit", congested_risks
    )

    assert route3["path"] == route2["path"]
    assert route3["rerouted"] is False

    print("Unchanged route reused: PASS")

    # Scenario 4: Start location changes
    route4 = route_manager.update_route(
        "D", "Exit", congested_risks
    )

    print("Updated start route:", route4["path"])

    assert route4["path"] == [
        "D", "E", "Exit"
    ]

    # Scenario 5: Congestion clears
    route5 = route_manager.update_route(
        "A", "Exit", normal_risks
    )

    print("Recovered route:", route5["path"])

    assert route5["path"] == [
        "A", "B", "C", "Exit"
    ]

    print(
        "\nAll congestion-aware "
        "dynamic rerouting tests: PASS"
    )


if __name__ == "__main__":
    main()
