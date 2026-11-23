
from risk import RiskManager


def main():
    manager = RiskManager(
        zone_capacities={
            "Zone A": 8,
            "Zone B": 8,
            "Zone C": 8
        },
        slow_speed_threshold=15.0,
        congestion_occupancy_threshold=0.50
    )

    test_cases = [
        ("Slow crowded zone", "Zone A", 4, 5.0, "HIGH"),
        ("Fast crowded zone", "Zone A", 4, 25.0, "MEDIUM"),
        ("Slow empty zone", "Zone B", 0, 0.0, "LOW"),
        ("Slow sparse zone", "Zone B", 2, 5.0, "LOW"),
        ("High occupancy", "Zone C", 7, 30.0, "HIGH"),
        ("No speed available", "Zone C", 4, None, "MEDIUM"),
    ]

    for name, zone, count, speed, expected in test_cases:
        result = manager.calculate_zone_risk(
            zone,
            count,
            average_speed=speed
        )

        actual = result["risk"]

        print(
            f"{name}: "
            f"Expected={expected}, "
            f"Actual={actual}"
        )

        assert actual == expected, (
            f"{name} failed: expected {expected}, got {actual}"
        )

    print("\nAll HIGH congestion verification tests: PASS")


if __name__ == "__main__":
    main()
