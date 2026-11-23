
from risk import RiskManager


def main():
    manager = RiskManager(
        zone_capacities={
            "Zone A": 8,
            "Zone B": 8,
            "Zone C": 8
        },
        zone_speed_thresholds={
            "Zone A": 10.0,
            "Zone B": 20.0,
            "Zone C": 15.0
        }
    )

    test_cases = [
        ("Zone A", 4, 12.0, "MEDIUM"),
        ("Zone A", 4, 8.0, "HIGH"),
        ("Zone B", 4, 15.0, "HIGH"),
        ("Zone B", 4, 25.0, "MEDIUM"),
        ("Zone C", 2, 5.0, "LOW"),
        ("Zone C", 8, 30.0, "HIGH")
    ]

    correct = 0

    for zone, count, speed, expected in test_cases:
        result = manager.calculate_zone_risk(
            zone,
            count,
            average_speed=speed
        )

        predicted = result["risk"]
        passed = predicted == expected

        if passed:
            correct += 1

        print(
            f"{zone} | Count: {count} | "
            f"Speed: {speed} | "
            f"Expected: {expected} | "
            f"Predicted: {predicted} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nCorrect Cases:", correct, "/", len(test_cases))

    assert correct == len(test_cases), (
        "Adaptive congestion tests failed."
    )

    print("All adaptive congestion tests: PASS")


if __name__ == "__main__":
    main()
