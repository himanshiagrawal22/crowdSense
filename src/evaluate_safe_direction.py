from safe_direction import SafeDirectionManager


def main():

    manager = SafeDirectionManager()

    zone_risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "MEDIUM"},
        "Zone C": {"risk": "HIGH"}
    }

    test_cases = [
        # current zone, movement,
        # expected direction, expected zone

        (
            "Zone B",
            "Right",
            "Left",
            "Zone A"
        ),

        (
            "Zone B",
            "Left",
            "Left",
            "Zone A"
        ),

        (
            "Zone A",
            "Right",
            "Right",
            "Zone B"
        ),

        (
            "Zone C",
            "Left",
            "Left",
            "Zone B"
        ),

        (
            "Zone B",
            "Stationary",
            "Stay",
            "Zone B"
        )
    ]

    correct = 0

    print("\n==========================================")
    print("   MOVEMENT-AWARE SAFE DIRECTION TEST")
    print("==========================================")

    for (
        current_zone,
        direction,
        expected_direction,
        expected_zone
    ) in test_cases:

        result = manager.recommend(
            current_zone,
            direction,
            zone_risks
        )

        predicted_direction = result[
            "safe_direction"
        ]

        predicted_zone = result[
            "safe_zone"
        ]

        passed = (
            predicted_direction == expected_direction
            and predicted_zone == expected_zone
        )

        if passed:
            correct += 1

        print(
            f"Current: {current_zone} | "
            f"Moving: {direction} | "
            f"Expected: {expected_direction} -> "
            f"{expected_zone} | "
            f"Predicted: {predicted_direction} -> "
            f"{predicted_zone} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    accuracy = (
        correct / len(test_cases)
    ) * 100

    print("\n==========================================")
    print(
        f"Correct Cases: "
        f"{correct}/{len(test_cases)}"
    )
    print(
        f"Rule Consistency Accuracy: "
        f"{accuracy:.2f}%"
    )
    print("==========================================")


if __name__ == "__main__":
    main()