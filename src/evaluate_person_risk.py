from person_risk import PersonRiskManager


def main():
    manager = PersonRiskManager()

    zone_risks = {
        "Zone A": {"risk": "LOW"},
        "Zone B": {"risk": "MEDIUM"},
        "Zone C": {"risk": "HIGH"}
    }

    test_cases = [
        # current_zone, direction, expected_target, expected_risk
        ("Zone A", "Right", "Zone B", "MEDIUM"),
        ("Zone B", "Right", "Zone C", "HIGH"),
        ("Zone B", "Left", "Zone A", "LOW"),
        ("Zone C", "Left", "Zone B", "MEDIUM"),
    ]

    correct = 0

    print("\n==========================================")
    print("     PERSON-SPECIFIC RISK EVALUATION")
    print("==========================================")

    for current_zone, direction, expected_target, expected_risk in test_cases:

        result = manager.calculate_person_risk(
            current_zone,
            direction,
            zone_risks
        )

        target_zone = result["target_zone"]
        person_risk = result["risk"]

        passed = (
            target_zone == expected_target
            and person_risk == expected_risk
        )

        if passed:
            correct += 1

        print(
            f"Current: {current_zone} | "
            f"Direction: {direction} | "
            f"Expected Target: {expected_target} | "
            f"Predicted Target: {target_zone} | "
            f"Expected Risk: {expected_risk} | "
            f"Predicted Risk: {person_risk} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    accuracy = correct / len(test_cases)

    print("\n==========================================")
    print(f"Correct Cases: {correct}/{len(test_cases)}")
    print(
        f"Rule Consistency Accuracy: "
        f"{accuracy * 100:.2f}%"
    )
    print("==========================================")


if __name__ == "__main__":
    main()