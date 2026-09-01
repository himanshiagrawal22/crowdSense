from risk import RiskManager


def main():
    risk_manager = RiskManager()

    test_cases = [
        ("Zone A", 0, "LOW"),
        ("Zone A", 3, "LOW"),
        ("Zone A", 4, "MEDIUM"),
        ("Zone A", 6, "MEDIUM"),
        ("Zone A", 7, "HIGH"),
        ("Zone A", 8, "HIGH"),
        ("Zone A", 10, "HIGH"),
    ]

    correct = 0

    print("\n====================================")
    print("      ZONE RISK EVALUATION")
    print("====================================")

    for zone_name, person_count, expected_risk in test_cases:
        result = risk_manager.calculate_zone_risk(
            zone_name,
            person_count
        )

        predicted_risk = result["risk"]
        occupancy_ratio = result["occupancy_ratio"]

        status = (
            "PASS"
            if predicted_risk == expected_risk
            else "FAIL"
        )

        if status == "PASS":
            correct += 1

        print(
            f"{zone_name} | "
            f"People: {person_count} | "
            f"Occupancy: {occupancy_ratio:.2f} | "
            f"Expected: {expected_risk} | "
            f"Predicted: {predicted_risk} | "
            f"{status}"
        )

    accuracy = correct / len(test_cases)

    print("\n====================================")
    print(f"Correct Cases: {correct}/{len(test_cases)}")
    print(f"Rule Consistency Accuracy: {accuracy * 100:.2f}%")
    print("====================================")


if __name__ == "__main__":
    main()