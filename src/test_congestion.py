
from risk import RiskManager


def main():
    manager = RiskManager()

    test_cases = [
        {
            "name": "Low occupancy, normal movement",
            "count": 2,
            "speed": 25.0,
            "expected": "LOW"
        },
        {
            "name": "Medium occupancy, normal movement",
            "count": 5,
            "speed": 25.0,
            "expected": "MEDIUM"
        },
        {
            "name": "Medium occupancy, slow movement",
            "count": 5,
            "speed": 5.0,
            "expected": "HIGH"
        },
        {
            "name": "High occupancy, normal movement",
            "count": 7,
            "speed": 25.0,
            "expected": "HIGH"
        },
        {
            "name": "Low occupancy, slow movement",
            "count": 2,
            "speed": 5.0,
            "expected": "LOW"
        },
        {
            "name": "Movement data unavailable",
            "count": 5,
            "speed": None,
            "expected": "MEDIUM"
        }
    ]

    correct = 0

    print("\n===== CONGESTION RISK EVALUATION =====")

    for case in test_cases:
        result = manager.calculate_zone_risk(
            "Zone A",
            case["count"],
            average_speed=case["speed"]
        )

        passed = result["risk"] == case["expected"]

        if passed:
            correct += 1

        print(f"\n{case['name']}")
        print(f"People: {case['count']}")
        print(f"Average Speed: {case['speed']}")
        print(f"Occupancy Risk: {result['occupancy_risk']}")
        print(f"Congestion Risk: {result['congestion_risk']}")
        print(f"Final Risk: {result['risk']}")
        print("Result:", "PASS" if passed else "FAIL")

    print("\n================================")
    print(f"Correct Cases: {correct}/{len(test_cases)}")
    print(
        f"Rule Consistency: "
        f"{correct / len(test_cases) * 100:.2f}%"
    )

    assert correct == len(test_cases), (
        "Some congestion tests failed."
    )


if __name__ == "__main__":
    main()
