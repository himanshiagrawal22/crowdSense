
from trajectory import TrajectoryManager


def make_bbox(center_x, center_y):
    return (
        center_x - 10,
        center_y - 10,
        center_x + 10,
        center_y + 10
    )


def main():
    manager = TrajectoryManager(
        max_history=15,
        max_jump=100,
        speed_window=5,
        smoothing_factor=0.3,
        min_speed=2.0
    )

    # Person 1: Moving at 10 pixels/second
    for t in range(6):
        manager.update(
            1,
            make_bbox(100 + 10 * t, 100),
            timestamp=float(t)
        )

    # Person 2: Moving at 20 pixels/second
    for t in range(6):
        manager.update(
            2,
            make_bbox(200 + 20 * t, 100),
            timestamp=float(t)
        )

    # Person 3: Stationary
    for t in range(6):
        manager.update(
            3,
            make_bbox(300, 100),
            timestamp=float(t)
        )

    speed_1 = manager.get_speed(1)
    speed_2 = manager.get_speed(2)
    speed_3 = manager.get_speed(3)

    assert abs(speed_1 - 10.0) < 0.001
    assert abs(speed_2 - 20.0) < 0.001
    assert abs(speed_3 - 0.0) < 0.001

    print("Person 1 Speed:", speed_1)
    print("Person 2 Speed:", speed_2)
    print("Person 3 Speed:", speed_3)

    track_zones = {
        1: "Zone A",
        2: "Zone A",
        3: "Zone B"
    }

    zone_speeds = manager.get_zone_average_speeds(
        track_zones
    )

    assert abs(zone_speeds["Zone A"] - 15.0) < 0.001
    assert abs(zone_speeds["Zone B"] - 0.0) < 0.001

    print("Zone Average Speeds:", zone_speeds)

    # Test unrealistic position jump filtering
    previous_center = manager.get_trajectory(1)[-1]

    returned_center = manager.update(
        1,
        make_bbox(1000, 1000),
        timestamp=6.0
    )

    assert returned_center == previous_center
    print("Sudden jump filtering: PASS")

    # Test missing timestamps
    manager.update(
        4,
        make_bbox(100, 100)
    )

    assert manager.get_speed(4) is None
    print("Missing timestamp handling: PASS")

    # Test stale track cleanup
    manager.remove_track(1)

    assert manager.get_trajectory(1) == []
    assert manager.get_speed(1) is None

    print("Track cleanup: PASS")

    print("\nAll trajectory speed tests: PASS")


if __name__ == "__main__":
    main()
