
import math


class RiskManager:
    """
    Zone-wise crowd risk assessment.

    Supports:
    1. Occupancy-based risk
    2. Movement-based congestion detection
    3. Zone-specific speed thresholds
    4. Combined crowd risk

    Speed is measured in pixels per second.
    Thresholds require calibration for each camera.
    """

    RISK_LEVELS = {
        "LOW": 0,
        "MEDIUM": 1,
        "HIGH": 2
    }

    def __init__(
        self,
        zone_capacities=None,
        medium_threshold=0.50,
        high_threshold=0.80,
        slow_speed_threshold=15.0,
        congestion_occupancy_threshold=0.50,
        zone_speed_thresholds=None
    ):

        if zone_capacities is None:
            zone_capacities = {
                "Zone A": 8,
                "Zone B": 8,
                "Zone C": 8
            }

        self.zone_capacities = dict(zone_capacities)

        if not (
            0 <= medium_threshold < high_threshold
        ):
            raise ValueError(
                "Invalid occupancy thresholds."
            )

        if slow_speed_threshold < 0:
            raise ValueError(
                "Speed threshold cannot be negative."
            )

        if not (
            0 <= congestion_occupancy_threshold
        ):
            raise ValueError(
                "Invalid congestion occupancy threshold."
            )

        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold

        self.slow_speed_threshold = (
            slow_speed_threshold
        )

        self.congestion_occupancy_threshold = (
            congestion_occupancy_threshold
        )

        self.zone_speed_thresholds = dict(
            zone_speed_thresholds or {}
        )

        for zone, threshold in (
            self.zone_speed_thresholds.items()
        ):
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError(
                    f"Invalid speed threshold for {zone}"
                )

    def get_speed_threshold(self, zone_name):
        """
        Return zone-specific speed threshold.

        Falls back to the global threshold when
        no zone-specific calibration is available.
        """

        return self.zone_speed_thresholds.get(
            zone_name,
            self.slow_speed_threshold
        )

    def set_zone_speed_threshold(
        self,
        zone_name,
        threshold
    ):
        """
        Configure a calibrated threshold for one zone.
        """

        threshold = float(threshold)

        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError(
                "Speed threshold must be finite and nonnegative."
            )

        self.zone_speed_thresholds[zone_name] = (
            threshold
        )

    def calculate_zone_risk(
        self,
        zone_name,
        person_count,
        average_speed=None
    ):
        """
        Calculate occupancy, congestion and final risk.
        """

        if person_count < 0:
            raise ValueError(
                "Person count cannot be negative."
            )

        if average_speed is not None:
            if (
                not math.isfinite(average_speed)
                or average_speed < 0
            ):
                raise ValueError(
                    "Average speed must be finite and nonnegative."
                )

        capacity = self.zone_capacities.get(
            zone_name
        )

        speed_threshold = (
            self.get_speed_threshold(zone_name)
        )

        if capacity is None or capacity <= 0:
            return {
                "risk": "UNKNOWN",
                "occupancy_ratio": 0.0,
                "person_count": person_count,
                "capacity": capacity,
                "occupancy_risk": "UNKNOWN",
                "congestion_risk": "UNKNOWN",
                "average_speed": average_speed,
                "speed_threshold": speed_threshold
            }

        occupancy_ratio = (
            person_count / capacity
        )

        # Step 1: Occupancy-based risk

        if occupancy_ratio < self.medium_threshold:
            occupancy_risk = "LOW"

        elif occupancy_ratio < self.high_threshold:
            occupancy_risk = "MEDIUM"

        else:
            occupancy_risk = "HIGH"

        # Step 2: Movement-based congestion risk

        congestion_risk = "UNKNOWN"

        if average_speed is not None:

            if (
                person_count > 0
                and occupancy_ratio >=
                    self.congestion_occupancy_threshold
                and average_speed < speed_threshold
            ):
                congestion_risk = "HIGH"

            else:
                congestion_risk = "LOW"

        # Step 3: Combine risk levels

        combined_risk = occupancy_risk

        if congestion_risk == "HIGH":
            combined_risk = "HIGH"

        return {
            "risk": combined_risk,
            "occupancy_ratio": occupancy_ratio,
            "person_count": person_count,
            "capacity": capacity,
            "occupancy_risk": occupancy_risk,
            "congestion_risk": congestion_risk,
            "average_speed": average_speed,
            "speed_threshold": speed_threshold
        }

    def calculate_all_zones(
        self,
        zone_counts,
        zone_speeds=None
    ):
        """
        Calculate risk for every monitored zone.

        zone_counts:
        {
            "Zone A": 4,
            "Zone B": 6,
            "Zone C": 2
        }

        zone_speeds:
        {
            "Zone A": 20.0,
            "Zone B": 8.0,
            "Zone C": 25.0
        }
        """

        if zone_speeds is None:
            zone_speeds = {}

        results = {}

        for zone_name, count in (
            zone_counts.items()
        ):

            average_speed = zone_speeds.get(
                zone_name
            )

            results[zone_name] = (
                self.calculate_zone_risk(
                    zone_name,
                    count,
                    average_speed=average_speed
                )
            )

        return results
