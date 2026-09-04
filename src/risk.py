class RiskManager:
    """
    Calculates zone-wise crowd risk using occupancy ratio.

    Occupancy Ratio =
        Detected People / Configured Zone Capacity

    Zone capacities are configurable and should be adapted
    according to the monitored venue.
    """

    def __init__(
        self,
        zone_capacities=None,
        medium_threshold=0.50,
        high_threshold=0.80
    ):

        # Prototype configuration.
        # Real deployment capacities should be configured
        # according to the actual monitored venue.
        if zone_capacities is None:
            zone_capacities = {
                "Zone A": 8,
                "Zone B": 8,
                "Zone C": 8
            }

        self.zone_capacities = zone_capacities

        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold


    def calculate_zone_risk(
        self,
        zone_name,
        person_count
    ):
        """
        Calculate risk for one camera zone.
        """

        capacity = self.zone_capacities.get(
            zone_name
        )

        # Invalid or missing capacity.
        if capacity is None or capacity <= 0:

            return {
                "risk": "UNKNOWN",
                "occupancy_ratio": 0.0,
                "person_count": person_count,
                "capacity": capacity
            }


        occupancy_ratio = (
            person_count / capacity
        )


        if occupancy_ratio < self.medium_threshold:

            risk = "LOW"

        elif occupancy_ratio < self.high_threshold:

            risk = "MEDIUM"

        else:

            risk = "HIGH"


        return {
            "risk": risk,
            "occupancy_ratio": occupancy_ratio,
            "person_count": person_count,
            "capacity": capacity
        }


    def calculate_all_zones(
        self,
        zone_counts
    ):
        """
        Calculate crowd risk for all monitored zones.
        """

        results = {}


        for zone_name, count in zone_counts.items():

            results[zone_name] = (
                self.calculate_zone_risk(
                    zone_name,
                    count
                )
            )


        return results