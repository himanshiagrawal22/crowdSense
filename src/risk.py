class RiskManager:

    def __init__(self, zone_capacities=None):

        if zone_capacities is None:
            zone_capacities = {
                "Zone A": 8,
                "Zone B": 8,
                "Zone C": 8
            }

        self.zone_capacities = zone_capacities

    def calculate_zone_risk(self, zone_name, person_count):

        capacity = self.zone_capacities.get(zone_name, 1)

        occupancy_ratio = person_count / capacity

        if occupancy_ratio < 0.5:
            risk = "LOW"

        elif occupancy_ratio < 0.8:
            risk = "MEDIUM"

        else:
            risk = "HIGH"

        return {
            "risk": risk,
            "occupancy_ratio": occupancy_ratio
        }

    def calculate_all_zones(self, zone_counts):

        results = {}

        for zone_name, count in zone_counts.items():

            results[zone_name] = self.calculate_zone_risk(
                zone_name,
                count
            )

        return results