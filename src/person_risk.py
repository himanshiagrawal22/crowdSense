class PersonRiskManager:

    def __init__(self):

        # Zone order from left to right
        self.zone_order = [
            "Zone A",
            "Zone B",
            "Zone C"
        ]

    def get_target_zone(self, current_zone, direction):

        if current_zone not in self.zone_order:
            return None

        current_index = self.zone_order.index(current_zone)

        # Moving right means next zone
        if direction == "Right":

            if current_index < len(self.zone_order) - 1:
                return self.zone_order[current_index + 1]

        # Moving left means previous zone
        elif direction == "Left":

            if current_index > 0:
                return self.zone_order[current_index - 1]

        # Up / Down / Stationary do not indicate
        # movement toward another vertical zone
        return current_zone

    def calculate_person_risk(
        self,
        current_zone,
        direction,
        zone_risks
    ):

        target_zone = self.get_target_zone(
            current_zone,
            direction
        )

        if target_zone is None:
            return {
                "target_zone": None,
                "risk": "UNKNOWN"
            }

        risk_info = zone_risks.get(target_zone)

        if risk_info is None:
            return {
                "target_zone": target_zone,
                "risk": "UNKNOWN"
            }

        return {
            "target_zone": target_zone,
            "risk": risk_info["risk"]
        }