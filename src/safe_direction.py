class SafeDirectionManager:

    def __init__(self):

        self.zone_order = [
            "Zone A",
            "Zone B",
            "Zone C"
        ]

        self.risk_score = {
            "LOW": 1,
            "MEDIUM": 2,
            "HIGH": 3,
            "UNKNOWN": 99
        }

    def get_target_zone(
        self,
        current_zone,
        direction
    ):

        if current_zone not in self.zone_order:
            return None

        current_index = self.zone_order.index(
            current_zone
        )

        if direction == "Right":

            if current_index < len(self.zone_order) - 1:
                return self.zone_order[
                    current_index + 1
                ]

        elif direction == "Left":

            if current_index > 0:
                return self.zone_order[
                    current_index - 1
                ]

        # Up, Down, Stationary or edge movement
        # does not move to another vertical zone
        return current_zone

    def recommend(
        self,
        current_zone,
        direction,
        zone_risks
    ):

        if current_zone not in self.zone_order:
            return {
                "safe_direction": "UNKNOWN",
                "safe_zone": None
            }

        target_zone = self.get_target_zone(
            current_zone,
            direction
        )

        if target_zone is None:
            return {
                "safe_direction": "UNKNOWN",
                "safe_zone": None
            }

        target_risk = zone_risks.get(
            target_zone,
            {}
        ).get(
            "risk",
            "UNKNOWN"
        )

        # Person is not moving toward HIGH risk.
        # Allow current movement.
        if target_risk != "HIGH":

            if direction in [
                "Left",
                "Right"
            ]:
                return {
                    "safe_direction": direction,
                    "safe_zone": target_zone
                }

            return {
                "safe_direction": "Stay",
                "safe_zone": current_zone
            }

        # Person is heading toward HIGH-risk zone.
        # Search for a safer adjacent alternative.

        current_index = self.zone_order.index(
            current_zone
        )

        candidates = []

        if current_index > 0:

            left_zone = self.zone_order[
                current_index - 1
            ]

            if left_zone != target_zone:

                left_risk = zone_risks.get(
                    left_zone,
                    {}
                ).get(
                    "risk",
                    "UNKNOWN"
                )

                candidates.append(
                    (
                        self.risk_score.get(
                            left_risk,
                            99
                        ),
                        "Left",
                        left_zone
                    )
                )

        if current_index < len(self.zone_order) - 1:

            right_zone = self.zone_order[
                current_index + 1
            ]

            if right_zone != target_zone:

                right_risk = zone_risks.get(
                    right_zone,
                    {}
                ).get(
                    "risk",
                    "UNKNOWN"
                )

                candidates.append(
                    (
                        self.risk_score.get(
                            right_risk,
                            99
                        ),
                        "Right",
                        right_zone
                    )
                )

        if not candidates:

            return {
                "safe_direction": "Stop",
                "safe_zone": current_zone
            }

        candidates.sort(
            key=lambda item: item[0]
        )

        best_score, safe_direction, safe_zone = (
            candidates[0]
        )

        # If every alternative is also HIGH/UNKNOWN,
        # staying is safer than redirecting blindly.
        if best_score >= self.risk_score["HIGH"]:

            return {
                "safe_direction": "Stop",
                "safe_zone": current_zone
            }

        return {
            "safe_direction": safe_direction,
            "safe_zone": safe_zone
        }