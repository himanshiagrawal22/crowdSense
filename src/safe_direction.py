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

        current_index = self.zone_order.index(
            current_zone
        )

        candidates = []

        # Check left adjacent zone
        if current_index > 0:

            left_zone = self.zone_order[
                current_index - 1
            ]

            left_risk = zone_risks[
                left_zone
            ]["risk"]

            candidates.append(
                (
                    self.risk_score[left_risk],
                    "Left",
                    left_zone
                )
            )

        # Check right adjacent zone
        if current_index < len(self.zone_order) - 1:

            right_zone = self.zone_order[
                current_index + 1
            ]

            right_risk = zone_risks[
                right_zone
            ]["risk"]

            candidates.append(
                (
                    self.risk_score[right_risk],
                    "Right",
                    right_zone
                )
            )

        # If no adjacent zones exist
        if not candidates:

            return {
                "safe_direction": "Stay",
                "safe_zone": current_zone
            }

        # Select zone with lowest risk score
        candidates.sort(
            key=lambda item: item[0]
        )

        best_score, safe_direction, safe_zone = (
            candidates[0]
        )

        return {
            "safe_direction": safe_direction,
            "safe_zone": safe_zone
        }