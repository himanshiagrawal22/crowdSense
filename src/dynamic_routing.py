class DynamicRouteManager:
    def __init__(self, navigator):
        self.navigator = navigator

        self.previous_path = None
        self.previous_risks = None

    def risks_changed(self, zone_risks):
        current_risks = {
            zone: info.get("risk", "UNKNOWN")
            for zone, info in zone_risks.items()
        }

        if self.previous_risks is None:
            return True

        return current_risks != self.previous_risks

    def update_route(self, start_node, goal_node, zone_risks):
        current_risks = {
            zone: info.get("risk", "UNKNOWN")
            for zone, info in zone_risks.items()
        }

        # Recalculate only when risk state changes
        if (
            self.previous_path is not None
            and not self.risks_changed(zone_risks)
        ):
            return {
                "path": self.previous_path,
                "rerouted": False
            }

        new_path, cost = self.navigator.find_path(
            start_node,
            goal_node,
            zone_risks
        )

        rerouted = (
            self.previous_path is not None
            and new_path != self.previous_path
        )

        self.previous_path = new_path
        self.previous_risks = current_risks

        return {
            "path": new_path,
            "cost": cost,
            "rerouted": rerouted
        }