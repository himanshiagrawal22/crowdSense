
class DynamicRouteManager:
    def __init__(self, navigator):
        self.navigator = navigator

        self.previous_path = None
        self.previous_cost = None
        self.previous_risks = None
        self.previous_start = None
        self.previous_goal = None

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

        # Reuse only when risks, start and goal are unchanged
        if (
            self.previous_path is not None
            and not self.risks_changed(zone_risks)
            and start_node == self.previous_start
            and goal_node == self.previous_goal
        ):
            return {
                "path": self.previous_path,
                "cost": self.previous_cost,
                "rerouted": False
            }

        # Calculate a new route
        new_path, cost = self.navigator.find_path(
            start_node,
            goal_node,
            zone_risks
        )

        rerouted = (
            self.previous_path is not None
            and new_path != self.previous_path
        )

        # Update cached information
        self.previous_path = new_path
        self.previous_cost = cost
        self.previous_risks = current_risks
        self.previous_start = start_node
        self.previous_goal = goal_node

        return {
            "path": new_path,
            "cost": cost,
            "rerouted": rerouted
        }
