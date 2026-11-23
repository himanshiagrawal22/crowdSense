import heapq
import math


class CrowdAwareAStar:
    def __init__(self, graph, coordinates, risk_weight=1.0):
        self.graph = graph
        self.coordinates = coordinates
        self.risk_weight = risk_weight

        
        self.risk_penalties = {
            "LOW": 0,
            "MEDIUM": 5,
            "HIGH": 50,
            "UNKNOWN": 10
        }


    def heuristic(self, node, goal):
        x1, y1 = self.coordinates[node]
        x2, y2 = self.coordinates[goal]

        return math.sqrt(
            (x2 - x1) ** 2 +
            (y2 - y1) ** 2
        )

    def get_node_risk(self, node, zone_risks):
        node_to_zone = {
            "A": "Zone A",
            "B": "Zone B",
            "C": "Zone C"
        }

        zone = node_to_zone.get(node)

        # D, E, Entrance and Exit currently have
        # no CCTV crowd-risk information.
      
        # Nodes without CCTV coverage have unknown crowd risk.
        # Do not automatically classify them as safe.
        if zone is None:
            return "UNKNOWN"


        return zone_risks.get(
            zone, {}
        ).get("risk", "UNKNOWN")

    def find_path(self, start, goal, zone_risks):
        priority_queue = []

        heapq.heappush(
            priority_queue,
            (0, start)
        )

        came_from = {
            start: None
        }

        cost_so_far = {
            start: 0
        }

        while priority_queue:
            _, current = heapq.heappop(
                priority_queue
            )

            if current == goal:
                break

            for neighbor, travel_cost in self.graph[current].items():

                risk = self.get_node_risk(
                    neighbor,
                    zone_risks
                )

                risk_penalty = self.risk_penalties.get(
                    risk,
                    10
                )

                new_cost = (
                    cost_so_far[current]
                    + travel_cost
                    + self.risk_weight * risk_penalty
                )

                if (
                    neighbor not in cost_so_far
                    or new_cost < cost_so_far[neighbor]
                ):
                    cost_so_far[neighbor] = new_cost

                    priority = (
                        new_cost
                        + self.heuristic(
                            neighbor,
                            goal
                        )
                    )

                    heapq.heappush(
                        priority_queue,
                        (priority, neighbor)
                    )

                    came_from[neighbor] = current

        if goal not in came_from:
            return None, float("inf")

        path = []

        current = goal

        while current is not None:
            path.append(current)
            current = came_from[current]

        path.reverse()

        return path, cost_so_far[goal]