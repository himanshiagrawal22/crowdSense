class MapConfig:
    def __init__(self):
        # Camera zones detected in CCTV → nodes on configured venue map
        self.zone_to_node = {
            "Zone A": "A",
            "Zone B": "B",
            "Zone C": "C"
        }

        # Simplified venue graph
        #
        # Entrance ---- A ---- B ---- C ---- Exit
        #               \      \      /
        #                D ---- E ----
        #
        # Values represent prototype travel costs/distances.
        self.graph = {
            "Entrance": {
                "A": 2
            },

            "A": {
                "Entrance": 2,
                "B": 2,
                "D": 3
            },

            "B": {
                "A": 2,
                "C": 2,
                "E": 3
            },

            "C": {
                "B": 2,
                "E": 2,
                "Exit": 2
            },

            "D": {
                "A": 3,
                "E": 2
            },

            "E": {
                "D": 2,
                "B": 3,
                "C": 2,
                "Exit": 3
            },

            "Exit": {
                "C": 2,
                "E": 3
            }
        }

        # Coordinates used later by the A* heuristic
        self.coordinates = {
            "Entrance": (0, 1),
            "A": (1, 1),
            "B": (2, 1),
            "C": (3, 1),
            "Exit": (4, 1),
            "D": (1, 0),
            "E": (3, 0)
        }

    def get_map_node(self, camera_zone):
        return self.zone_to_node.get(camera_zone)