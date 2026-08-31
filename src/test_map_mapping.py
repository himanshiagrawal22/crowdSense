from map_config import MapConfig


map_config = MapConfig()

test_zones = [
    "Zone A",
    "Zone B",
    "Zone C"
]

for zone in test_zones:
    node = map_config.get_map_node(zone)
    print(f"{zone} -> Map Node {node}")