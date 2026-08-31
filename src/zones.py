class ZoneManager:

    def __init__(self, frame_width, frame_height):

        self.frame_width = frame_width
        self.frame_height = frame_height

        # Divide camera view into 3 vertical zones
        one_third = frame_width // 3

        self.zones = {
            "Zone A": (
                0,
                0,
                one_third,
                frame_height
            ),

            "Zone B": (
                one_third,
                0,
                2 * one_third,
                frame_height
            ),

            "Zone C": (
                2 * one_third,
                0,
                frame_width,
                frame_height
            )
        }

    def get_zone(self, center):

        x, y = center

        for zone_name, (x1, y1, x2, y2) in self.zones.items():

            if x1 <= x < x2 and y1 <= y < y2:
                return zone_name

        return None

    def count_people(self, person_centers):

        counts = {
            zone_name: 0
            for zone_name in self.zones
        }

        for center in person_centers:

            zone = self.get_zone(center)

            if zone is not None:
                counts[zone] += 1

        return counts


class ZoneTransitionManager:

    def __init__(self):

        # Stores previous zone of every tracked person
        self.previous_zone = {}

    def update(self, track_id, current_zone):

        # Get previous zone of this person
        old_zone = self.previous_zone.get(track_id)

        # Save current zone for next frame
        self.previous_zone[track_id] = current_zone

        # First time seeing this ID
        if old_zone is None:
            return current_zone

        # Person changed zone
        if old_zone != current_zone:
            return f"{old_zone} -> {current_zone}"

        # Person still in same zone
        return current_zone