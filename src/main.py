import cv2

from risk import RiskManager
from zones import ZoneManager, ZoneTransitionManager
from trajectory import TrajectoryManager
from detector import PersonDetector
from tracker import PersonTracker
from person_risk import PersonRiskManager
from safe_direction import SafeDirectionManager

from map_config import MapConfig
from navigation import CrowdAwareAStar
from dynamic_routing import DynamicRouteManager


VIDEO_PATH = "../data/crowd.mp4"


# --------------------------------
# Initialize CrowdSense components
# --------------------------------

detector = PersonDetector(confidence=0.5)
tracker = PersonTracker()
trajectory_manager = TrajectoryManager()
risk_manager = RiskManager()
person_risk_manager = PersonRiskManager()
safe_direction_manager = SafeDirectionManager()


# --------------------------------
# Initialize Navigation components
# --------------------------------

map_config = MapConfig()

navigator = CrowdAwareAStar(
    graph=map_config.graph,
    coordinates=map_config.coordinates,
    risk_weight=1.0
)

route_manager = DynamicRouteManager(
    navigator
)

goal_node = "Exit"


# --------------------------------
# Open video
# --------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )


# Get original video dimensions
frame_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

frame_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)


# --------------------------------
# Create Camera Zones
# --------------------------------

zone_manager = ZoneManager(
    frame_width,
    frame_height
)

zone_transition_manager = ZoneTransitionManager()


# --------------------------------
# Main Video Loop
# --------------------------------

while True:

    success, frame = cap.read()

    if not success:
        break

    # --------------------------------
    # STEP 1: RT-DETR Person Detection
    # --------------------------------

    detections = detector.detect_for_tracking(
        frame
    )

    # --------------------------------
    # STEP 2: DeepSORT Tracking
    # --------------------------------

    tracks = tracker.update(
        detections,
        frame
    )

    person_centers = []
    tracked_people = []

    # --------------------------------
    # STEP 3: Collect Person Information
    # --------------------------------

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = track.track_id

        left, top, right, bottom = map(
            int,
            track.to_ltrb()
        )

        bbox = (
            left,
            top,
            right,
            bottom
        )

        # Update trajectory
        center = trajectory_manager.update(
            track_id,
            bbox
        )

        person_centers.append(
            center
        )

        # Current camera zone
        current_zone = zone_manager.get_zone(
            center
        )

        # Detect zone transition
        zone_status = (
            zone_transition_manager.update(
                track_id,
                current_zone
            )
        )

        # Movement direction
        direction = (
            trajectory_manager.get_direction(
                track_id
            )
        )

        # Save person's data temporarily
        tracked_people.append({
            "track_id": track_id,
            "bbox": bbox,
            "center": center,
            "current_zone": current_zone,
            "zone_status": zone_status,
            "direction": direction
        })

    # --------------------------------
    # STEP 4: Zone Person Count
    # --------------------------------

    zone_counts = (
        zone_manager.count_people(
            person_centers
        )
    )

    # --------------------------------
    # STEP 5: Zone Risk Calculation
    # --------------------------------

    zone_risks = (
        risk_manager.calculate_all_zones(
            zone_counts
        )
    )

    # This will store navigation information
    # for one high-risk person in the frame.
    navigation_info = None

    # --------------------------------
    # STEP 6:
    # Person Risk + Safe Direction
    # + Map Navigation
    # --------------------------------

    for person in tracked_people:

        track_id = person["track_id"]

        left, top, right, bottom = (
            person["bbox"]
        )

        center = person["center"]
        current_zone = person["current_zone"]
        direction = person["direction"]

        # --------------------------------
        # Person-specific risk
        # --------------------------------

        person_risk_info = (
            person_risk_manager.calculate_person_risk(
                current_zone,
                direction,
                zone_risks
            )
        )

        target_zone = (
            person_risk_info["target_zone"]
        )

        person_risk = (
            person_risk_info["risk"]
        )

        # --------------------------------
        # Safe direction recommendation
        # --------------------------------

        safe_info = (
            safe_direction_manager.recommend(
                current_zone,
                direction,
                zone_risks
            )
        )

        safe_direction = (
            safe_info["safe_direction"]
        )

        safe_zone = (
            safe_info["safe_zone"]
        )

        # --------------------------------
        # Local warning
        # --------------------------------

        if person_risk == "HIGH":

            recommendation = (
                f"SAFE:{safe_direction}->{safe_zone}"
            )

        else:

            recommendation = (
                "SAFE:Continue"
            )

        # --------------------------------
        # STEP 6A:
        # Camera Zone → Map Node → A*
        # --------------------------------

        if (
            person_risk == "HIGH"
            and navigation_info is None
        ):

            start_node = (
                map_config.get_map_node(
                    current_zone
                )
            )

            if start_node is not None:

                route_result = (
                    route_manager.update_route(
                        start_node,
                        goal_node,
                        zone_risks
                    )
                )

                navigation_info = {
                    "track_id": track_id,
                    "current_zone": current_zone,
                    "start_node": start_node,
                    "path": route_result["path"],
                    "cost": route_result.get(
                        "cost"
                    ),
                    "rerouted": route_result[
                        "rerouted"
                    ]
                }

        # --------------------------------
        # Draw bounding box
        # --------------------------------

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # --------------------------------
        # Show person information
        # --------------------------------

        cv2.putText(
            frame,
            f"ID:{track_id} {direction} | "
            f"{current_zone} | "
            f"Risk:{person_risk} | "
            f"{recommendation}",
            (
                left,
                max(top - 10, 20)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 0),
            2
        )

        # --------------------------------
        # Draw center point
        # --------------------------------

        cv2.circle(
            frame,
            center,
            4,
            (0, 0, 255),
            -1
        )

        # --------------------------------
        # Draw trajectory
        # --------------------------------

        trajectory = (
            trajectory_manager.get_trajectory(
                track_id
            )
        )

        for i in range(
            1,
            len(trajectory)
        ):

            cv2.line(
                frame,
                trajectory[i - 1],
                trajectory[i],
                (255, 0, 0),
                2
            )

    # --------------------------------
    # STEP 7: Draw Camera Zones + Risk
    # --------------------------------

    for (
        zone_name,
        (x1, y1, x2, y2)
    ) in zone_manager.zones.items():

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        count = zone_counts[
            zone_name
        ]

        risk_info = zone_risks[
            zone_name
        ]

        risk_level = risk_info[
            "risk"
        ]

        occupancy_ratio = risk_info[
            "occupancy_ratio"
        ]

        cv2.putText(
            frame,
            f"{zone_name}: {count} people | "
            f"Risk: {risk_level}",
            (x1 + 20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Occupancy: "
            f"{occupancy_ratio * 100:.0f}%",
            (x1 + 20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    # --------------------------------
    # STEP 8:
    # Display Navigation Information
    # --------------------------------

    if navigation_info is not None:

        path = navigation_info["path"]

        if path is not None:

            route_text = " -> ".join(
                path
            )

        else:

            route_text = "No safe route found"

        cv2.putText(
            frame,
            f"Navigation ID: "
            f"{navigation_info['track_id']}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Map Node: "
            f"{navigation_info['start_node']}",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Route: {route_text}",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        status = (
            "REROUTED"
            if navigation_info["rerouted"]
            else "ROUTE ACTIVE"
        )

        cv2.putText(
            frame,
            f"Status: {status}",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

    # --------------------------------
    # STEP 9: Resize only for display
    # --------------------------------

    display_frame = cv2.resize(
        frame,
        None,
        fx=0.6,
        fy=0.6
    )

    cv2.imshow(
        "CrowdSense - Live Risk Aware Navigation",
        display_frame
    )

    # Press q to stop
    if (
        cv2.waitKey(1) & 0xFF
        == ord("q")
    ):
        break


cap.release()
cv2.destroyAllWindows()