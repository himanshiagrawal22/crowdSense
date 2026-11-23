
import cv2
import time
from pathlib import Path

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


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = BASE_DIR / "data" / "crowd.mp4"

PROCESS_EVERY_N_FRAMES = 2
IMAGE_SIZE = 320


# ============================================================
# INITIALIZE COMPONENTS
# ============================================================

detector = PersonDetector(
    confidence=0.5,
    image_size=IMAGE_SIZE
)

tracker = PersonTracker()
trajectory_manager = TrajectoryManager()
risk_manager = RiskManager(
    zone_capacities={
        "Zone A": 8,
        "Zone B": 8,
        "Zone C": 8
    },
    zone_speed_thresholds={
        "Zone A": 10.0,
        "Zone B": 20.0,
        "Zone C": 15.0
    }
)
person_risk_manager = PersonRiskManager()
safe_direction_manager = SafeDirectionManager()

map_config = MapConfig()

navigator = CrowdAwareAStar(
    graph=map_config.graph,
    coordinates=map_config.coordinates,
    risk_weight=1.0
)

route_manager = DynamicRouteManager(navigator)
goal_node = "Exit"


# ============================================================
# PERFORMANCE VARIABLES
# ============================================================

total_processing_time = 0.0
total_detection_time = 0.0
total_tracking_time = 0.0
total_logic_time = 0.0

processed_frames = 0
total_frames_read = 0


# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

frame_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

frame_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

video_fps = cap.get(cv2.CAP_PROP_FPS)

if video_fps <= 0:
    cap.release()
    raise ValueError(
        "Video FPS is unavailable. "
        "Cannot calculate reliable video-time speed."
    )

print(f"Video FPS: {video_fps:.2f}")

zone_manager = ZoneManager(
    frame_width,
    frame_height
)

zone_transition_manager = ZoneTransitionManager()


# ============================================================
# MAIN VIDEO LOOP
# ============================================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        total_frames_read += 1

        if total_frames_read % PROCESS_EVERY_N_FRAMES != 0:
            continue

        # Timestamp in original video time, not CPU time
        video_timestamp = (
            (total_frames_read - 1) / video_fps
        )

        frame_start_time = time.perf_counter()

        # ====================================================
        # STEP 1: PERSON DETECTION
        # ====================================================

        detection_start = time.perf_counter()

        detections = detector.detect_for_tracking(
            frame
        )

        detection_time = (
            time.perf_counter() - detection_start
        )

        # ====================================================
        # STEP 2: DEEPSORT TRACKING
        # ====================================================

        tracking_start = time.perf_counter()

        tracks = tracker.update(
            detections,
            frame
        )

        tracking_time = (
            time.perf_counter() - tracking_start
        )

        logic_start = time.perf_counter()

        # ====================================================
        # STEP 3: TRAJECTORY AND PERSON SPEED
        # ====================================================

        person_centers = []
        tracked_people = []
        track_zones = {}

        for track in tracks:

            if not track.is_confirmed():
                continue

            # Ignore tracks not updated in this frame
            if track.time_since_update > 0:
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

            center = trajectory_manager.update(
                track_id,
                bbox,
                timestamp=video_timestamp
            )

            current_zone = zone_manager.get_zone(
                center
            )

            zone_status = (
                zone_transition_manager.update(
                    track_id,
                    current_zone
                )
            )

            direction = (
                trajectory_manager.get_direction(
                    track_id
                )
            )

            person_speed = (
                trajectory_manager.get_speed(
                    track_id
                )
            )

            person_centers.append(center)

            if current_zone is not None:
                track_zones[track_id] = current_zone

            tracked_people.append({
                "track_id": track_id,
                "bbox": bbox,
                "center": center,
                "current_zone": current_zone,
                "zone_status": zone_status,
                "direction": direction,
                "speed": person_speed
            })

        # ====================================================
        # STEP 4: ZONE COUNTS AND AVERAGE SPEED
        # ====================================================

        zone_counts = zone_manager.count_people(
            person_centers
        )

        zone_speeds = (
            trajectory_manager.get_zone_average_speeds(
                track_zones
            )
        )

        # ====================================================
        # STEP 5: COMBINED CROWD RISK
        # ====================================================

        zone_risks = risk_manager.calculate_all_zones(
            zone_counts,
            zone_speeds=zone_speeds
        )

        # ====================================================
        # STEP 6: PERSON RISK AND NAVIGATION
        # ====================================================

        navigation_info = None

        for person in tracked_people:

            track_id = person["track_id"]

            left, top, right, bottom = person["bbox"]

            center = person["center"]
            current_zone = person["current_zone"]
            direction = person["direction"]
            speed = person["speed"]

            if current_zone is None:
                person_risk = "UNKNOWN"
                safe_direction = "UNKNOWN"
                safe_zone = None

            else:

                person_risk_info = (
                    person_risk_manager.calculate_person_risk(
                        current_zone,
                        direction,
                        zone_risks
                    )
                )

                person_risk = person_risk_info["risk"]

                safe_info = (
                    safe_direction_manager.recommend(
                        current_zone,
                        direction,
                        zone_risks
                    )
                )

                safe_direction = safe_info["safe_direction"]
                safe_zone = safe_info["safe_zone"]

                if (
    person_risk in ("MEDIUM", "HIGH")
    and navigation_info is None
):

                    start_node = map_config.get_map_node(
                        current_zone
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
                            "direction": direction,
                            "person_risk": person_risk,
                            "safe_direction": safe_direction,
                            "safe_zone": safe_zone,
                            "start_node": start_node,
                            "path": route_result["path"],
                            "cost": route_result.get("cost"),
                            "rerouted": route_result["rerouted"]
                        }

            # Draw bounding box
            cv2.rectangle(
                frame,
                (left, top),
                (right, bottom),
                (0, 255, 0),
                2
            )

            speed_text = (
                f"{speed:.1f}px/s"
                if speed is not None
                else "N/A"
            )

            person_label = (
                f"ID:{track_id} | "
                f"{person_risk} | "
                f"{speed_text}"
            )

            cv2.putText(
                frame,
                person_label,
                (left, max(top - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                center,
                4,
                (0, 0, 255),
                -1
            )

        # ====================================================
        # STEP 7: DRAW ZONES AND CONGESTION RISK
        # ====================================================

        for zone_name, bounds in zone_manager.zones.items():

            x1, y1, x2, y2 = bounds

            risk_info = zone_risks[zone_name]

            count = zone_counts.get(zone_name, 0)
            risk_level = risk_info["risk"]

            occupancy_ratio = (
                risk_info["occupancy_ratio"]
            )

            congestion_risk = (
                risk_info["congestion_risk"]
            )

            average_speed = (
                risk_info["average_speed"]
            )

            if risk_level == "HIGH":
                color = (0, 0, 255)
            elif risk_level == "MEDIUM":
                color = (0, 255, 255)
            elif risk_level == "LOW":
                color = (0, 255, 0)
            else:
                color = (180, 180, 180)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            speed_text = (
                f"{average_speed:.1f} px/s"
                if average_speed is not None
                else "N/A"
            )

            lines = [
                f"{zone_name}: {count} people",
                f"Occupancy: {occupancy_ratio * 100:.0f}%",
                f"Avg Speed: {speed_text}",
                f"Congestion: {congestion_risk}",
                f"Final Risk: {risk_level}"
            ]

            # Keep text inside the zone where possible
            text_x = x1 + 8
            text_y = max(y1 + 25, 25)

            for index, line in enumerate(lines):

                y = text_y + index * 23

                if y >= frame_height:
                    break

                cv2.putText(
                    frame,
                    line,
                    (text_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    1
                )

        # ====================================================
        # STEP 8: NAVIGATION INFORMATION
        # ====================================================

        if navigation_info is not None:

            path = navigation_info["path"]

            route_text = (
                " -> ".join(path)
                if path is not None
                else "No route found"
            )

            status = (
                "REROUTED"
                if navigation_info["rerouted"]
                else "ACTIVE"
            )

            panel_lines = [
                "CROWDSENSE NAVIGATION",
                f"Person ID: {navigation_info['track_id']}",
                f"Current Zone: {navigation_info['current_zone']}",
                f"Direction: {navigation_info['direction']}",
                f"Person Risk: {navigation_info['person_risk']}",
                (
                    f"Safe Direction: "
                    f"{navigation_info['safe_direction']} -> "
                    f"{navigation_info['safe_zone']}"
                ),
                f"Map Node: {navigation_info['start_node']}",
                f"Route: {route_text}",
                f"Status: {status}"
            ]

            panel_x = 20
            panel_y = 160

            for index, line in enumerate(panel_lines):

                y = panel_y + index * 26

                if y >= frame_height:
                    break

                cv2.putText(
                    frame,
                    line,
                    (panel_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

        # ====================================================
        # STEP 9: PERFORMANCE PROFILING
        # ====================================================

        logic_time = (
            time.perf_counter() - logic_start
        )

        processing_time = (
            time.perf_counter() - frame_start_time
        )

        processed_frames += 1

        total_processing_time += processing_time
        total_detection_time += detection_time
        total_tracking_time += tracking_time
        total_logic_time += logic_time

        current_fps = (
            1.0 / processing_time
            if processing_time > 0
            else 0.0
        )

        latency_ms = processing_time * 1000

        cv2.putText(
            frame,
            f"FPS: {current_fps:.2f}",
            (
                max(10, frame_width - 260),
                max(25, frame_height - 70)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Latency: {latency_ms:.1f} ms",
            (
                max(10, frame_width - 260),
                max(50, frame_height - 40)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ====================================================
        # STEP 10: DISPLAY
        # ====================================================

        display_frame = cv2.resize(
            frame,
            None,
            fx=0.6,
            fy=0.6
        )

        cv2.imshow(
            "CrowdSense - Congestion Aware Navigation",
            display_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
# FINAL PERFORMANCE REPORT
# ============================================================

if processed_frames > 0:

    avg_total = total_processing_time / processed_frames
    avg_detection = total_detection_time / processed_frames
    avg_tracking = total_tracking_time / processed_frames
    avg_logic = total_logic_time / processed_frames

    average_fps = (
        1.0 / avg_total
        if avg_total > 0
        else 0.0
    )

    def percentage(component):
        return (
            component / avg_total * 100
            if avg_total > 0
            else 0.0
        )

    print("\n==========================================")
    print("     CROWDSENSE PERFORMANCE PROFILE")
    print("==========================================")

    print(f"Inference Resolution: {IMAGE_SIZE}")
    print(f"Video FPS: {video_fps:.2f}")
    print(f"Total Video Frames Read: {total_frames_read}")
    print(f"Frames Actually Processed: {processed_frames}")
    print(f"Frame Skip: Every {PROCESS_EVERY_N_FRAMES} frame(s)")

    print("\n----- COMPONENT LATENCY -----")

    print(
        f"RT-DETR Detection: "
        f"{avg_detection * 1000:.2f} ms "
        f"({percentage(avg_detection):.1f}%)"
    )

    print(
        f"DeepSORT Tracking: "
        f"{avg_tracking * 1000:.2f} ms "
        f"({percentage(avg_tracking):.1f}%)"
    )

    print(
        f"Risk + Navigation + Visualization: "
        f"{avg_logic * 1000:.2f} ms "
        f"({percentage(avg_logic):.1f}%)"
    )

    print("\n----- OVERALL PERFORMANCE -----")

    print(
        f"Average Processing Latency: "
        f"{avg_total * 1000:.2f} ms"
    )

    print(
        f"Average Processing FPS: "
        f"{average_fps:.2f}"
    )

    print("==========================================")

else:
    print("No frames were processed.")
