import cv2
import time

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

VIDEO_PATH = "../data/crowd.mp4"

# Process every 2nd video frame
PROCESS_EVERY_N_FRAMES = 2

# RT-DETR inference resolution
IMAGE_SIZE = 320


# ============================================================
# INITIALIZE CROWDSENSE COMPONENTS
# ============================================================

detector = PersonDetector(
    confidence=0.5,
    image_size=IMAGE_SIZE
)

tracker = PersonTracker()

trajectory_manager = TrajectoryManager()

risk_manager = RiskManager()

person_risk_manager = PersonRiskManager()

safe_direction_manager = SafeDirectionManager()


# ============================================================
# INITIALIZE NAVIGATION COMPONENTS
# ============================================================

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


# ============================================================
# PERFORMANCE PROFILING VARIABLES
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

cap = cv2.VideoCapture(
    VIDEO_PATH
)

if not cap.isOpened():

    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )


# Get original video dimensions
frame_width = int(
    cap.get(
        cv2.CAP_PROP_FRAME_WIDTH
    )
)

frame_height = int(
    cap.get(
        cv2.CAP_PROP_FRAME_HEIGHT
    )
)


# ============================================================
# CREATE CAMERA ZONES
# ============================================================

zone_manager = ZoneManager(
    frame_width,
    frame_height
)

zone_transition_manager = (
    ZoneTransitionManager()
)


# ============================================================
# MAIN VIDEO LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Read frame
    # --------------------------------------------------------

    success, frame = cap.read()

    if not success:
        break

    total_frames_read += 1


    # --------------------------------------------------------
    # FRAME SKIPPING
    # --------------------------------------------------------

    if (
        total_frames_read
        % PROCESS_EVERY_N_FRAMES
        != 0
    ):
        continue


    # ========================================================
    # START TOTAL PIPELINE TIMER
    # ========================================================

    frame_start_time = (
        time.perf_counter()
    )


    # ========================================================
    # STEP 1: RT-DETR PERSON DETECTION
    # ========================================================

    detection_start = (
        time.perf_counter()
    )

    detections = (
        detector.detect_for_tracking(
            frame
        )
    )

    detection_time = (
        time.perf_counter()
        - detection_start
    )


    # ========================================================
    # STEP 2: DEEPSORT TRACKING
    # ========================================================

    tracking_start = (
        time.perf_counter()
    )

    tracks = tracker.update(
        detections,
        frame
    )

    tracking_time = (
        time.perf_counter()
        - tracking_start
    )


    # ========================================================
    # START CROWD LOGIC TIMER
    # ========================================================

    logic_start = (
        time.perf_counter()
    )


    # ========================================================
    # STEP 3: COLLECT TRACKED PERSON INFORMATION
    # ========================================================

    person_centers = []

    tracked_people = []


    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = (
            track.track_id
        )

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


        # ----------------------------------------------------
        # Update trajectory
        # ----------------------------------------------------

        center = (
            trajectory_manager.update(
                track_id,
                bbox
            )
        )

        person_centers.append(
            center
        )


        # ----------------------------------------------------
        # Determine current camera zone
        # ----------------------------------------------------

        current_zone = (
            zone_manager.get_zone(
                center
            )
        )


        # ----------------------------------------------------
        # Detect zone transition
        # ----------------------------------------------------

        zone_status = (
            zone_transition_manager.update(
                track_id,
                current_zone
            )
        )


        # ----------------------------------------------------
        # Estimate movement direction
        # ----------------------------------------------------

        direction = (
            trajectory_manager.get_direction(
                track_id
            )
        )


        tracked_people.append(
            {
                "track_id": track_id,
                "bbox": bbox,
                "center": center,
                "current_zone": current_zone,
                "zone_status": zone_status,
                "direction": direction
            }
        )


    # ========================================================
    # STEP 4: ZONE PERSON COUNT
    # ========================================================

    zone_counts = (
        zone_manager.count_people(
            person_centers
        )
    )


    # ========================================================
    # STEP 5: ZONE RISK CALCULATION
    # ========================================================

    zone_risks = (
        risk_manager.calculate_all_zones(
            zone_counts
        )
    )


    # ========================================================
    # STEP 6: PERSON RISK + SAFE DIRECTION + NAVIGATION
    # ========================================================

    navigation_info = None


    for person in tracked_people:

        track_id = (
            person["track_id"]
        )

        left, top, right, bottom = (
            person["bbox"]
        )

        center = (
            person["center"]
        )

        current_zone = (
            person["current_zone"]
        )

        direction = (
            person["direction"]
        )


        # ----------------------------------------------------
        # PERSON-SPECIFIC RISK
        # ----------------------------------------------------

        person_risk_info = (
            person_risk_manager
            .calculate_person_risk(
                current_zone,
                direction,
                zone_risks
            )
        )

        person_risk = (
            person_risk_info["risk"]
        )


        # ----------------------------------------------------
        # SAFE DIRECTION RECOMMENDATION
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # CAMERA ZONE → MAP NODE → CROWD-AWARE A*
        # ----------------------------------------------------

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
                    "track_id":
                        track_id,

                    "current_zone":
                        current_zone,

                    "direction":
                        direction,

                    "person_risk":
                        person_risk,

                    "safe_direction":
                        safe_direction,

                    "safe_zone":
                        safe_zone,

                    "start_node":
                        start_node,

                    "path":
                        route_result["path"],

                    "cost":
                        route_result.get(
                            "cost"
                        ),

                    "rerouted":
                        route_result[
                            "rerouted"
                        ]
                }


        # ====================================================
        # DRAW PERSON BOUNDING BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )


        # ----------------------------------------------------
        # Compact person label
        # ----------------------------------------------------

        person_label = (
            f"ID:{track_id} | "
            f"{person_risk}"
        )

        cv2.putText(
            frame,
            person_label,
            (
                left,
                max(
                    top - 10,
                    20
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )


        # ----------------------------------------------------
        # Person center point
        # ----------------------------------------------------

        cv2.circle(
            frame,
            center,
            4,
            (0, 0, 255),
            -1
        )


    # ========================================================
    # STEP 7: DRAW CAMERA ZONES + RISK
    # ========================================================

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

        count = (
            zone_counts[
                zone_name
            ]
        )

        risk_info = (
            zone_risks[
                zone_name
            ]
        )

        risk_level = (
            risk_info[
                "risk"
            ]
        )

        occupancy_ratio = (
            risk_info[
                "occupancy_ratio"
            ]
        )


        cv2.putText(
            frame,
            (
                f"{zone_name}: "
                f"{count} people | "
                f"Risk: {risk_level}"
            ),
            (
                x1 + 20,
                40
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        cv2.putText(
            frame,
            (
                f"Occupancy: "
                f"{occupancy_ratio * 100:.0f}%"
            ),
            (
                x1 + 20,
                75
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


    # ========================================================
    # STEP 8: NAVIGATION PANEL
    # ========================================================

    if navigation_info is not None:

        path = (
            navigation_info["path"]
        )

        if path is not None:

            route_text = (
                " -> ".join(
                    path
                )
            )

        else:

            route_text = (
                "No route found"
            )


        if navigation_info["rerouted"]:

            status = "REROUTED"

        else:

            status = "ACTIVE"


        panel_lines = [

            "CROWDSENSE NAVIGATION",

            (
                f"Person ID: "
                f"{navigation_info['track_id']}"
            ),

            (
                f"Current Zone: "
                f"{navigation_info['current_zone']}"
            ),

            (
                f"Direction: "
                f"{navigation_info['direction']}"
            ),

            (
                f"Person Risk: "
                f"{navigation_info['person_risk']}"
            ),

            (
                f"Safe Direction: "
                f"{navigation_info['safe_direction']}"
                f" -> "
                f"{navigation_info['safe_zone']}"
            ),

            (
                f"Map Node: "
                f"{navigation_info['start_node']}"
            ),

            (
                f"Route: "
                f"{route_text}"
            ),

            (
                f"Status: "
                f"{status}"
            )
        ]


        panel_x = 20
        panel_y = 115


        for index, text in enumerate(
            panel_lines
        ):

            cv2.putText(
                frame,
                text,
                (
                    panel_x,
                    panel_y
                    + index * 28
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2
            )


    # ========================================================
    # END CROWD LOGIC TIMER
    # ========================================================

    logic_time = (
        time.perf_counter()
        - logic_start
    )


    # ========================================================
    # STEP 9: TOTAL PERFORMANCE MEASUREMENT
    # ========================================================

    frame_end_time = (
        time.perf_counter()
    )

    processing_time = (
        frame_end_time
        - frame_start_time
    )


    # --------------------------------------------------------
    # Store profiling values
    # --------------------------------------------------------

    processed_frames += 1

    total_processing_time += (
        processing_time
    )

    total_detection_time += (
        detection_time
    )

    total_tracking_time += (
        tracking_time
    )

    total_logic_time += (
        logic_time
    )


    # --------------------------------------------------------
    # Current FPS
    # --------------------------------------------------------

    if processing_time > 0:

        current_fps = (
            1.0
            / processing_time
        )

    else:

        current_fps = 0.0


    # --------------------------------------------------------
    # Current latency
    # --------------------------------------------------------

    latency_ms = (
        processing_time
        * 1000
    )


    # ========================================================
    # SHOW FPS + LATENCY ON FRAME
    # ========================================================

    cv2.putText(
        frame,
        (
            f"FPS: "
            f"{current_fps:.2f}"
        ),
        (
            frame_width - 260,
            frame_height - 70
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        (
            f"Latency: "
            f"{latency_ms:.1f} ms"
        ),
        (
            frame_width - 260,
            frame_height - 40
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # ========================================================
    # STEP 10: RESIZE ONLY FOR DISPLAY
    # ========================================================

    display_frame = cv2.resize(
        frame,
        None,
        fx=0.6,
        fy=0.6
    )


    cv2.imshow(
        (
            "CrowdSense - "
            "Live Risk Aware Navigation"
        ),
        display_frame
    )


    # Press q to stop
    if (
        cv2.waitKey(1)
        & 0xFF
        == ord("q")
    ):
        break


# ============================================================
# FINAL PERFORMANCE PROFILE
# ============================================================

if processed_frames > 0:

    avg_total = (
        total_processing_time
        / processed_frames
    )

    avg_detection = (
        total_detection_time
        / processed_frames
    )

    avg_tracking = (
        total_tracking_time
        / processed_frames
    )

    avg_logic = (
        total_logic_time
        / processed_frames
    )


    if avg_total > 0:

        average_fps = (
            1.0 / avg_total
        )

    else:

        average_fps = 0.0


    # --------------------------------------------------------
    # Percentage contribution
    # --------------------------------------------------------

    detection_percentage = (
        avg_detection
        / avg_total
        * 100
    )

    tracking_percentage = (
        avg_tracking
        / avg_total
        * 100
    )

    logic_percentage = (
        avg_logic
        / avg_total
        * 100
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n"
        "=========================================="
    )

    print(
        "     CROWDSENSE PERFORMANCE PROFILE"
    )

    print(
        "=========================================="
    )


    print(
        f"\nInference Resolution: "
        f"{IMAGE_SIZE}"
    )

    print(
        f"Total Video Frames Read: "
        f"{total_frames_read}"
    )

    print(
        f"Frames Actually Processed: "
        f"{processed_frames}"
    )

    print(
        f"Frame Skip Setting: "
        f"Every "
        f"{PROCESS_EVERY_N_FRAMES} "
        f"frame(s)"
    )


    print(
        "\n----- COMPONENT LATENCY -----"
    )

    print(
        f"RT-DETR Detection: "
        f"{avg_detection * 1000:.2f} ms "
        f"({detection_percentage:.1f}%)"
    )

    print(
        f"DeepSORT Tracking: "
        f"{avg_tracking * 1000:.2f} ms "
        f"({tracking_percentage:.1f}%)"
    )

    print(
        f"Risk + Navigation + Visualization: "
        f"{avg_logic * 1000:.2f} ms "
        f"({logic_percentage:.1f}%)"
    )


    print(
        "\n----- OVERALL PERFORMANCE -----"
    )

    print(
        f"Average Processing Latency: "
        f"{avg_total * 1000:.2f} ms"
    )

    print(
        f"Average Processing FPS: "
        f"{average_fps:.2f}"
    )

    print(
        "=========================================="
    )


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()