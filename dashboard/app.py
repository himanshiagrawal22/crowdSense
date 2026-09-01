import os
import sys
import cv2
import time
import threading

from flask import (
    Flask,
    render_template,
    Response,
    jsonify,
    request
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

SRC_DIR = os.path.join(
    BASE_DIR,
    "src"
)

if SRC_DIR not in sys.path:
    sys.path.insert(
        0,
        SRC_DIR
    )


# ============================================================
# CROWDSENSE IMPORTS
# ============================================================

from detector import PersonDetector
from tracker import PersonTracker
from trajectory import TrajectoryManager
from zones import ZoneManager, ZoneTransitionManager
from risk import RiskManager
from person_risk import PersonRiskManager
from safe_direction import SafeDirectionManager
from map_config import MapConfig
from navigation import CrowdAwareAStar
from dynamic_routing import DynamicRouteManager


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "data",
    "crowd.mp4"
)

IMAGE_SIZE = 320

PROCESS_EVERY_N_FRAMES = 2

GOAL_NODE = "Exit"

VALID_ZONES = [
    "Zone A",
    "Zone B",
    "Zone C"
]


# ============================================================
# INITIALIZE CROWDSENSE COMPONENTS
# ============================================================

detector = PersonDetector(
    confidence=0.5,
    image_size=IMAGE_SIZE
)

tracker = PersonTracker()

trajectory_manager = (
    TrajectoryManager()
)

risk_manager = (
    RiskManager()
)

person_risk_manager = (
    PersonRiskManager()
)

safe_direction_manager = (
    SafeDirectionManager()
)

zone_transition_manager = (
    ZoneTransitionManager()
)


# ============================================================
# NAVIGATION COMPONENTS
# ============================================================

map_config = MapConfig()

navigator = CrowdAwareAStar(
    graph=map_config.graph,
    coordinates=map_config.coordinates,
    risk_weight=1.0
)

route_managers = {}


# ============================================================
# SHARED DASHBOARD STATE
# ============================================================

state_lock = threading.Lock()

dashboard_state = {

    "zones": {

        "Zone A": {
            "count": 0,
            "risk": "LOW",
            "occupancy": 0.0
        },

        "Zone B": {
            "count": 0,
            "risk": "LOW",
            "occupancy": 0.0
        },

        "Zone C": {
            "count": 0,
            "risk": "LOW",
            "occupancy": 0.0
        }
    },

    "tracked_people": [],

    "selected_person": None,

    "selected_track_id": "AUTO",

    "navigation": None,

    "fps": 0.0,

    "latency_ms": 0.0
}


# ============================================================
# ROUTE MANAGER HELPER
# ============================================================

def get_route_manager(
    track_id,
    start_node
):

    key = (
        str(track_id),
        start_node
    )

    if key not in route_managers:

        route_managers[key] = (
            DynamicRouteManager(
                navigator
            )
        )

    return route_managers[key]


# ============================================================
# PERSON SELECTION HELPER
# ============================================================

def select_dashboard_person(
    valid_people,
    requested_track_id
):

    # --------------------------------------------------------
    # MANUAL MODE
    # --------------------------------------------------------

    if requested_track_id != "AUTO":

        for person in valid_people:

            if (
                str(
                    person["track_id"]
                )
                == str(
                    requested_track_id
                )
            ):

                return person

        return None


    # --------------------------------------------------------
    # AUTO MODE
    # Priority 1: HIGH-risk person
    # --------------------------------------------------------

    for person in valid_people:

        if (
            person["person_risk"]
            == "HIGH"
        ):

            return person


    # --------------------------------------------------------
    # AUTO MODE
    # Priority 2: first valid person
    # --------------------------------------------------------

    if valid_people:

        return valid_people[0]


    return None


# ============================================================
# PERSON JSON HELPER
# ============================================================

def person_to_json(
    person
):

    if person is None:
        return None


    return {

        "track_id":
            person[
                "track_id"
            ],

        "current_zone":
            person[
                "current_zone"
            ],

        "direction":
            person[
                "direction"
            ],

        "target_zone":
            person[
                "target_zone"
            ],

        "risk":
            person[
                "person_risk"
            ],

        "safe_direction":
            person[
                "safe_direction"
            ],

        "safe_zone":
            person[
                "safe_zone"
            ]
    }


# ============================================================
# VIDEO LOOP RESET
# ============================================================

def reset_video_session():
    """
    Reset playback-specific state when the recorded video
    reaches the end and starts again from frame 0.
    """

    global tracker
    global trajectory_manager
    global zone_transition_manager

    # Reset DeepSORT tracking state.
    tracker.reset()

    # Reset trajectory histories so coordinates from the
    # previous video loop do not leak into the new loop.
    trajectory_manager = TrajectoryManager()

    # Reset zone-transition histories.
    zone_transition_manager = ZoneTransitionManager()

    # Clear cached dynamic-route managers from old track IDs.
    route_managers.clear()

    # Reset dashboard state that belongs to the old playback.
    with state_lock:

        dashboard_state[
            "tracked_people"
        ] = []

        dashboard_state[
            "selected_person"
        ] = None

        dashboard_state[
            "selected_track_id"
        ] = "AUTO"

        dashboard_state[
            "navigation"
        ] = None

        dashboard_state[
            "fps"
        ] = 0.0

        dashboard_state[
            "latency_ms"
        ] = 0.0


# ============================================================
# VIDEO GENERATOR
# ============================================================

def generate_frames():

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )


    if not cap.isOpened():

        raise FileNotFoundError(
            f"Could not open video: "
            f"{VIDEO_PATH}"
        )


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


    zone_manager = ZoneManager(
        frame_width,
        frame_height
    )


    frame_number = 0


    while True:

        # ====================================================
        # READ FRAME
        # ====================================================

        success, frame = cap.read()


        if not success:

            # ------------------------------------------------
            # Recorded video reached the end.
            # Restart from frame 0 and clear playback-specific
            # tracking, trajectory and routing state.
            # ------------------------------------------------

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                0
            )

            frame_number = 0

            reset_video_session()

            continue


        frame_number += 1


        if (
            frame_number
            % PROCESS_EVERY_N_FRAMES
            != 0
        ):

            continue


        frame_start = (
            time.perf_counter()
        )


        # ====================================================
        # STEP 1: RT-DETR PERSON DETECTION
        # ====================================================

        detections = (
            detector.detect_for_tracking(
                frame
            )
        )


        # ====================================================
        # STEP 2: DEEPSORT TRACKING
        # ====================================================

        tracks = tracker.update(
            detections,
            frame
        )


        # ====================================================
        # STEP 3:
        # TRAJECTORY + DIRECTION + CAMERA ZONE
        # ====================================================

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


            center = (
                trajectory_manager.update(
                    track_id,
                    bbox
                )
            )


            person_centers.append(
                center
            )


            current_zone = (
                zone_manager.get_zone(
                    center
                )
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


            tracked_people.append({

                "track_id":
                    track_id,

                "bbox":
                    bbox,

                "center":
                    center,

                "current_zone":
                    current_zone,

                "zone_status":
                    zone_status,

                "direction":
                    direction
            })


        # ====================================================
        # STEP 4: ZONE COUNTS
        # ====================================================

        zone_counts = (
            zone_manager.count_people(
                person_centers
            )
        )


        # ====================================================
        # STEP 5: ZONE RISKS
        # ====================================================

        zone_risks = (
            risk_manager.calculate_all_zones(
                zone_counts
            )
        )


        # ====================================================
        # STEP 6:
        # PERSON RISK + SAFE DIRECTION
        # ====================================================

        analyzed_people = []


        for person in tracked_people:

            current_zone = (
                person[
                    "current_zone"
                ]
            )


            direction = (
                person[
                    "direction"
                ]
            )


            person_risk_info = (
                person_risk_manager
                .calculate_person_risk(
                    current_zone,
                    direction,
                    zone_risks
                )
            )


            safe_info = (
                safe_direction_manager
                .recommend(
                    current_zone,
                    direction,
                    zone_risks
                )
            )


            analyzed_people.append({

                **person,

                "target_zone":
                    person_risk_info[
                        "target_zone"
                    ],

                "person_risk":
                    person_risk_info[
                        "risk"
                    ],

                "safe_direction":
                    safe_info[
                        "safe_direction"
                    ],

                "safe_zone":
                    safe_info[
                        "safe_zone"
                    ]
            })


        # ====================================================
        # STEP 7:
        # VALID PERSONS INSIDE CAMERA ZONES
        # ====================================================

        valid_people = [

            person

            for person in analyzed_people

            if (
                person[
                    "current_zone"
                ]
                in VALID_ZONES
            )
        ]


        # ====================================================
        # STEP 8:
        # AUTO / MANUAL PERSON SELECTION
        # ====================================================

        with state_lock:

            requested_track_id = str(
                dashboard_state.get(
                    "selected_track_id",
                    "AUTO"
                )
            )


        selected_person = (
            select_dashboard_person(
                valid_people,
                requested_track_id
            )
        )


        # ====================================================
        # STEP 9:
        # CROWD-AWARE A* FOR SELECTED PERSON
        # ====================================================

        navigation_data = None


        if selected_person is not None:

            current_zone = (
                selected_person[
                    "current_zone"
                ]
            )


            start_node = (
                map_config.get_map_node(
                    current_zone
                )
            )


            if start_node is not None:

                route_manager = (
                    get_route_manager(
                        selected_person[
                            "track_id"
                        ],
                        start_node
                    )
                )


                route_result = (
                    route_manager.update_route(
                        start_node,
                        GOAL_NODE,
                        zone_risks
                    )
                )


                navigation_data = {

                    "track_id":
                        selected_person[
                            "track_id"
                        ],

                    "start_node":
                        start_node,

                    "goal_node":
                        GOAL_NODE,

                    "path":
                        route_result[
                            "path"
                        ],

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
        # STEP 10:
        # DRAW TRACKED PEOPLE
        # ====================================================

        if selected_person is not None:

            selected_track_string = str(
                selected_person[
                    "track_id"
                ]
            )

        else:

            selected_track_string = None


        for person in analyzed_people:

            track_id = (
                person[
                    "track_id"
                ]
            )


            left, top, right, bottom = (
                person[
                    "bbox"
                ]
            )


            center = (
                person[
                    "center"
                ]
            )


            # Selected person highlighted differently
            if (
                selected_track_string
                is not None
                and str(track_id)
                == selected_track_string
            ):

                box_color = (
                    255,
                    180,
                    0
                )

                box_thickness = 3

            else:

                box_color = (
                    0,
                    255,
                    0
                )

                box_thickness = 2


            cv2.rectangle(
                frame,
                (left, top),
                (right, bottom),
                box_color,
                box_thickness
            )


            cv2.circle(
                frame,
                center,
                4,
                (0, 0, 255),
                -1
            )


            label = (
                f"ID:{track_id}"
            )


            cv2.putText(
                frame,
                label,
                (
                    left,
                    max(
                        top - 8,
                        20
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color,
                1
            )


        # ====================================================
        # STEP 11:
        # DRAW CAMERA ZONES
        # ====================================================

        for (
            zone_name,
            (
                x1,
                y1,
                x2,
                y2
            )
        ) in zone_manager.zones.items():


            risk_level = (
                zone_risks[
                    zone_name
                ][
                    "risk"
                ]
            )


            count = (
                zone_counts[
                    zone_name
                ]
            )


            # OpenCV uses BGR
            if risk_level == "LOW":

                zone_color = (
                    80,
                    220,
                    150
                )

            elif risk_level == "MEDIUM":

                zone_color = (
                    0,
                    190,
                    255
                )

            else:

                zone_color = (
                    70,
                    70,
                    255
                )


            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                zone_color,
                2
            )


            zone_text = (
                f"{zone_name}: "
                f"{count} | "
                f"{risk_level}"
            )


            cv2.putText(
                frame,
                zone_text,
                (
                    x1 + 8,
                    25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                zone_color,
                2
            )


        # ====================================================
        # STEP 12:
        # PERFORMANCE
        # ====================================================

        processing_time = (
            time.perf_counter()
            - frame_start
        )


        if processing_time > 0:

            fps = (
                1.0
                / processing_time
            )

        else:

            fps = 0.0


        latency_ms = (
            processing_time
            * 1000
        )


        # ====================================================
        # STEP 13:
        # LIVE ZONE JSON
        # ====================================================

        live_zones = {}


        for zone_name in VALID_ZONES:

            count = (
                zone_counts.get(
                    zone_name,
                    0
                )
            )


            risk_info = (
                zone_risks.get(
                    zone_name,
                    {}
                )
            )


            live_zones[
                zone_name
            ] = {

                "count":
                    count,

                "risk":
                    risk_info.get(
                        "risk",
                        "UNKNOWN"
                    ),

                "occupancy":
                    risk_info.get(
                        "occupancy_ratio",
                        0.0
                    )
            }


        # ====================================================
        # STEP 14:
        # ALL VALID TRACKED PEOPLE JSON
        # ====================================================

        people_json = [

            person_to_json(
                person
            )

            for person in valid_people
        ]


        # ====================================================
        # STEP 15:
        # SELECTED PERSON JSON
        # ====================================================

        person_json = (
            person_to_json(
                selected_person
            )
        )


        # ====================================================
        # STEP 16:
        # UPDATE SHARED DASHBOARD STATE
        # ====================================================

        with state_lock:

            dashboard_state[
                "zones"
            ] = live_zones


            dashboard_state[
                "tracked_people"
            ] = people_json


            dashboard_state[
                "selected_person"
            ] = person_json


            dashboard_state[
                "navigation"
            ] = navigation_data


            dashboard_state[
                "fps"
            ] = round(
                fps,
                2
            )


            dashboard_state[
                "latency_ms"
            ] = round(
                latency_ms,
                1
            )


        # ====================================================
        # STEP 17:
        # JPEG ENCODING FOR BROWSER STREAM
        # ====================================================

        success, buffer = (
            cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    80
                ]
            )
        )


        if not success:
            continue


        frame_bytes = (
            buffer.tobytes()
        )


        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# LIVE VIDEO ROUTE
# ============================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# ============================================================
# LIVE DASHBOARD STATUS API
# ============================================================

@app.route("/api/status")
def api_status():

    with state_lock:

        return jsonify(
            dashboard_state
        )


# ============================================================
# AUTO / MANUAL PERSON SELECTION API
# ============================================================

@app.route(
    "/api/select_person",
    methods=["POST"]
)
def select_person():

    data = (
        request.get_json(
            silent=True
        )
        or {}
    )


    requested = (
        data.get(
            "track_id",
            "AUTO"
        )
    )


    if requested is None:

        requested = "AUTO"


    requested = str(
        requested
    )


    if (
        requested.upper()
        == "AUTO"
    ):

        requested = "AUTO"


    with state_lock:

        dashboard_state[
            "selected_track_id"
        ] = requested


    return jsonify({

        "success":
            True,

        "selected_track_id":
            requested
    })


# ============================================================
# START FLASK SERVER
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        threaded=True,
        use_reloader=False
    )