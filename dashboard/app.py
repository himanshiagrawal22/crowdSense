import os
import sys
import cv2
import time
import threading
from collections import defaultdict
import math

from flask import (
    Flask,
    render_template,
    Response,
    jsonify,
    request
)

from werkzeug.utils import secure_filename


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
# INPUT CONFIGURATION
# ============================================================

# Default source when CrowdSense starts.
INPUT_MODE = "CAMERA"

CAMERA_INDEX = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

IMAGE_SIZE = 640

GOAL_NODE = "Exit"

VALID_ZONES = [
    "Zone A",
    "Zone B",
    "Zone C"
]


# ============================================================
# VIDEO UPLOAD CONFIGURATION
# ============================================================

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "data",
    "uploads"
)

os.makedirs(
    UPLOAD_DIR,
    exist_ok=True
)

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".m4v"
}


# ============================================================
# RUNTIME INPUT STATE
# ============================================================

input_lock = threading.Lock()

input_state = {

    "mode":
        INPUT_MODE,

    "video_path":
        None,

    "video_name":
        None,

    "version":
        0
}


# ============================================================
# CROWDSENSE COMPONENTS
# ============================================================

detector = PersonDetector(
    model_path=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "rtdetr-l_openvino_model"
    ),
    confidence=0.15,
    image_size=IMAGE_SIZE
)

tracker = PersonTracker()

trajectory_manager = (
    TrajectoryManager()
)

zone_transition_manager = (
    ZoneTransitionManager()
)


# ============================================================
# RISK CONFIGURATION
# ============================================================

risk_manager = RiskManager(

    zone_capacities={

        "Zone A": 8,

        # Controlled small-area demonstration capacity.
        "Zone B": 2,

        "Zone C": 8
    }
)

person_risk_manager = (
    PersonRiskManager()
)

safe_direction_manager = (
    SafeDirectionManager()
)


# ============================================================
# MAP + NAVIGATION
# ============================================================

map_config = MapConfig()

navigator = CrowdAwareAStar(

    graph=
        map_config.graph,

    coordinates=
        map_config.coordinates,

    risk_weight=
        1.0
)

route_managers = {}


# ============================================================
# SHARED LOCKS
# ============================================================

state_lock = threading.Lock()

analytics_lock = threading.Lock()

# Prevent camera/video pipelines from modifying DeepSORT
# at the same moment during a source switch.
pipeline_lock = threading.Lock()


# ============================================================
# EMPTY ZONE STATE
# ============================================================

def empty_zone_state():

    return {

        "Zone A": {

            "count":
                0,

            "risk":
                "LOW",

            "occupancy":
                0.0
        },

        "Zone B": {

            "count":
                0,

            "risk":
                "LOW",

            "occupancy":
                0.0
        },

        "Zone C": {

            "count":
                0,

            "risk":
                "LOW",

            "occupancy":
                0.0
        }
    }


# ============================================================
# DASHBOARD STATE
# ============================================================

dashboard_state = {

    "zones":
        empty_zone_state(),

    "tracked_people":
        [],

    "selected_person":
        None,

    "selected_track_id":
        "AUTO",

    "navigation":
        None,

    "fps":
        0.0,

    "latency_ms":
        0.0,

    "input_mode":
        INPUT_MODE,

    "input_name":
        "Live Camera"
}


# ============================================================
# CAMERA OVERLAY STATE
# ============================================================

latest_analytics = {

    "people":
        [],

    "zones":
        {},

    "selected_track_id":
        None
}


# ============================================================
# INPUT SOURCE HELPERS
# ============================================================

def get_input_snapshot():

    with input_lock:

        return {

            "mode":
                input_state[
                    "mode"
                ],

            "video_path":
                input_state[
                    "video_path"
                ],

            "video_name":
                input_state[
                    "video_name"
                ],

            "version":
                input_state[
                    "version"
                ]
        }


def source_is_current(
    expected_mode,
    expected_version
):

    with input_lock:

        return (

            input_state[
                "mode"
            ]
            ==
            expected_mode

            and

            input_state[
                "version"
            ]
            ==
            expected_version
        )


def set_input_source(
    mode,
    video_path=None,
    video_name=None
):

    normalized_mode = (

        str(mode)
        .upper()
        .strip()
    )


    if normalized_mode not in {

        "CAMERA",
        "VIDEO"

    }:

        raise ValueError(

            "Input mode must be "
            "CAMERA or VIDEO."
        )


    with input_lock:

        input_state[
            "mode"
        ] = normalized_mode


        # Keep runtime source state unambiguous.
        # CAMERA mode must never retain an active video path.
        if normalized_mode == "CAMERA":

            input_state[
                "video_path"
            ] = None

            input_state[
                "video_name"
            ] = None

        else:

            input_state[
                "video_path"
            ] = video_path

            input_state[
                "video_name"
            ] = video_name


        # Every switch creates a new generation/version.
        # Old browser streams detect this and stop.
        input_state[
            "version"
        ] += 1


        version = input_state[
            "version"
        ]


        current_video_name = (

            input_state[
                "video_name"
            ]
        )


    with state_lock:

        dashboard_state[
            "input_mode"
        ] = normalized_mode


        dashboard_state[
            "input_name"
        ] = (

            current_video_name

            if normalized_mode
            == "VIDEO"

            else
            "Live Camera"
        )


    return version


# ============================================================
# ALLOWED VIDEO FILE
# ============================================================

def allowed_video_file(
    filename
):

    if not filename:

        return False


    extension = (

        os.path.splitext(
            filename
        )[1]
        .lower()
    )


    return (

        extension

        in

        ALLOWED_VIDEO_EXTENSIONS
    )


# ============================================================
# ROUTE MANAGER
# ============================================================

def get_route_manager(
    track_id,
    start_node
):

    key = (

        str(
            track_id
        ),

        start_node
    )


    if key not in route_managers:

        route_managers[
            key
        ] = (

            DynamicRouteManager(
                navigator
            )
        )


    return route_managers[
        key
    ]


# ============================================================
# PERSON SELECTION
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
                    person[
                        "track_id"
                    ]
                )

                ==

                str(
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

            person[
                "person_risk"
            ]

            ==

            "HIGH"
        ):

            return person


    # --------------------------------------------------------
    # AUTO MODE
    # Priority 2: first visible valid person
    # --------------------------------------------------------

    if valid_people:

        return valid_people[
            0
        ]


    return None


# ============================================================
# PERSON JSON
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
# RESET PROCESSING SESSION
# ============================================================

def reset_processing_session():

    global trajectory_manager

    global zone_transition_manager


    # Wait until any current AI cycle has completed before
    # resetting the shared DeepSORT/trajectory state.
    with pipeline_lock:

        tracker.reset()


        trajectory_manager = (

            TrajectoryManager()
        )


        zone_transition_manager = (

            ZoneTransitionManager()
        )


        route_managers.clear()


        # ----------------------------------------------------
        # RESET CAMERA OVERLAY
        # ----------------------------------------------------

        with analytics_lock:

            latest_analytics[
                "people"
            ] = []


            latest_analytics[
                "zones"
            ] = {}


            latest_analytics[
                "selected_track_id"
            ] = None


        # ----------------------------------------------------
        # RESET DASHBOARD ANALYTICS
        # ----------------------------------------------------

        with state_lock:

            dashboard_state[
                "zones"
            ] = empty_zone_state()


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
# ADAPTIVE PERSON POSITION FOR CAMERA ZONE MAPPING
# ============================================================

def get_zone_anchor(bbox, frame_width, frame_height):
    """
    Estimate a stable camera-zone position for both normal CCTV
    views and large/close/partially cropped person detections.

    This anchor is used only for zone assignment/counting.
    TrajectoryManager continues to use the original bbox-based
    trajectory center for movement direction estimation.
    """

    left, top, right, bottom = bbox

    left = max(0, min(int(left), frame_width - 1))
    right = max(0, min(int(right), frame_width - 1))
    top = max(0, min(int(top), frame_height - 1))
    bottom = max(0, min(int(bottom), frame_height - 1))

    bbox_width = max(right - left, 1)
    bbox_height = max(bottom - top, 1)

    frame_area = max(frame_width * frame_height, 1)
    bbox_area_ratio = (bbox_width * bbox_height) / frame_area

    margin_x = max(int(frame_width * 0.02), 2)
    margin_y = max(int(frame_height * 0.02), 2)

    touches_left = left <= margin_x
    touches_right = right >= frame_width - 1 - margin_x
    touches_bottom = bottom >= frame_height - 1 - margin_y

    very_close = bbox_area_ratio >= 0.35
    moderately_close = bbox_area_ratio >= 0.18

    # Horizontal anchor. For close cropped detections, compensate
    # slightly toward the cropped side instead of trusting the
    # visible-box center blindly.
    anchor_x = int((left + right) / 2)

    if very_close and touches_left:
        anchor_x = int(left + bbox_width * 0.35)
    elif very_close and touches_right:
        anchor_x = int(left + bbox_width * 0.65)
    elif moderately_close and touches_left:
        anchor_x = int(left + bbox_width * 0.40)
    elif moderately_close and touches_right:
        anchor_x = int(left + bbox_width * 0.60)

    # Normal detections use the foot/ground approximation.
    # Close or bottom-cropped detections use a lower visible-body
    # point because the absolute bottom edge is less reliable.
    if not very_close and not touches_bottom:
        anchor_y = bottom
    elif not very_close:
        anchor_y = int(top + bbox_height * 0.85)
    else:
        anchor_y = int(top + bbox_height * 0.72)

    anchor_x = max(0, min(anchor_x, frame_width - 1))
    anchor_y = max(0, min(anchor_y, frame_height - 1))

    return (anchor_x, anchor_y)


# ============================================================
# SHARED AI PIPELINE
# ============================================================

def analyze_frame(
    frame,
    zone_manager,
    source_mode,
    frame_timestamp=None
):

    """
    One complete CrowdSense analytics cycle:

    RT-DETR
        ->
    DeepSORT
        ->
    trajectory
        ->
    camera zones
        ->
    occupancy risk
        ->
    person-specific risk
        ->
    safe direction
        ->
    camera-to-map zone mapping
        ->
    crowd-aware A*
    """


    frame_height, frame_width = (
        frame.shape[:2]
    )


    frame_start = (

        time.perf_counter()
    )


       # Only one source is allowed to modify DeepSORT and
    # trajectory state at one time.
    lock_start = time.perf_counter()
    with pipeline_lock:
        lock_ms = (time.perf_counter() - lock_start) * 1000

        # RT-DETR detection
        detection_start = time.perf_counter()

        detections = detector.detect_for_tracking(frame)

        detection_ms = (
            time.perf_counter() - detection_start
        ) * 1000

        # DeepSORT tracking
        tracking_start = time.perf_counter()

        tracks = tracker.update(detections, frame)

        tracking_ms = (
            time.perf_counter() - tracking_start
        ) * 1000

        print(
            f"Raw detections: {len(detections)} | "
            f"Confirmed active tracks: "
            f"{sum(t.is_confirmed() and t.time_since_update == 0 for t in tracks)}"
        )

        print(
            f"[Performance] RT-DETR: {detection_ms:.1f} ms | "
            f"DeepSORT: {tracking_ms:.1f} ms"
        )


        # ====================================================
        # TRACKED PEOPLE
        # ====================================================

        trajectory_start = time.perf_counter()
        person_centers = []

        tracked_people = []


        for track in tracks:


            if not track.is_confirmed():

                continue


            # Do not count stale predicted tracks.
            if track.time_since_update > 0:

                continue


            track_id = (

                track.track_id
            )


            (
                left,
                top,
                right,
                bottom

            ) = map(

                int,

                track.to_ltrb()
            )


            bbox = (

                left,
                top,
                right,
                bottom
            )


            # =================================================
            # TRAJECTORY
            # =================================================

            trajectory_center = (

               trajectory_manager.update(
    track_id,
    bbox,
   timestamp=frame_timestamp
)
            )


            # =================================================
            # ADAPTIVE CAMERA-ZONE POSITION
            # =================================================

            zone_anchor = (

                get_zone_anchor(

                    bbox,

                    frame_width,

                    frame_height
                )
            )


            # Zone occupancy uses the adaptive physical anchor,
            # while trajectory/direction keeps its own center.
            person_centers.append(
                zone_anchor
            )


            # =================================================
            # CAMERA ZONE
            # =================================================

            current_zone = (

                zone_manager.get_zone(
                    zone_anchor
                )
            )


            zone_status = (

                zone_transition_manager.update(

                    track_id,

                    current_zone
                )
            )


            # =================================================
            # MOVEMENT DIRECTION
            # =================================================

            direction = (

                trajectory_manager.get_direction(
                    track_id
                )
            )


            # Speed in pixels/second, calculated from timestamped trajectories.
            # Missing history must not be treated as zero speed.
            person_speed = trajectory_manager.get_speed(track_id)
            if not isinstance(person_speed, (int, float)) or not math.isfinite(person_speed):
                person_speed = None

            tracked_people.append({

                "track_id":
                    track_id,

                "bbox":
                    bbox,

                "center":
                    trajectory_center,

                "zone_anchor":
                    zone_anchor,

                "current_zone":
                    current_zone,

                "zone_status":
                    zone_status,

                "direction":
                    direction,

                "speed":
                    person_speed
            })


        # ====================================================
        # ZONE COUNTS
        # ====================================================

        trajectory_ms = (time.perf_counter() - trajectory_start) * 1000
        risk_start = time.perf_counter()
        zone_counts = (

            zone_manager.count_people(
                person_centers
            )
        )


        # ====================================================
        # ZONE AVERAGE MOVEMENT SPEED (PIXELS / SECOND)
        # ====================================================

        zone_speed_samples = defaultdict(list)

        for person in tracked_people:
            zone_name = person["current_zone"]
            speed = person["speed"]
            if zone_name in VALID_ZONES and speed is not None:
                zone_speed_samples[zone_name].append(speed)

        zone_speeds = {
            zone_name: (
                sum(zone_speed_samples[zone_name]) / len(zone_speed_samples[zone_name])
                if zone_speed_samples[zone_name]
                else None
            )
            for zone_name in VALID_ZONES
        }

        # ====================================================
        # ZONE CROWD RISK
        # ====================================================

        zone_risks = (

            risk_manager.calculate_all_zones(
                zone_counts,
                zone_speeds=zone_speeds
            )
        )


        # ====================================================
        # PERSON-SPECIFIC ANALYSIS
        # ====================================================

        risk_ms = (time.perf_counter() - risk_start) * 1000
        person_analysis_start = time.perf_counter()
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


            # ------------------------------------------------
            # PERSON RISK
            # ------------------------------------------------

            person_risk_info = (

                person_risk_manager
                .calculate_person_risk(

                    current_zone,

                    direction,

                    zone_risks
                )
            )


            # ------------------------------------------------
            # SAFE DIRECTION
            # ------------------------------------------------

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
        # VALID CAMERA-ZONE PEOPLE
        # ====================================================

        valid_people = [

            person

            for person
            in analyzed_people

            if (

                person[
                    "current_zone"
                ]

                in

                VALID_ZONES
            )
        ]


        # ====================================================
        # SELECT DASHBOARD PERSON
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
        # GLOBAL CROWD-AWARE NAVIGATION
        # ====================================================

        person_analysis_ms = (time.perf_counter() - person_analysis_start) * 1000
        navigation_start = time.perf_counter()
        navigation_data = None


        if selected_person is not None:


            current_zone = (

                selected_person[
                    "current_zone"
                ]
            )


            # Camera zone -> configured map node.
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
        # PERFORMANCE
        # ====================================================

        navigation_ms = (time.perf_counter() - navigation_start) * 1000
        processing_time = (

            time.perf_counter()

            -

            frame_start
        )


        fps = (

            1.0
            /
            processing_time

            if processing_time > 0

            else

            0.0
        )


        latency_ms = (

            processing_time
            *
            1000.0
        )


        print(
            "\n[Detailed Performance]\n"
            f"Pipeline Lock : {lock_ms:.1f} ms\n"
            f"RT-DETR       : {detection_ms:.1f} ms\n"
            f"DeepSORT      : {tracking_ms:.1f} ms\n"
            f"Trajectory    : {trajectory_ms:.1f} ms\n"
            f"Zone Risk     : {risk_ms:.1f} ms\n"
            f"Person Risk   : {person_analysis_ms:.1f} ms\n"
            f"Navigation    : {navigation_ms:.1f} ms\n"
            f"Total Latency : {latency_ms:.1f} ms\n"
            f"FPS           : {fps:.2f}\n"
        )

        # ====================================================
        # DASHBOARD ZONE DATA
        # ====================================================

        live_zones = {}


        for zone_name in VALID_ZONES:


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

                    zone_counts.get(

                        zone_name,

                        0
                    ),


                "risk":

                    risk_info.get(

                        "risk",

                        "UNKNOWN"
                    ),


                "occupancy":

                    risk_info.get(

                        "occupancy_ratio",

                        0.0
                    ),

                "average_speed": risk_info.get("average_speed"),
                "speed_threshold": risk_info.get("speed_threshold"),
                "occupancy_risk": risk_info.get("occupancy_risk", "UNKNOWN"),
                "congestion_risk": risk_info.get("congestion_risk", "UNKNOWN")
            }


        # ====================================================
        # PEOPLE JSON
        # ====================================================

        people_json = [

            person_to_json(
                person
            )

            for person
            in valid_people
        ]


        person_json = (

            person_to_json(
                selected_person
            )
        )


        # ====================================================
        # UPDATE DASHBOARD STATE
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


            dashboard_state[
                "input_mode"
            ] = source_mode


        # ====================================================
        # RETURN DATA FOR DRAWING
        # ====================================================

        return {

            "analyzed_people":
                analyzed_people,

            "zone_counts":
                zone_counts,

            "zone_risks":
                zone_risks,

            "selected_person":
                selected_person
        }


# ============================================================
# DRAW ANALYTICS OVERLAY
# ============================================================

def draw_analytics_overlay(
    frame,
    zone_manager,
    people,
    zone_counts,
    zone_risks,
    selected_track_id
):


    # ========================================================
    # DRAW CAMERA ZONES
    # ========================================================

    for (

        zone_name,

        (
            x1,
            y1,
            x2,
            y2
        )

    ) in zone_manager.zones.items():


        risk = (

            zone_risks.get(

                zone_name,

                {}
            )

            .get(

                "risk",

                "LOW"
            )
        )


        count = (

            zone_counts.get(

                zone_name,

                0
            )
        )


        if risk == "LOW":

            zone_color = (

                80,
                220,
                150
            )


        elif risk == "MEDIUM":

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

            (
                x1,
                y1
            ),

            (
                x2,
                y2
            ),

            zone_color,

            2
        )


        cv2.putText(

            frame,

            (
                f"{zone_name}: "
                f"{count} | "
                f"{risk}"
            ),

            (
                x1 + 8,
                25
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            zone_color,

            2
        )


    # ========================================================
    # DRAW TRACKED PEOPLE
    # ========================================================

    for person in people:


        track_id = (

            person[
                "track_id"
            ]
        )


        (
            left,
            top,
            right,
            bottom

        ) = (

            person[
                "bbox"
            ]
        )


        zone_anchor = (

            person.get(
                "zone_anchor",
                person[
                    "center"
                ]
            )
        )


        if (

            selected_track_id
            is not None

            and

            str(
                track_id
            )

            ==

            str(
                selected_track_id
            )
        ):

            box_color = (

                255,
                180,
                0
            )

            thickness = 3


        else:

            box_color = (

                0,
                255,
                0
            )

            thickness = 2


        cv2.rectangle(

            frame,

            (
                int(left),
                int(top)
            ),

            (
                int(right),
                int(bottom)
            ),

            box_color,

            thickness
        )


        cv2.circle(

            frame,

            (
                int(
                    zone_anchor[0]
                ),

                int(
                    zone_anchor[1]
                )
            ),

            4,

            (
                0,
                0,
                255
            ),

            -1
        )


        cv2.putText(

            frame,

            f"ID:{track_id}",

            (
                int(left),

                max(

                    int(top) - 8,

                    20
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.45,

            box_color,

            1
        )


    return frame


# ============================================================
# LIVE CAMERA SERVICE
# ============================================================

class LiveCameraService:

    """
    CrowdSense live camera architecture:

    Camera Capture Thread
            |
            v
       Latest Frame

    AI Thread
            |
            v
    RT-DETR + DeepSORT
            |
            v
    Latest Analytics

    Browser Stream
            |
            v
    Latest Frame + Latest Analytics

    This prevents slow CPU inference from forcing the webcam
    preview to update only at AI inference FPS.
    """


    def __init__(
        self,
        camera_index=0,
        width=640,
        height=480
    ):


        self.camera_index = (

            camera_index
        )


        self.width = width

        self.height = height


        self.cap = None


        self.running = False

        self.started = False


        self.raw_frame = None


        self.frame_id = 0

        self.last_ai_frame_id = -1


        self.zone_manager = None


        self.frame_lock = (

            threading.Lock()
        )


        self.start_lock = (

            threading.Lock()
        )


        self.capture_thread = None

        self.ai_thread = None


    # ========================================================
    # START CAMERA SERVICE
    # ========================================================

    def start(self):


        with self.start_lock:


            if self.started:

                return


            print(

                "[CrowdSense] Starting "
                "live camera service..."
            )


            # ------------------------------------------------
            # TRY WINDOWS DIRECTSHOW
            # ------------------------------------------------

            self.cap = (

                cv2.VideoCapture(

                    self.camera_index,

                    cv2.CAP_DSHOW
                )
            )


            # ------------------------------------------------
            # FALLBACK TO DEFAULT OPENCV BACKEND
            # ------------------------------------------------

            if not self.cap.isOpened():


                print(

                    "[CrowdSense] DirectShow failed. "
                    "Trying default camera backend..."
                )


                self.cap.release()


                self.cap = (

                    cv2.VideoCapture(

                        self.camera_index
                    )
                )


            # ------------------------------------------------
            # CAMERA OPEN FAILED
            # ------------------------------------------------

            if not self.cap.isOpened():


                raise RuntimeError(

                    f"Could not open camera "
                    f"index {self.camera_index}"
                )


            # ------------------------------------------------
            # CAMERA SETTINGS
            # ------------------------------------------------

            self.cap.set(

                cv2.CAP_PROP_FRAME_WIDTH,

                self.width
            )


            self.cap.set(

                cv2.CAP_PROP_FRAME_HEIGHT,

                self.height
            )


            self.cap.set(

                cv2.CAP_PROP_BUFFERSIZE,

                1
            )


            # ------------------------------------------------
            # READ FIRST FRAME
            # ------------------------------------------------

            success, frame = (

                self.cap.read()
            )


            if not success:


                self.cap.release()

                self.cap = None


                raise RuntimeError(

                    "Camera opened but the first "
                    "frame could not be read."
                )


            frame_height, frame_width = (

                frame.shape[:2]
            )


            # ------------------------------------------------
            # CAMERA ZONES
            # ------------------------------------------------

            self.zone_manager = (

                ZoneManager(

                    frame_width,

                    frame_height
                )
            )


            # ------------------------------------------------
            # STORE INITIAL FRAME
            # ------------------------------------------------

            with self.frame_lock:


                self.raw_frame = (

                    frame.copy()
                )


                self.frame_id = 1


                self.last_ai_frame_id = -1


            # ------------------------------------------------
            # START BACKGROUND THREADS
            # ------------------------------------------------

            self.running = True

            self.started = True


            self.capture_thread = (

                threading.Thread(

                    target=
                        self._capture_loop,

                    daemon=
                        True
                )
            )


            self.ai_thread = (

                threading.Thread(

                    target=
                        self._ai_loop,

                    daemon=
                        True
                )
            )


            self.capture_thread.start()

            self.ai_thread.start()


            print(

                "[CrowdSense] Camera service ready: "
                f"{frame_width}x{frame_height}"
            )


    # ========================================================
    # CAMERA CAPTURE LOOP
    # ========================================================

    def _capture_loop(self):


        while self.running:


            success, frame = (

                self.cap.read()
            )


            if not success:


                time.sleep(
                    0.01
                )


                continue


            # Always replace old frame with newest frame.
            with self.frame_lock:


                self.raw_frame = frame


                self.frame_id += 1


    # ========================================================
    # GET LATEST RAW CAMERA FRAME
    # ========================================================

    def get_latest_frame(self):


        with self.frame_lock:


            if self.raw_frame is None:


                return (

                    None,

                    self.frame_id
                )


            return (

                self.raw_frame.copy(),

                self.frame_id
            )


    # ========================================================
    # AI LOOP
    # ========================================================

    def _ai_loop(self):


        print(

            "[CrowdSense] AI worker started."
        )


        while self.running:


            frame, current_frame_id = (

                self.get_latest_frame()
            )


            if frame is None:


                time.sleep(
                    0.01
                )


                continue


            # Avoid running RT-DETR twice on exactly
            # the same captured webcam frame.
            if (

                current_frame_id

                ==

                self.last_ai_frame_id
            ):


                time.sleep(
                    0.005
                )


                continue


            self.last_ai_frame_id = (

                current_frame_id
            )


            try:


                # =============================================
                # COMPLETE CROWDSENSE PIPELINE
                # =============================================

                result = (

                    analyze_frame(

                        frame,

                        self.zone_manager,

                        "CAMERA",
                        frame_timestamp=time.perf_counter()
                    )
                )


                # =============================================
                # SELECTED TRACK FOR CAMERA OVERLAY
                # =============================================

                selected_track_id = None


                selected_person = (

                    result[
                        "selected_person"
                    ]
                )


                if selected_person is not None:


                    selected_track_id = str(

                        selected_person[
                            "track_id"
                        ]
                    )


                # =============================================
                # UPDATE LIGHTWEIGHT OVERLAY STATE
                # =============================================

                with analytics_lock:


                    latest_analytics[
                        "people"
                    ] = [

                        {

                            "track_id":

                                person[
                                    "track_id"
                                ],


                            "bbox":

                                person[
                                    "bbox"
                                ],


                            "center":

                                person[
                                    "center"
                                ],


                            "zone_anchor":

                                person[
                                    "zone_anchor"
                                ]
                        }

                        for person

                        in result[
                            "analyzed_people"
                        ]
                    ]


                    latest_analytics[
                        "zones"
                    ] = {


                        zone_name: {

                            "count":

                                result[
                                    "zone_counts"
                                ].get(

                                    zone_name,

                                    0
                                ),


                            "risk":

                                result[
                                    "zone_risks"
                                ].get(

                                    zone_name,

                                    {}
                                ).get(

                                    "risk",

                                    "UNKNOWN"
                                )
                        }


                        for zone_name

                        in VALID_ZONES
                    }


                    latest_analytics[
                        "selected_track_id"
                    ] = selected_track_id


            except Exception as error:


                print(

                    "[CrowdSense] "
                    "AI worker error:"
                )


                print(
                    error
                )


                time.sleep(
                    0.1
                )


    # ========================================================
    # DRAW LATEST CAMERA ANALYTICS
    # ========================================================

    def draw_latest_overlay(
        self,
        frame
    ):


        if self.zone_manager is None:

            return frame


        with analytics_lock:


            people = [

                person.copy()

                for person

                in latest_analytics[
                    "people"
                ]
            ]


            zones = {

                name:
                    data.copy()

                for name, data

                in latest_analytics[
                    "zones"
                ].items()
            }


            selected_track_id = (

                latest_analytics[
                    "selected_track_id"
                ]
            )


        # Convert lightweight state back into the
        # common overlay format.
        zone_counts = {


            zone_name:

                zones.get(

                    zone_name,

                    {}
                ).get(

                    "count",

                    0
                )


            for zone_name

            in VALID_ZONES
        }


        zone_risks = {


            zone_name: {

                "risk":

                    zones.get(

                        zone_name,

                        {}
                    ).get(

                        "risk",

                        "LOW"
                    )
            }


            for zone_name

            in VALID_ZONES
        }


        return (

            draw_analytics_overlay(

                frame,

                self.zone_manager,

                people,

                zone_counts,

                zone_risks,

                selected_track_id
            )
        )


    # ========================================================
    # STOP CAMERA SERVICE
    # ========================================================

    def stop(self):


        with self.start_lock:


            # Already stopped.
            if (

                not self.started

                and

                self.cap is None
            ):

                return


            self.running = False


            # Releasing the capture helps unblock
            # cap.read() on Windows camera drivers.
            if self.cap is not None:


                self.cap.release()


            current_thread = (

                threading.current_thread()
            )


            if (

                self.capture_thread
                is not None

                and

                self.capture_thread
                is not current_thread
            ):


                self.capture_thread.join(

                    timeout=3.0
                )


            if (

                self.ai_thread
                is not None

                and

                self.ai_thread
                is not current_thread
            ):


                # CPU RT-DETR may currently be finishing
                # one inference cycle.
                self.ai_thread.join(

                    timeout=5.0
                )


            with self.frame_lock:


                self.raw_frame = None


                self.frame_id = 0


                self.last_ai_frame_id = -1


            self.cap = None


            self.capture_thread = None


            self.ai_thread = None


            self.zone_manager = None


            self.started = False


            print(

                "[CrowdSense] "
                "Live camera service stopped."
            )


# ============================================================
# GLOBAL LIVE CAMERA INSTANCE
# ============================================================

live_camera = (

    LiveCameraService(

        camera_index=
            CAMERA_INDEX,

        width=
            CAMERA_WIDTH,

        height=
            CAMERA_HEIGHT
    )
)


# ============================================================
# LIVE CAMERA MJPEG GENERATOR
# ============================================================

def generate_live_camera_frames(
    expected_version
):


    live_camera.start()


    try:


        while (

            source_is_current(

                "CAMERA",

                expected_version
            )
        ):


            # ------------------------------------------------
            # GET CURRENT RAW WEBCAM FRAME
            # ------------------------------------------------

            frame, _ = (

                live_camera
                .get_latest_frame()
            )


            if frame is None:


                time.sleep(
                    0.01
                )


                continue


            # ------------------------------------------------
            # DRAW MOST RECENT AVAILABLE AI RESULTS
            # ------------------------------------------------

            display_frame = (

                live_camera
                .draw_latest_overlay(
                    frame
                )
            )


            # ------------------------------------------------
            # JPEG ENCODE
            # ------------------------------------------------

            success, buffer = (

                cv2.imencode(

                    ".jpg",

                    display_frame,

                    [

                        cv2.IMWRITE_JPEG_QUALITY,

                        75
                    ]
                )
            )


            if not success:

                continue


            # ------------------------------------------------
            # MJPEG RESPONSE
            # ------------------------------------------------

            yield (

                b"--frame\r\n"

                b"Content-Type: "
                b"image/jpeg\r\n\r\n"

                +

                buffer.tobytes()

                +

                b"\r\n"
            )


            # Browser-preview target ~20 FPS.
            # AI processing remains independently CPU-limited.
            time.sleep(
                0.05
            )


    except GeneratorExit:

        return


# ============================================================
# RECORDED VIDEO GENERATOR
# ============================================================

# ============================================================
# RECORDED VIDEO GENERATOR
# ============================================================

def generate_recorded_video_frames(
    video_path,
    expected_version
):

    print(
        "[CrowdSense] Opening uploaded video:"
    )

    print(
        video_path
    )


    # ========================================================
    # OPEN VIDEO
    # ========================================================

    cap = cv2.VideoCapture(
        video_path
    )


    if not cap.isOpened():

        print(
            "[CrowdSense] Could not open video:"
        )

        print(
            video_path
        )

        return


    # ========================================================
    # VIDEO INFORMATION
    # ========================================================

    source_fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if (
        source_fps is None
        or
        source_fps <= 0
    ):

        source_fps = 25.0


    print(
        "[CrowdSense] Video source FPS:",
        round(
            source_fps,
            2
        )
    )


    zone_manager = None


    try:

        while source_is_current(
            "VIDEO",
            expected_version
        ):


            # =================================================
            # READ VIDEO FRAME
            # =================================================

            success, frame = (
                cap.read()
            )


            # =================================================
            # VIDEO FINISHED
            # =================================================

            if not success:


                # Check source again before restarting.
                if not source_is_current(
                    "VIDEO",
                    expected_version
                ):

                    break


                print(
                    "[CrowdSense] Video ended. "
                    "Restarting from beginning..."
                )


                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )


                # New video loop = fresh tracking session.
                reset_processing_session()


                zone_manager = None


                continue


            # =================================================
            # INITIALIZE CAMERA-STYLE ZONES
            # FOR THIS VIDEO RESOLUTION
            # =================================================

            if zone_manager is None:


                frame_height, frame_width = (
                    frame.shape[:2]
                )


                zone_manager = ZoneManager(
                    frame_width,
                    frame_height
                )


                print(
                    "[CrowdSense] Video analytics "
                    f"resolution: "
                    f"{frame_width}x{frame_height}"
                )


            # =================================================
            # CHECK THAT THIS VIDEO IS STILL CURRENT
            # =================================================

            if not source_is_current(
                "VIDEO",
                expected_version
            ):

                break


            # =================================================
            # COMPLETE CROWDSENSE PIPELINE
            # =================================================

            try:


               result = analyze_frame(
    frame,
    zone_manager,
    "VIDEO",
    frame_timestamp=(
        (cap.get(cv2.CAP_PROP_POS_FRAMES) - 1)
        / source_fps
    )
)


            except Exception as error:


                print(
                    "[CrowdSense] "
                    "Video AI processing error:"
                )


                print(
                    error
                )


                time.sleep(
                    0.05
                )


                continue


            # =================================================
            # SOURCE MAY HAVE CHANGED DURING SLOW INFERENCE
            # =================================================

            if not source_is_current(
                "VIDEO",
                expected_version
            ):

                break


            # =================================================
            # SELECTED TRACK FOR DRAWING
            # =================================================

            selected_track_id = None


            selected_person = (
                result[
                    "selected_person"
                ]
            )


            if selected_person is not None:


                selected_track_id = str(
                    selected_person[
                        "track_id"
                    ]
                )


            # =================================================
            # DRAW ANALYTICS
            # =================================================

            display_frame = (
                draw_analytics_overlay(
                    frame,
                    zone_manager,
                    result[
                        "analyzed_people"
                    ],
                    result[
                        "zone_counts"
                    ],
                    result[
                        "zone_risks"
                    ],
                    selected_track_id
                )
            )


            # =================================================
            # JPEG ENCODE
            # =================================================

            success, buffer = (
                cv2.imencode(
                    ".jpg",
                    display_frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        80
                    ]
                )
            )


            if not success:

                continue


            # =================================================
            # MJPEG FRAME
            # =================================================

            yield (
                b"--frame\r\n"
                b"Content-Type: "
                b"image/jpeg\r\n\r\n"
                +
                buffer.tobytes()
                +
                b"\r\n"
            )


            # No artificial source-FPS delay here.
            #
            # RT-DETR + DeepSORT on CPU is already the
            # limiting stage. Sleeping according to the
            # original video FPS would unnecessarily make
            # the analytics pipeline slower.


    except GeneratorExit:

        return


    finally:


        cap.release()


        print(
            "[CrowdSense] "
            "Recorded video stream closed."
        )


# ============================================================
# MAIN RUNTIME FRAME GENERATOR
# ============================================================

def generate_frames():

    """
    Every new /video_feed request takes a snapshot of the
    currently selected source.

    The source version allows an old MJPEG generator to stop
    automatically after Camera <-> Video switching.
    """


    snapshot = (
        get_input_snapshot()
    )


    mode = (
        snapshot[
            "mode"
        ]
    )


    version = (
        snapshot[
            "version"
        ]
    )


    # ========================================================
    # LIVE CAMERA
    # ========================================================

    if mode == "CAMERA":


        yield from (
            generate_live_camera_frames(
                version
            )
        )


        return


    # ========================================================
    # UPLOADED VIDEO
    # ========================================================

    if mode == "VIDEO":


        video_path = (
            snapshot[
                "video_path"
            ]
        )


        if not video_path:


            print(
                "[CrowdSense] VIDEO mode selected "
                "but no video has been uploaded."
            )


            return


        if not os.path.isfile(
            video_path
        ):


            print(
                "[CrowdSense] Uploaded video "
                "does not exist:"
            )


            print(
                video_path
            )


            return


        yield from (
            generate_recorded_video_frames(
                video_path,
                version
            )
        )


        return


    # ========================================================
    # INVALID MODE
    # ========================================================

    print(
        "[CrowdSense] Unknown input mode:",
        mode
    )


# ============================================================
# SWITCH TO CAMERA
# ============================================================

def switch_to_camera():

    """
    Switch CrowdSense to the laptop/web camera.

    Important:
    set_input_source() increments source version so any
    existing video stream knows that it should stop.
    """


    print()

    print(
        "[CrowdSense] Switching input -> CAMERA"
    )


    # ========================================================
    # STOP ANY STALE CAMERA INSTANCE FIRST
    # ========================================================

    # This also makes CAMERA -> CAMERA clicks deterministic.
    live_camera.stop()


    # ========================================================
    # INVALIDATE OLD VIDEO SOURCE
    # ========================================================

    new_version = (
        set_input_source(
            "CAMERA"
        )
    )


    # ========================================================
    # RESET AI SESSION
    # ========================================================

    reset_processing_session()


    # ========================================================
    # OPEN PHYSICAL CAMERA NOW
    # ========================================================

    # Start the webcam before the API reports success.
    # This prevents the browser from remaining on the last
    # uploaded-video frame while a new MJPEG request starts.
    live_camera.start()


    with state_lock:


        dashboard_state[
            "input_mode"
        ] = "CAMERA"


        dashboard_state[
            "input_name"
        ] = "Live Camera"


    print(
        "[CrowdSense] Camera mode ready."
    )


    return new_version


# ============================================================
# SWITCH TO VIDEO
# ============================================================

def switch_to_video(
    video_path,
    video_name
):

    """
    Switch from webcam to an uploaded prerecorded video.
    """


    print()

    print(
        "[CrowdSense] Switching input -> VIDEO"
    )


    # ========================================================
    # INVALIDATE CAMERA GENERATOR FIRST
    # ========================================================

    new_version = (
        set_input_source(
            "VIDEO",
            video_path=
                video_path,
            video_name=
                video_name
        )
    )


    # ========================================================
    # STOP PHYSICAL WEBCAM
    # ========================================================

    live_camera.stop()


    # ========================================================
    # RESET TRACKING / TRAJECTORY / ROUTING
    # ========================================================

    reset_processing_session()


    with state_lock:


        dashboard_state[
            "input_mode"
        ] = "VIDEO"


        dashboard_state[
            "input_name"
        ] = video_name


    print(
        "[CrowdSense] Video mode ready:"
    )


    print(
        video_name
    )


    return new_version


# ============================================================
# FLASK ROUTES
# ============================================================


# ============================================================
# DASHBOARD HOME
# ============================================================

@app.route("/")
def home():


    return render_template(
        "index.html"
    )


# ============================================================
# MJPEG VIDEO FEED
# ============================================================

@app.route("/video_feed")
def video_feed():


    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        ),
        headers={
            "Cache-Control":
                "no-cache, no-store, "
                "must-revalidate",

            "Pragma":
                "no-cache",

            "Expires":
                "0"
        }
    )


# ============================================================
# DASHBOARD STATUS
# ============================================================

@app.route("/api/status")
def api_status():


    with state_lock:


        # Copy top-level dictionary before jsonify.
        response_data = (
            dashboard_state.copy()
        )


    # Source information comes from runtime source state.
    snapshot = (
        get_input_snapshot()
    )


    response_data[
        "input_mode"
    ] = snapshot[
        "mode"
    ]


    response_data[
        "input_name"
    ] = (

        snapshot[
            "video_name"
        ]

        if snapshot[
            "mode"
        ] == "VIDEO"

        else

        "Live Camera"
    )


    return jsonify(
        response_data
    )


# ============================================================
# SELECT PERSON
# ============================================================

@app.route(
    "/api/select_person",
    methods=[
        "POST"
    ]
)
def select_person():


    data = (
        request.get_json(
            silent=True
        )
        or
        {}
    )


    requested = str(
        data.get(
            "track_id",
            "AUTO"
        )
    )


    if (
        requested.upper()
        ==
        "AUTO"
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
# SET INPUT SOURCE API
# ============================================================

@app.route(
    "/api/set_input",
    methods=[
        "POST"
    ]
)
def api_set_input():

    """
    Currently this endpoint is primarily used by the
    Live Camera button.

    POST:
        {
            "mode": "CAMERA"
        }

    VIDEO selection is performed through /api/upload_video
    because the server needs the uploaded file first.
    """


    data = (
        request.get_json(
            silent=True
        )
        or
        {}
    )


    requested_mode = str(
        data.get(
            "mode",
            ""
        )
    ).upper().strip()


    # ========================================================
    # CAMERA
    # ========================================================

    if requested_mode == "CAMERA":


        try:


            version = (
                switch_to_camera()
            )


            return jsonify({

                "success":
                    True,

                "mode":
                    "CAMERA",

                "input_name":
                    "Live Camera",

                "version":
                    version
            })


        except Exception as error:


            print(
                "[CrowdSense] "
                "Camera switch error:"
            )


            print(
                error
            )


            return jsonify({

                "success":
                    False,

                "error":
                    str(
                        error
                    )
            }), 500


    # ========================================================
    # VIDEO WITHOUT UPLOAD
    # ========================================================

    if requested_mode == "VIDEO":


        snapshot = (
            get_input_snapshot()
        )


        existing_video_path = (
            snapshot[
                "video_path"
            ]
        )


        existing_video_name = (
            snapshot[
                "video_name"
            ]
        )


        if (
            not existing_video_path
            or
            not os.path.isfile(
                existing_video_path
            )
        ):


            return jsonify({

                "success":
                    False,

                "error":
                    (
                        "No uploaded video is available. "
                        "Please upload a video first."
                    )
            }), 400


        try:


            version = (
                switch_to_video(
                    existing_video_path,
                    existing_video_name
                )
            )


            return jsonify({

                "success":
                    True,

                "mode":
                    "VIDEO",

                "input_name":
                    existing_video_name,

                "version":
                    version
            })


        except Exception as error:


            print(
                "[CrowdSense] "
                "Video switch error:"
            )


            print(
                error
            )


            return jsonify({

                "success":
                    False,

                "error":
                    str(
                        error
                    )
            }), 500


    # ========================================================
    # INVALID MODE
    # ========================================================

    return jsonify({

        "success":
            False,

        "error":
            (
                "Invalid input mode. "
                "Use CAMERA or VIDEO."
            )
    }), 400


# ============================================================
# UPLOAD VIDEO API
# ============================================================

@app.route(
    "/api/upload_video",
    methods=[
        "POST"
    ]
)
def api_upload_video():

    """
    Accept a prerecorded crowd video and immediately make it
    the active CrowdSense input source.

    Expected multipart field:
        video
    """


    # ========================================================
    # FILE FIELD EXISTS?
    # ========================================================

    if "video" not in request.files:


        return jsonify({

            "success":
                False,

            "error":
                "No video file was provided."
        }), 400


    uploaded_file = (
        request.files[
            "video"
        ]
    )


    # ========================================================
    # FILENAME EXISTS?
    # ========================================================

    if (
        uploaded_file is None
        or
        uploaded_file.filename == ""
    ):


        return jsonify({

            "success":
                False,

            "error":
                "No video file was selected."
        }), 400


    original_filename = (
        uploaded_file.filename
    )


    # ========================================================
    # EXTENSION VALIDATION
    # ========================================================

    if not allowed_video_file(
        original_filename
    ):


        return jsonify({

            "success":
                False,

            "error":
                (
                    "Unsupported video format. "
                    "Use MP4, AVI, MOV, MKV or M4V."
                )
        }), 400


    # ========================================================
    # SAFE FILENAME
    # ========================================================

    safe_name = (
        secure_filename(
            original_filename
        )
    )


    if not safe_name:


        return jsonify({

            "success":
                False,

            "error":
                "Invalid video filename."
        }), 400


    # ========================================================
    # UNIQUE STORED FILENAME
    # ========================================================

    filename_root, extension = (
        os.path.splitext(
            safe_name
        )
    )


    timestamp = str(
        int(
            time.time()
            *
            1000
        )
    )


    stored_filename = (

        f"{filename_root}_"
        f"{timestamp}"
        f"{extension.lower()}"
    )


    stored_path = (
        os.path.join(
            UPLOAD_DIR,
            stored_filename
        )
    )


    # ========================================================
    # SAVE VIDEO
    # ========================================================

    try:


        uploaded_file.save(
            stored_path
        )


    except Exception as error:


        print(
            "[CrowdSense] "
            "Video upload save error:"
        )


        print(
            error
        )


        return jsonify({

            "success":
                False,

            "error":
                (
                    "The video could not be saved."
                )
        }), 500


    # ========================================================
    # BASIC OPENCV VALIDATION
    # ========================================================

    validation_cap = (
        cv2.VideoCapture(
            stored_path
        )
    )


    valid_video = (
        validation_cap.isOpened()
    )


    if valid_video:


        success, _ = (
            validation_cap.read()
        )


        valid_video = (
            bool(
                success
            )
        )


    validation_cap.release()


    if not valid_video:


        try:


            os.remove(
                stored_path
            )


        except OSError:

            pass


        return jsonify({

            "success":
                False,

            "error":
                (
                    "The selected file could not "
                    "be decoded as a video."
                )
        }), 400


    # ========================================================
    # SWITCH CROWDSENSE TO UPLOADED VIDEO
    # ========================================================

    try:


        version = (
            switch_to_video(
                stored_path,
                original_filename
            )
        )


    except Exception as error:


        print(
            "[CrowdSense] "
            "Could not activate uploaded video:"
        )


        print(
            error
        )


        return jsonify({

            "success":
                False,

            "error":
                str(
                    error
                )
        }), 500


    # ========================================================
    # SUCCESS
    # ========================================================

    return jsonify({

        "success":
            True,

        "mode":
            "VIDEO",

        "input_name":
            original_filename,

        "stored_name":
            stored_filename,

        "version":
            version
    })


# ============================================================
# OPTIONAL CURRENT INPUT INFO
# ============================================================

@app.route("/api/input")
def api_input():


    snapshot = (
        get_input_snapshot()
    )


    return jsonify({

        "mode":
            snapshot[
                "mode"
            ],

        "input_name":
            (
                snapshot[
                    "video_name"
                ]

                if snapshot[
                    "mode"
                ] == "VIDEO"

                else

                "Live Camera"
            ),

        "has_video":
            bool(
                snapshot[
                    "video_path"
                ]
            ),

        "version":
            snapshot[
                "version"
            ]
    })


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":


    print()

    print(
        "=============================================="
    )

    print(
        " CrowdSense"
    )

    print(
        " Real-Time Crowd Monitoring"
    )

    print(
        " and Risk-Aware Navigation"
    )

    print(
        "=============================================="
    )


    snapshot = (
        get_input_snapshot()
    )


    print(
        f"Initial Input     : "
        f"{snapshot['mode']}"
    )


    print(
        f"Camera Index      : "
        f"{CAMERA_INDEX}"
    )


    print(
        f"Camera Request    : "
        f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}"
    )


    print(
        f"RT-DETR Image     : "
        f"{IMAGE_SIZE}"
    )


    print(
        "Architecture      : "
        "Async Capture + Async AI + Live Preview"
    )


    print(
        "Input Switching   : "
        "Camera + Uploaded Video"
    )


    print(
        f"Upload Directory  : "
        f"{UPLOAD_DIR}"
    )


    print(
        "Dashboard         : "
        "http://127.0.0.1:5000"
    )


    print(
        "=============================================="
    )

    print()


    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        threaded=True,
        use_reloader=False
    )