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
# INPUT CONFIGURATION
# ============================================================

INPUT_MODE = "CAMERA"

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "data",
    "crowd.mp4"
)

CAMERA_INDEX = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

IMAGE_SIZE = 320

GOAL_NODE = "Exit"

VALID_ZONES = [
    "Zone A",
    "Zone B",
    "Zone C"
]


# ============================================================
# COMPONENTS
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
        "Zone B": 2,
        "Zone C": 8
    }
)

person_risk_manager = PersonRiskManager()

safe_direction_manager = SafeDirectionManager()

zone_transition_manager = ZoneTransitionManager()


# ============================================================
# NAVIGATION
# ============================================================

map_config = MapConfig()

navigator = CrowdAwareAStar(
    graph=map_config.graph,
    coordinates=map_config.coordinates,
    risk_weight=1.0
)

route_managers = {}


# ============================================================
# DASHBOARD STATE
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

    "latency_ms": 0.0,

    "input_mode": INPUT_MODE
}


# ============================================================
# SHARED LIVE ANALYTICS OVERLAY
# ============================================================

analytics_lock = threading.Lock()

latest_analytics = {

    "people": [],

    "zones": {},

    "selected_track_id": None,

    "frame_width": None,

    "frame_height": None
}


# ============================================================
# ROUTE MANAGER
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
# PERSON SELECTION
# ============================================================

def select_dashboard_person(
    valid_people,
    requested_track_id
):

    if requested_track_id != "AUTO":

        for person in valid_people:

            if (
                str(person["track_id"])
                ==
                str(requested_track_id)
            ):
                return person

        return None


    for person in valid_people:

        if (
            person["person_risk"]
            == "HIGH"
        ):
            return person


    if valid_people:
        return valid_people[0]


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
            person["track_id"],

        "current_zone":
            person["current_zone"],

        "direction":
            person["direction"],

        "target_zone":
            person["target_zone"],

        "risk":
            person["person_risk"],

        "safe_direction":
            person["safe_direction"],

        "safe_zone":
            person["safe_zone"]
    }


# ============================================================
# RESET
# ============================================================

def reset_processing_session():

    global trajectory_manager
    global zone_transition_manager


    tracker.reset()

    trajectory_manager = (
        TrajectoryManager()
    )

    zone_transition_manager = (
        ZoneTransitionManager()
    )

    route_managers.clear()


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


    with state_lock:

        dashboard_state[
            "tracked_people"
        ] = []

        dashboard_state[
            "selected_person"
        ] = None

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
# LIVE CAMERA SERVICE
# ============================================================

class LiveCameraService:
    """
    Three-part live architecture:

    1. Camera thread:
       continuously captures newest frame.

    2. AI thread:
       processes latest available frame using RT-DETR,
       DeepSORT, risk and navigation.

    3. Browser stream:
       independently streams current webcam image and
       draws the latest AI metadata.

    Result:
    slow AI does not freeze the webcam preview.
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

        self.raw_frame = None

        self.frame_id = 0

        self.last_ai_frame_id = -1

        self.frame_lock = (
            threading.Lock()
        )

        self.capture_thread = None

        self.ai_thread = None

        self.zone_manager = None

        self.started = False

        self.start_lock = (
            threading.Lock()
        )


    # ========================================================
    # START SERVICE
    # ========================================================

    def start(self):

        with self.start_lock:

            if self.started:
                return


            print(
                "[CrowdSense] Starting "
                "live camera service..."
            )


            self.cap = cv2.VideoCapture(
                self.camera_index,
                cv2.CAP_DSHOW
            )


            if not self.cap.isOpened():

                print(
                    "[CrowdSense] DirectShow failed. "
                    "Trying default camera backend..."
                )

                self.cap.release()

                self.cap = cv2.VideoCapture(
                    self.camera_index
                )


            if not self.cap.isOpened():

                raise RuntimeError(
                    f"Could not open camera "
                    f"index {self.camera_index}"
                )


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


            success, frame = (
                self.cap.read()
            )


            if not success:

                self.cap.release()

                raise RuntimeError(
                    "Camera opened but first "
                    "frame could not be read."
                )


            frame_height, frame_width = (
                frame.shape[:2]
            )


            self.zone_manager = (
                ZoneManager(
                    frame_width,
                    frame_height
                )
            )


            with self.frame_lock:

                self.raw_frame = (
                    frame.copy()
                )

                self.frame_id = 1


            with analytics_lock:

                latest_analytics[
                    "frame_width"
                ] = frame_width

                latest_analytics[
                    "frame_height"
                ] = frame_height


            self.running = True

            self.started = True


            self.capture_thread = (
                threading.Thread(
                    target=self._capture_loop,
                    daemon=True
                )
            )


            self.ai_thread = (
                threading.Thread(
                    target=self._ai_loop,
                    daemon=True
                )
            )


            self.capture_thread.start()

            self.ai_thread.start()


            print(
                "[CrowdSense] Camera service ready:"
            )

            print(
                f"  Resolution : "
                f"{frame_width}x{frame_height}"
            )

            print(
                "  Capture    : Background Thread"
            )

            print(
                "  AI         : Background Thread"
            )

            print(
                "  Preview    : Independent Stream"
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


            with self.frame_lock:

                self.raw_frame = frame

                self.frame_id += 1


    # ========================================================
    # GET CURRENT RAW FRAME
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
    # AI PROCESSING LOOP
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


            # Don't repeatedly process exactly the
            # same captured camera frame.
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

                self._process_ai_frame(
                    frame
                )

            except Exception as error:

                print(
                    "[CrowdSense] AI worker error:"
                )

                print(
                    error
                )

                time.sleep(
                    0.1
                )


    # ========================================================
    # PROCESS ONE AI FRAME
    # ========================================================

    def _process_ai_frame(
        self,
        frame
    ):

        frame_start = (
            time.perf_counter()
        )


        # ====================================================
        # RT-DETR
        # ====================================================

        detections = (
            detector.detect_for_tracking(
                frame
            )
        )


        # ====================================================
        # DEEPSORT
        # ====================================================

        tracks = tracker.update(
            detections,
            frame
        )


        # ====================================================
        # TRAJECTORIES
        # ====================================================

        person_centers = []

        tracked_people = []


        for track in tracks:

            # tracker.py already filters these,
            # but retaining this safeguard is fine.
            if not track.is_confirmed():
                continue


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
                self.zone_manager.get_zone(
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
        # ZONE COUNTS
        # ====================================================

        zone_counts = (
            self.zone_manager.count_people(
                person_centers
            )
        )


        # ====================================================
        # ZONE RISKS
        # ====================================================

        zone_risks = (
            risk_manager.calculate_all_zones(
                zone_counts
            )
        )


        # ====================================================
        # PERSON-SPECIFIC ANALYSIS
        # ====================================================

        analyzed_people = []


        for person in tracked_people:

            current_zone = (
                person["current_zone"]
            )

            direction = (
                person["direction"]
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
        # SELECT PERSON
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
        # NAVIGATION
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
        # PERFORMANCE
        # ====================================================

        processing_time = (
            time.perf_counter()
            -
            frame_start
        )


        fps = (
            1.0 / processing_time
            if processing_time > 0
            else 0.0
        )


        latency_ms = (
            processing_time
            * 1000.0
        )


        # ====================================================
        # DASHBOARD ZONE DATA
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


        people_json = [

            person_to_json(
                person
            )

            for person in valid_people
        ]


        person_json = (
            person_to_json(
                selected_person
            )
        )


        # ====================================================
        # UPDATE API STATE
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
            ] = "CAMERA"


        # ====================================================
        # UPDATE LIGHTWEIGHT DRAWING DATA
        # ====================================================

        selected_track_id = None


        if selected_person is not None:

            selected_track_id = str(
                selected_person[
                    "track_id"
                ]
            )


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
                        ]
                }

                for person in analyzed_people
            ]


            latest_analytics[
                "zones"
            ] = {

                zone_name: {
                    "count":
                        zone_counts.get(
                            zone_name,
                            0
                        ),

                    "risk":
                        zone_risks.get(
                            zone_name,
                            {}
                        ).get(
                            "risk",
                            "UNKNOWN"
                        )
                }

                for zone_name in VALID_ZONES
            }


            latest_analytics[
                "selected_track_id"
            ] = selected_track_id
                # ========================================================
    # DRAW CURRENT ANALYTICS ON LATEST RAW FRAME
    # ========================================================

    def draw_overlay(
        self,
        frame
    ):

        with analytics_lock:

            people = [
                person.copy()
                for person
                in latest_analytics[
                    "people"
                ]
            ]

            zones = {
                name: data.copy()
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


        # ====================================================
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
        ) in self.zone_manager.zones.items():


            zone_data = zones.get(
                zone_name,
                {}
            )


            risk = zone_data.get(
                "risk",
                "LOW"
            )


            count = zone_data.get(
                "count",
                0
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
                (x1, y1),
                (x2, y2),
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


        # ====================================================
        # DRAW PEOPLE
        # ====================================================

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
            ) = person[
                "bbox"
            ]


            center = (
                person[
                    "center"
                ]
            )


            if (
                selected_track_id
                is not None
                and
                str(track_id)
                ==
                str(selected_track_id)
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
                    int(center[0]),
                    int(center[1])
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


    # ========================================================
    # STOP
    # ========================================================

    def stop(self):

        self.running = False


        if (
            self.capture_thread
            is not None
        ):

            self.capture_thread.join(
                timeout=1.0
            )


        if (
            self.ai_thread
            is not None
        ):

            self.ai_thread.join(
                timeout=1.0
            )


        if self.cap is not None:

            self.cap.release()


        self.started = False


# ============================================================
# GLOBAL LIVE CAMERA INSTANCE
# ============================================================

live_camera = LiveCameraService(
    camera_index=CAMERA_INDEX,
    width=CAMERA_WIDTH,
    height=CAMERA_HEIGHT
)


# ============================================================
# LIVE CAMERA MJPEG GENERATOR
# ============================================================

def generate_live_camera_frames():

    live_camera.start()


    while True:

        frame, _ = (
            live_camera.get_latest_frame()
        )


        if frame is None:

            time.sleep(
                0.01
            )

            continue


        # Draw latest available analytics
        # without waiting for RT-DETR.
        display_frame = (
            live_camera.draw_overlay(
                frame
            )
        )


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


        frame_bytes = (
            buffer.tobytes()
        )


        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            +
            frame_bytes
            +
            b"\r\n"
        )


        # Browser preview target ~20 FPS.
        # Actual webcam/HTTP speed may vary.
        time.sleep(
            0.05
        )


# ============================================================
# RECORDED VIDEO MODE
# ============================================================

def generate_recorded_video_frames():

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )


    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video: "
            f"{VIDEO_PATH}"
        )


    zone_manager = None


    try:

        while True:

            success, frame = (
                cap.read()
            )


            if not success:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )

                reset_processing_session()

                zone_manager = None

                continue


            if zone_manager is None:

                height, width = (
                    frame.shape[:2]
                )

                zone_manager = (
                    ZoneManager(
                        width,
                        height
                    )
                )


            frame_start = (
                time.perf_counter()
            )


            detections = (
                detector.detect_for_tracking(
                    frame
                )
            )


            tracks = tracker.update(
                detections,
                frame
            )


            centers = []

            people = []


            for track in tracks:

                if not track.is_confirmed():
                    continue

                if track.time_since_update > 0:
                    continue


                track_id = track.track_id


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


                center = (
                    trajectory_manager.update(
                        track_id,
                        bbox
                    )
                )


                centers.append(
                    center
                )


                current_zone = (
                    zone_manager.get_zone(
                        center
                    )
                )


                direction = (
                    trajectory_manager.get_direction(
                        track_id
                    )
                )


                people.append({

                    "track_id":
                        track_id,

                    "bbox":
                        bbox,

                    "center":
                        center,

                    "current_zone":
                        current_zone,

                    "direction":
                        direction
                })


            zone_counts = (
                zone_manager.count_people(
                    centers
                )
            )


            zone_risks = (
                risk_manager.calculate_all_zones(
                    zone_counts
                )
            )


            analyzed_people = []


            for person in people:

                risk_info = (
                    person_risk_manager
                    .calculate_person_risk(
                        person[
                            "current_zone"
                        ],
                        person[
                            "direction"
                        ],
                        zone_risks
                    )
                )


                safe_info = (
                    safe_direction_manager
                    .recommend(
                        person[
                            "current_zone"
                        ],
                        person[
                            "direction"
                        ],
                        zone_risks
                    )
                )


                analyzed_people.append({

                    **person,

                    "target_zone":
                        risk_info[
                            "target_zone"
                        ],

                    "person_risk":
                        risk_info[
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


            valid_people = [

                person

                for person
                in analyzed_people

                if (
                    person[
                        "current_zone"
                    ]
                    in VALID_ZONES
                )
            ]


            with state_lock:

                requested = str(
                    dashboard_state.get(
                        "selected_track_id",
                        "AUTO"
                    )
                )


            selected_person = (
                select_dashboard_person(
                    valid_people,
                    requested
                )
            )


            navigation_data = None


            if selected_person is not None:

                start_node = (
                    map_config.get_map_node(
                        selected_person[
                            "current_zone"
                        ]
                    )
                )


                if start_node is not None:

                    manager = (
                        get_route_manager(
                            selected_person[
                                "track_id"
                            ],
                            start_node
                        )
                    )


                    result = (
                        manager.update_route(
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
                            result[
                                "path"
                            ],

                        "cost":
                            result.get(
                                "cost"
                            ),

                        "rerouted":
                            result[
                                "rerouted"
                            ]
                    }


            # =================================================
            # DRAW VIDEO
            # =================================================

            selected_id = None


            if selected_person is not None:

                selected_id = str(
                    selected_person[
                        "track_id"
                    ]
                )


            for person in analyzed_people:

                (
                    left,
                    top,
                    right,
                    bottom
                ) = person[
                    "bbox"
                ]


                if (
                    selected_id is not None
                    and
                    str(
                        person[
                            "track_id"
                        ]
                    )
                    ==
                    selected_id
                ):

                    color = (
                        255,
                        180,
                        0
                    )

                    thickness = 3

                else:

                    color = (
                        0,
                        255,
                        0
                    )

                    thickness = 2


                cv2.rectangle(
                    frame,
                    (
                        left,
                        top
                    ),
                    (
                        right,
                        bottom
                    ),
                    color,
                    thickness
                )


                cv2.circle(
                    frame,
                    person[
                        "center"
                    ],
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
                    (
                        f"ID:"
                        f"{person['track_id']}"
                    ),
                    (
                        left,
                        max(
                            top - 8,
                            20
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1
                )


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
                    zone_risks[
                        zone_name
                    ][
                        "risk"
                    ]
                )


                if risk == "LOW":

                    color = (
                        80,
                        220,
                        150
                    )

                elif risk == "MEDIUM":

                    color = (
                        0,
                        190,
                        255
                    )

                else:

                    color = (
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
                    color,
                    2
                )


                cv2.putText(
                    frame,
                    (
                        f"{zone_name}: "
                        f"{zone_counts[zone_name]} "
                        f"| {risk}"
                    ),
                    (
                        x1 + 8,
                        25
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )


            processing_time = (
                time.perf_counter()
                -
                frame_start
            )


            fps = (
                1.0 / processing_time
                if processing_time > 0
                else 0.0
            )


            live_zones = {}


            for zone_name in VALID_ZONES:

                info = (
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
                        info.get(
                            "risk",
                            "UNKNOWN"
                        ),

                    "occupancy":
                        info.get(
                            "occupancy_ratio",
                            0.0
                        )
                }


            with state_lock:

                dashboard_state[
                    "zones"
                ] = live_zones

                dashboard_state[
                    "tracked_people"
                ] = [

                    person_to_json(
                        person
                    )

                    for person
                    in valid_people
                ]

                dashboard_state[
                    "selected_person"
                ] = person_to_json(
                    selected_person
                )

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
                    processing_time
                    * 1000,
                    1
                )

                dashboard_state[
                    "input_mode"
                ] = "VIDEO"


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


            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                +
                buffer.tobytes()
                +
                b"\r\n"
            )


    finally:

        cap.release()


# ============================================================
# MAIN FRAME GENERATOR
# ============================================================

def generate_frames():

    mode = (
        INPUT_MODE
        .upper()
        .strip()
    )


    if mode == "CAMERA":

        yield from (
            generate_live_camera_frames()
        )


    elif mode == "VIDEO":

        yield from (
            generate_recorded_video_frames()
        )


    else:

        raise ValueError(
            "INPUT_MODE must be "
            "'CAMERA' or 'VIDEO'."
        )


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


@app.route("/api/status")
def api_status():

    with state_lock:

        return jsonify(
            dashboard_state
        )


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

    print(
        f"Input Mode       : {INPUT_MODE}"
    )

    print(
        f"Camera Index     : {CAMERA_INDEX}"
    )

    print(
        f"Camera Request   : "
        f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}"
    )

    print(
        f"RT-DETR Image    : {IMAGE_SIZE}"
    )

    print(
        "Architecture     : "
        "Async Capture + Async AI + Live Preview"
    )

    print(
        "Dashboard        : "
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