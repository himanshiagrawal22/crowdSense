import cv2

from zones import ZoneManager, ZoneTransitionManager
from trajectory import TrajectoryManager
from detector import PersonDetector
from tracker import PersonTracker


VIDEO_PATH = "../data/crowd.mp4"


# Initialize CrowdSense components
detector = PersonDetector(confidence=0.5)
tracker = PersonTracker()
trajectory_manager = TrajectoryManager()


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )


# Get original video dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


# Create camera zones
zone_manager = ZoneManager(
    frame_width,
    frame_height
)

# Track zone changes for each person
zone_transition_manager = ZoneTransitionManager()


while True:

    success, frame = cap.read()

    if not success:
        break

    # --------------------------------
    # STEP 1: RT-DETR Person Detection
    # --------------------------------
    detections = detector.detect_for_tracking(frame)

    # --------------------------------
    # STEP 2: DeepSORT Tracking
    # --------------------------------
    tracks = tracker.update(
        detections,
        frame
    )

    # Store centers of people in current frame
    person_centers = []

    # --------------------------------
    # STEP 3: Trajectory + Direction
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

        # Save center for zone counting
        person_centers.append(center)

        # Calculate current zone
        current_zone = zone_manager.get_zone(center)

        # Detect zone transition
        zone_status = zone_transition_manager.update(
            track_id,
            current_zone
        )

        # Calculate movement direction
        direction = trajectory_manager.get_direction(
            track_id
        )

        # Draw bounding box
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # Show ID + direction + zone status
        cv2.putText(
            frame,
            f"ID:{track_id} {direction} | {zone_status}",
            (left, max(top - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Draw center point
        cv2.circle(
            frame,
            center,
            4,
            (0, 0, 255),
            -1
        )

        # Get trajectory
        trajectory = trajectory_manager.get_trajectory(
            track_id
        )

        # Draw trajectory
        for i in range(1, len(trajectory)):

            cv2.line(
                frame,
                trajectory[i - 1],
                trajectory[i],
                (255, 0, 0),
                2
            )

    # --------------------------------
    # STEP 4: Zone Person Count
    # --------------------------------

    zone_counts = zone_manager.count_people(
        person_centers
    )

    # --------------------------------
    # STEP 5: Draw Camera Zones
    # --------------------------------

    for zone_name, (x1, y1, x2, y2) in zone_manager.zones.items():

        # Draw zone boundary
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        count = zone_counts[zone_name]

        # Show zone name + person count
        cv2.putText(
            frame,
            f"{zone_name}: {count} people",
            (x1 + 20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    # --------------------------------
    # STEP 6: Resize only for display
    # --------------------------------

    display_frame = cv2.resize(
        frame,
        None,
        fx=0.6,
        fy=0.6
    )

    cv2.imshow(
        "CrowdSense - Zones + Tracking",
        display_frame
    )

    # Press q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()