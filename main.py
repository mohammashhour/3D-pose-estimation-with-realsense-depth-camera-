import cv2
import time
import numpy as np
from rtmpose3d import RTMPose3D
import pyrealsense2 as rs

model = RTMPose3D.from_pretrained("rbarac/rtmpose3d",device="cuda:0")

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)  # or rs.stream.depth
config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)

profile = pipeline.start(config)

# Get depth scale
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

align = rs.align(rs.stream.color)

# COCO WholeBody skeleton connections
# Body + face/hands are included in the 133 keypoints
skeleton = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]

CONFIDENCE_THRESHOLD = 0.3

keypoint_names = [
    "Nose",
    "Left Eye",
    "Right Eye",
    "Left Ear",
    "Right Ear",
    "Left Shoulder",
    "Right Shoulder",
    "Left Elbow",
    "Right Elbow",
    "Left Wrist",
    "Right Wrist",
    "Left Hip",
    "Right Hip",
    "Left Knee",
    "Right Knee",
    "Left Ankle",
    "Right Ankle"
]

while True:
    color_profile = profile.get_stream(rs.stream.color)
    intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
    frames = pipeline.wait_for_frames()

    # Align depth to colour
    aligned_frames = align.process(frames)

    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()

    fx = intrinsics.fx  # Focal length X (pixels)
    fy = intrinsics.fy  # Focal length Y (pixels)
    cx = intrinsics.ppx  # Principal point X (pixels)
    cy = intrinsics.ppy  # Principal point Y (pixels)

    def get_pixel_coordinates(x,y):
        width = depth_frame.get_width()
        height = depth_frame.get_height()
        if not (0 <= x < width and 0 <= y < height):
            return None, None, None
        z_coordinate = depth_frame.get_distance(x, y)  # Depth in meters
        if z_coordinate <= 0:
            return None, None, None
        x_coordinate = ((x - cx)*z_coordinate) / fx
        y_coordinate = ((y - cy)*z_coordinate) / fy
        return x_coordinate, y_coordinate, z_coordinate

    if not color_frame or not depth_frame:
        continue

    # Convert frames to NumPy arrays
    frame = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())

    # Mirror both images
    frame = cv2.flip(frame, 1)
    depth_image = cv2.flip(depth_image, 1)

    # Run pose estimation
    results = model(frame, return_tensors="np")

    keypoints_2d = np.asarray(results["keypoints_2d"])
    scores = np.asarray(results["scores"])

    if keypoints_2d.size == 0:
        print("No person detected")

        cv2.imshow(
            "RTMPose3D - RealSense",
            frame
        )
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    keypoints_2d = keypoints_2d.reshape(-1, 133, 2)[:, :17, :]
    scores = scores.reshape(-1, 133)[:, :17]

    # Draw each detected person
    for person_idx in range(keypoints_2d.shape[0]):

        points_2d = keypoints_2d[person_idx]
        person_scores = scores[person_idx]

        # Draw keypoints
        for i, (x, y) in enumerate(points_2d):

            confidence = person_scores[i]

            if person_scores[i] < CONFIDENCE_THRESHOLD:
                continue

            x, y = int(x), int(y)
            original_x = depth_frame.get_width() - 1 - x
            x_3d, y_3d, z_3d = get_pixel_coordinates(original_x, y)
            if z_3d is not None:

                print(
                    f"{keypoint_names[i]:<16} "
                    f"Pixel: ({x}, {y}) "
                    f"3D: ({x_3d:.3f}, {y_3d:.3f}, {z_3d:.3f}) m "
                    f"Confidence: {confidence:.3f}"
                )

            else:

                print(
                    f"{keypoint_names[i]:<16} "
                    f"Pixel: ({x}, {y}) "
                    f"3D: Invalid depth "
                    f"Confidence: {confidence:.3f}"
                )

            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

        # Draw skeleton
        for start, end in skeleton:

            if (
                person_scores[start] < CONFIDENCE_THRESHOLD
                or person_scores[end] < CONFIDENCE_THRESHOLD
            ):
                continue

            x1, y1 = points_2d[start]
            x2, y2 = points_2d[end]

            cv2.line(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 180, 0),
                2
            )

    # Show webcam
    cv2.imshow(
            "RTMPose3D - RealSense",
            frame
        )

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
pipeline.stop()
cv2.destroyAllWindows()