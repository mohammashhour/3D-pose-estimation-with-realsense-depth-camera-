import cv2
import time
import numpy as np
from rtmpose3d import RTMPose3D

# Initialize RTMPose3D
print("Loading RTMPose3D model...")

model = RTMPose3D.from_pretrained(
    "rbarac/rtmpose3d",
    device="cuda:0"
)

print("Model loaded!")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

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
    (12, 14), (14, 16),
]

CONFIDENCE_THRESHOLD = 0.3

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Mirror webcam image
    frame = cv2.flip(frame, 1)

    # Run pose estimation
    results = model(frame, return_tensors="np")

    keypoints_2d = np.asarray(results["keypoints_2d"])
    keypoints_3d = np.asarray(results["keypoints_3d"])
    scores = np.asarray(results["scores"])

    print("2D:", keypoints_2d.shape)
    print("3D:", keypoints_3d.shape)
    print("Scores:", scores.shape)

    if keypoints_2d.size == 0:
        print("No person detected")
        cv2.imshow("RTMPose3D - Real Time Pose Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    keypoints_2d = keypoints_2d.reshape(-1, 133, 2)[:, :17, :]
    keypoints_3d = keypoints_3d.reshape(-1, 133, 3)[:, :17, :]
    scores = scores.reshape(-1, 133)[:, :17]

    # Draw each detected person
    for person_idx in range(keypoints_2d.shape[0]):

        points_2d = keypoints_2d[person_idx]
        points_3d = keypoints_3d[person_idx]
        person_scores = scores[person_idx]

        # Draw keypoints
        for i, (x, y) in enumerate(points_2d):

            if person_scores[i] < CONFIDENCE_THRESHOLD:
                continue

            x, y = int(x), int(y)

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

        # Display some 3D coordinates
        if len(points_3d) > 0:
            wrist = points_3d[9]

            cv2.putText(
                frame,
                f"Left wrist 3D: {wrist[0]:.2f}, "
                f"{wrist[1]:.2f}, {wrist[2]:.2f} m",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

    # FPS calculation
    current_time = time.time()
    fps = 1 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Show webcam
    cv2.imshow("RTMPose3D - Real Time Pose Detection", frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()


"""import cv2
from rtmpose3d import RTMPose3D

# Initialize model (auto-downloads checkpoints from this repo)
model = RTMPose3D.from_pretrained('rbarac/rtmpose3d', device='cuda:0')

# Run inference
image = cv2.imread('person.jpg')
results = model(image, return_tensors='np')

# Access results
keypoints_3d = results['keypoints_3d']  # [N, 133, 3] - 3D coords in meters
keypoints_2d = results['keypoints_2d']  # [N, 133, 2] - pixel coords
scores = results['scores']              # [N, 133] - confidence [0, 1]
print(keypoints_3d.shape,keypoints_2d.shape,scores.shape)"""
