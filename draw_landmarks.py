import cv2
import mediapipe as mp

# BlazePose 33-landmark skeleton connections
POSE_CONNECTIONS = [
  (0, 1), (1, 2), (2, 3), (3, 7),
  (0, 4), (4, 5), (5, 6), (6, 8),
  (9, 10),
  (11, 12),
  (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
  (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
  (11, 23), (12, 24), (23, 24),
  (23, 25), (25, 27), (27, 29), (29, 31),
  (24, 26), (26, 28), (28, 30), (30, 32),
  (27, 28),
]

WHITE = (0, 0, 255)


def draw_pose_landmarks_white(frame_bgr, pose_landmarks):
  """
  Draw pose landmarks and connections in white.
  """
  h, w = frame_bgr.shape[:2]
  out = frame_bgr.copy()

  # Draw lines first
  for a, b in POSE_CONNECTIONS:
    la, lb = pose_landmarks[a], pose_landmarks[b]
    ax, ay = int(la.x * w), int(la.y * h)
    bx, by = int(lb.x * w), int(lb.y * h)
    cv2.line(out, (ax, ay), (bx, by), WHITE, 2)

  # Draw points as white circles
  for lm in pose_landmarks:
    x, y = int(lm.x * w), int(lm.y * h)
    cv2.circle(out, (x, y), 3, WHITE, -1)

  return out


def render_pose_video_tasks(
  video_path: str,
  model_path: str,
  output_path: str = "./out_pose.mp4",
):
  BaseOptions = mp.tasks.BaseOptions
  PoseLandmarker = mp.tasks.vision.PoseLandmarker
  PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
  VisionRunningMode = mp.tasks.vision.RunningMode

  options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
  )

  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    raise RuntimeError(f"Error opening video file: {video_path}")

  fps = cap.get(cv2.CAP_PROP_FPS)
  if fps <= 1e-6:
    fps = 30.0

  w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

  out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
  if not out.isOpened():
    cap.release()
    raise RuntimeError(f"Error opening VideoWriter: {output_path}")

  with PoseLandmarker.create_from_options(options) as landmarker:
    frame_index = 0

    while True:
      ret, frame_bgr = cap.read()
      if not ret:
        break

      frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
      timestamp_ms = int((frame_index / fps) * 1000)

      result = landmarker.detect_for_video(mp_image, timestamp_ms)

      annotated = frame_bgr
      if result.pose_landmarks and len(result.pose_landmarks) > 0:
        annotated = draw_pose_landmarks_white(frame_bgr, result.pose_landmarks[0])

      out.write(annotated)
      frame_index += 1

  cap.release()
  out.release()
  print(f"Done. Wrote annotated video to: {output_path}")


if __name__ == "__main__":
  render_pose_video_tasks(
    video_path="./samples/dance.mp4",
    model_path="./ckpts/pose_landmarker_lite.task",
    output_path="./annotated_samples/dance.mp4",
  )
