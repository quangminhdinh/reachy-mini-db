import cv2
import mediapipe as mp
import numpy as np

model_path = './ckpts/pose_landmarker_lite.task'

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
  base_options=BaseOptions(model_asset_path=model_path),
  running_mode=VisionRunningMode.VIDEO)

with PoseLandmarker.create_from_options(options) as landmarker:
  # The landmarker is initialized. Use it here.
  # ...
  cap = cv2.VideoCapture("./samples/phone.mp4")

  if not cap.isOpened():
    raise RuntimeError("Error opening video file")

  fps = cap.get(cv2.CAP_PROP_FPS)

  frame_index = 0

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    # OpenCV loads frames in BGR format
    # Convert to RGB for MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to MediaPipe Image
    mp_image = mp.Image(
      image_format=mp.ImageFormat.SRGB,
      data=frame_rgb
    )

    # Calculate timestamp in milliseconds
    timestamp_ms = int((frame_index / fps) * 1000)

    # Now you can pass mp_image + timestamp to a MediaPipe task
    # Example:
    # result = detector.detect_for_video(mp_image, timestamp_ms)
    pose_landmarker_result = landmarker.detect_for_video(mp_image, timestamp_ms)
    print(pose_landmarker_result)
    exit()

    frame_index += 1

  cap.release()
