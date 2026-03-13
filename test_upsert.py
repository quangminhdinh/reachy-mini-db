import cv2
import mediapipe as mp
import numpy as np
import uuid
from typing import Optional, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer

from qdrant_db import ensure_collection
from angle_embed import compute_upper_angle_vector, pool_window
from video_utils import open_cap, get_fps


# 11 L shoulder, 12 R shoulder
# 13 L elbow,    14 R elbow
# 15 L wrist,    16 R wrist
# 23 L hip,      24 R hip (used as torso reference)
UPPER_ANGLE_TRIPLETS = [
  (11, 13, 15),  # L elbow angle: shoulder - elbow - wrist
  (12, 14, 16),  # R elbow angle
  (13, 11, 23),  # L shoulder angle: elbow - shoulder - hip
  (14, 12, 24),  # R shoulder angle
]

REQUIRED_LM_IDS = sorted(set([i for t in UPPER_ANGLE_TRIPLETS for i in t]))


def index_upper_pose_windows(
  video_path: str,
  model_path: str,
  qdrant_path: str = "./qdrant_local",
  collection: str = "upper_pose_windows",
  window_size: int = 30,
  stride: int = 15,
  min_valid_ratio: float = 0.8,
):
  client = QdrantClient(path=qdrant_path)

  per_frame_dim = len(UPPER_ANGLE_TRIPLETS)
  embed_dim = per_frame_dim * 2  # mean+std
  ensure_collection(client, collection, embed_dim)

  BaseOptions = mp.tasks.BaseOptions
  PoseLandmarker = mp.tasks.vision.PoseLandmarker
  PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
  VisionRunningMode = mp.tasks.vision.RunningMode

  options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
  )

  cap = open_cap(video_path)

  fps = get_fps(cap)

  points_batch = []
  total_upserted = 0

  with PoseLandmarker.create_from_options(options) as landmarker:
    frame_index = 0
    frame_vecs: list[np.ndarray | None] = []

    while True:
      ret, frame = cap.read()
      if not ret:
        break

      frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
      timestamp_ms = int((frame_index / fps) * 1000)

      result = landmarker.detect_for_video(mp_image, timestamp_ms)

      if result.pose_landmarks:
        vec = compute_upper_angle_vector(result.pose_landmarks[0], REQUIRED_LM_IDS, UPPER_ANGLE_TRIPLETS)
      else:
        vec = None

      frame_vecs.append(vec)

      # Emit window embeddings on stride boundaries
      if len(frame_vecs) >= window_size and (frame_index % stride) == 0:
        end = len(frame_vecs)
        start = end - window_size
        window = frame_vecs[start:end]

        valid = [v for v in window if v is not None]
        if len(valid) >= int(min_valid_ratio * window_size):
          emb = pool_window(valid)

          payload = {
            "video_path": video_path,
            "start_frame": frame_index - window_size + 1,
            "end_frame": frame_index,
            "start_time_s": (frame_index - window_size + 1) / fps,
            "end_time_s": frame_index / fps,
            "fps": fps,
            "feature": "upper_angles_mean_std",
            "num_valid_frames": len(valid),
          }

          points_batch.append(
            PointStruct(
              id=str(uuid.uuid4()),
              vector=emb.tolist(),
              payload=payload,
            )
          )

          if len(points_batch) >= 64:
            client.upsert(collection_name=collection, points=points_batch)
            total_upserted += len(points_batch)
            points_batch = []

      frame_index += 1

  if points_batch:
      client.upsert(collection_name=collection, points=points_batch)
      total_upserted += len(points_batch)

  cap.release()
  print(f"Done. Upserted {total_upserted} windows to '{collection}'.")


def upsert_text_kv(
  key: str,
  value: str,
  *,
  qdrant_path: str = "./qdrant_local",
  collection: str = "text_kv",
  model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
  point_id: Optional[str] = None,
  extra_payload: Optional[Dict[str, Any]] = None,
) -> str:
  if not isinstance(key, str) or not key.strip():
    raise ValueError("key must be a non-empty string")
  if not isinstance(value, str):
    raise ValueError("value must be a string")

  # Load embedding model (cache it across calls in your app if you want speed)
  model = SentenceTransformer(model_name)

  vec = model.encode([key], normalize_embeddings=True)[0].astype(np.float32)
  dim = int(vec.shape[0])

  client = QdrantClient(path=qdrant_path)
  ensure_collection(client, collection, dim)

  pid = point_id or str(uuid.uuid4())
  payload = {"key": key, "value": value}
  if extra_payload:
    payload.update(extra_payload)

  client.upsert(
    collection_name=collection,
    points=[
      PointStruct(
        id=pid,
        vector=vec.tolist(),
        payload=payload,
      )
    ],
  )
  return pid


if __name__ == "__main__":
  # index_upper_pose_windows(
  #   video_path="./samples/phone2.mp4",
  #   model_path="./ckpts/pose_landmarker_lite.task",
  #   window_size=30,
  #   stride=15,
  # )
  upsert_text_kv(
    key="The left elbow advances from behind the right one to in front of the right one. At the same time, she moves a great distance to the right. Meanwhile, she moves a bit downwards. At the same time, the right hand moves from behind the left one to a position in front of the left one and comes significantly closer to the left knee. She moves slightly downwards speedily. Simultaneously, she shifts forward.",
    value="27.gif",
  )
  upsert_text_kv(
    key="She shifts a great distance backward rapidly. The left hand lifts from below the neck ascending to above the neck. She shifts slightly downwards and a second later, she shifts to the right just a little bit. In the second right before, both knees are bent slightly and from this position, her right knee bends and speedily. Meanwhile, her left elbow is almost completely bent and from this stance, her left elbow extends.",
    value="65.gif",
  )
  upsert_text_kv(
    key="He moves forward and not long after, moves backward.",
    value="105.gif",
  )
  upsert_text_kv(
    key="He shifts backward just a little bit.",
    value="218.gif",
  )
  upsert_text_kv(
    key="The right hand moves from the left side of the right shoulder to the right side of the right shoulder, and not long after, it moves from the right side of the right shoulder to the left side of the right shoulder. In the second right before, the right elbow is ahead of his left elbow and is partly bent, and from this stance, his right elbow extends.",
    value="48.gif",
  )
  upsert_text_kv(
    key="The elbows are a bit bent, and from that pose, both elbows bend.",
    value="160.gif",
  )
  print("done")
