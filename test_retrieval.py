import cv2
import mediapipe as mp
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter
from sentence_transformers import SentenceTransformer
from typing import Optional, Dict, Any

from angle_embed import compute_upper_angle_vector, pool_window
from video_utils import open_cap, get_fps
from visualize import visualize_segment_pair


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


def _swap_prefix(input_path: str, old_prefix: str = "./samples", new_prefix: str = "./annotated_samples") -> str:
  if input_path.startswith(old_prefix):
    return new_prefix + input_path[len(old_prefix):]
  return input_path


def retrieve_upper_pose_windows(
  video_path: str,
  model_path: str,
  qdrant_path: str = "./qdrant_local",
  collection: str = "upper_pose_windows",
  window_size: int = 30,
  stride: int = 15,
  min_valid_ratio: float = 0.8,
  top_k: int = 5,
):
  client = QdrantClient(path=qdrant_path)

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

  with PoseLandmarker.create_from_options(options) as landmarker:
    frame_index = 0
    frame_vecs: list[np.ndarray | None] = []

    query_window_idx = 0

    while True:
      ret, frame = cap.read()
      if not ret:
        break

      frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
      timestamp_ms = int((frame_index / fps) * 1000)

      result = landmarker.detect_for_video(mp_image, timestamp_ms)

      if result.pose_landmarks:
        vec = compute_upper_angle_vector(
          result.pose_landmarks[0],
          REQUIRED_LM_IDS,
          UPPER_ANGLE_TRIPLETS
        )
      else:
        vec = None

      frame_vecs.append(vec)

      # Query on stride boundaries
      if len(frame_vecs) >= window_size and (frame_index % stride) == 0:
        end = len(frame_vecs)
        start = end - window_size
        window = frame_vecs[start:end]

        valid = [v for v in window if v is not None]
        if len(valid) >= int(min_valid_ratio * window_size):
          emb = pool_window(valid)

          q_start_frame = frame_index - window_size + 1
          q_end_frame = frame_index
          q_start_s = q_start_frame / fps
          q_end_s = q_end_frame / fps

          results = client.query_points(
            collection_name=collection,
            query=emb.tolist(),
            limit=top_k,
            with_payload=True,
          )

          print("\n" + "=" * 80)
          print(f"[Query window {query_window_idx}] frames {q_start_frame}-{q_end_frame} "
                f"({q_start_s:.2f}s - {q_end_s:.2f}s) top_k={top_k}")

          for rank, hit in enumerate(results.points, start=1):
            payload = hit.payload or {}
            print(f"  #{rank} score={hit.score:.6f} id={hit.id}")
            print(f"     video_path={payload.get('video_path')}")
            print(f"     frames={payload.get('start_frame')}-{payload.get('end_frame')}")
            print(f"     time={payload.get('start_time_s')}s-{payload.get('end_time_s')}s")
            print(f"     num_valid_frames={payload.get('num_valid_frames')}")
            print(f"     feature={payload.get('feature')}")
            visualize_segment_pair(
              _swap_prefix(video_path), _swap_prefix(payload.get('video_path')),
              frame_range_a=(q_start_frame, q_end_frame),
              frame_range_b=(payload.get('start_frame'), payload.get('end_frame')),
              out_path=f"./visualizations/test_{q_start_frame}-{q_end_frame}.mp4",
              resize_height=540,
              pad_shorter=True,
            )

          query_window_idx += 1

      frame_index += 1

  cap.release()
  print("\nDone. Retrieval finished.")


def retrieve_text_kv(
  query_key: str,
  *,
  qdrant_path: str = "./qdrant_local",
  collection: str = "text_kv",
  model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
  top_k: int = 5,
  query_filter: Optional[Filter] = None,
) -> list[Dict[str, Any]]:
  if not isinstance(query_key, str) or not query_key.strip():
    raise ValueError("query_key must be a non-empty string")

  model = SentenceTransformer(model_name)
  vec = model.encode([query_key], normalize_embeddings=True)[0].astype(np.float32)

  client = QdrantClient(path=qdrant_path)

  results = client.query_points(
    collection_name=collection,
    query=vec.tolist(),
    limit=top_k,
    query_filter=query_filter,
    with_payload=True,
  )

  output = []
  for hit in results.points:
    payload = hit.payload or {}
    output.append({
      "id": hit.id,
      "score": hit.score,
      "key": payload.get("key"),
      "value": payload.get("value"),
      "payload": payload,
    })

  return output


if __name__ == "__main__":
  # retrieve_upper_pose_windows(
  #   video_path="./samples/dance.mp4",
  #   model_path="./ckpts/pose_landmarker_lite.task",
  #   window_size=30,
  #   stride=15,
  #   top_k=1,
  # )
  results = retrieve_text_kv(
    query_key="His posture shifts as his right arm lowers toward the area near his right foot. Almost immediately afterward, his body retreats rapidly, creating noticeable space from where he had been a moment before. During the next movement, his left hand rises in a smooth upward motion, traveling from a position below his neck and continuing past it until it is held above the neck level.",
    top_k=1,
  ) # 82

  for i, item in enumerate(results, start=1):
    print(f"#{i} score={item['score']:.6f}")
    print(f"  id: {item['id']}")
    print(f"  key: {item['key']}")
    print(f"  value: {item['value']}")
    print(f"  payload: {item['payload']}")
    print()
