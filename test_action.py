import cv2
import time
import numpy as np
from collections import deque
from dataclasses import dataclass

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================
# Config
# =========================

POSE_MODEL_PATH = "./ckpts/pose_landmarker_lite.task"
HAND_MODEL_PATH = "./ckpts/hand_landmarker.task"
FACE_MODEL_PATH = "./ckpts/face_landmarker.task"

CAMERA_ID = 0

# History lengths
FEATURE_HISTORY_LEN = 120        # about 4 seconds at 30 FPS
MOTION_HISTORY_LEN = 20          # short smoothing window

# Stabilization logic
MOTION_START_THRESHOLD = 0.10   
MOTION_STOP_THRESHOLD = 0.06    # must be lower than start threshold
STABLE_FRAMES_REQUIRED = 10
MIN_ACTIVE_FRAMES = 8
COOLDOWN_FRAMES = 30

DRAW = True
SHOW_DEBUG_TEXT = True

POSE_NOSE = 0
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

FACE_IDX = {
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "nose_tip": 1,
    "mouth_left": 61,
    "mouth_right": 291,
    "mouth_upper": 13,
    "mouth_lower": 14,
}

HAND_WRIST = 0
HAND_INDEX_TIP = 8
HAND_THUMB_TIP = 4
HAND_PINKY_TIP = 20



@dataclass
class FrameFeatures:
    timestamp_ms: int
    vector: np.ndarray
    motion_score: float



def safe_xy(landmark):
    return np.array([landmark.x, landmark.y], dtype=np.float32)


def safe_xyz(landmark):
    z = landmark.z if hasattr(landmark, "z") else 0.0
    return np.array([landmark.x, landmark.y, z], dtype=np.float32)


def l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def pair_dist(a, b) -> float:
    return float(np.linalg.norm(a - b))


def normalize_by_shoulder_width(points_dict):
    """
    Normalize all 2D points by shoulder center and shoulder width.
    """
    if "left_shoulder" not in points_dict or "right_shoulder" not in points_dict:
        return None

    left_sh = points_dict["left_shoulder"]
    right_sh = points_dict["right_shoulder"]
    center = 0.5 * (left_sh + right_sh)
    scale = np.linalg.norm(left_sh - right_sh)

    if scale < 1e-6:
        return None

    out = {}
    for k, v in points_dict.items():
        out[k] = (v - center) / scale
    return out


def flatten_points(points_dict, ordered_keys):
    vals = []
    for key in ordered_keys:
        if key in points_dict:
            vals.extend(points_dict[key].tolist())
        else:
            vals.extend([0.0, 0.0])
    return np.array(vals, dtype=np.float32)


def mean_of_last(values, n):
    if len(values) == 0:
        return 0.0
    n = min(n, len(values))
    return float(np.mean(list(values)[-n:]))


class MPDetectors:
    def __init__(self):
        base_pose = python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
        pose_options = vision.PoseLandmarkerOptions(
            base_options=base_pose,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self.pose = vision.PoseLandmarker.create_from_options(pose_options)

        base_hand = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
        hand_options = vision.HandLandmarkerOptions(
            base_options=base_hand,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hand = vision.HandLandmarker.create_from_options(hand_options)

        base_face = python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
        face_options = vision.FaceLandmarkerOptions(
            base_options=base_face,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.face = vision.FaceLandmarker.create_from_options(face_options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        pose_result = self.pose.detect_for_video(mp_image, timestamp_ms)
        hand_result = self.hand.detect_for_video(mp_image, timestamp_ms)
        face_result = self.face.detect_for_video(mp_image, timestamp_ms)
        return pose_result, hand_result, face_result

    def close(self):
        self.pose.close()
        self.hand.close()
        self.face.close()



def extract_pose_points(pose_result):
    if not pose_result.pose_landmarks:
        return {}

    lm = pose_result.pose_landmarks[0]
    out = {
        "nose": safe_xy(lm[POSE_NOSE]),
        "left_shoulder": safe_xy(lm[POSE_LEFT_SHOULDER]),
        "right_shoulder": safe_xy(lm[POSE_RIGHT_SHOULDER]),
        "left_elbow": safe_xy(lm[POSE_LEFT_ELBOW]),
        "right_elbow": safe_xy(lm[POSE_RIGHT_ELBOW]),
        "left_wrist": safe_xy(lm[POSE_LEFT_WRIST]),
        "right_wrist": safe_xy(lm[POSE_RIGHT_WRIST]),
    }
    return out


def extract_face_points(face_result):
    if not face_result.face_landmarks:
        return {}

    lm = face_result.face_landmarks[0]
    out = {}
    for name, idx in FACE_IDX.items():
        if idx < len(lm):
            out[f"face_{name}"] = safe_xy(lm[idx])
    return out


def extract_hand_points(hand_result):
    out = {}

    if not hand_result.hand_landmarks:
        return out

    for i, hand_lms in enumerate(hand_result.hand_landmarks):
        label = None
        if hand_result.handedness and i < len(hand_result.handedness):
            if len(hand_result.handedness[i]) > 0:
                label = hand_result.handedness[i][0].category_name.lower()

        prefix = label if label in ("left", "right") else f"hand{i}"

        out[f"{prefix}_hand_wrist"] = safe_xy(hand_lms[HAND_WRIST])
        out[f"{prefix}_hand_index_tip"] = safe_xy(hand_lms[HAND_INDEX_TIP])
        out[f"{prefix}_hand_thumb_tip"] = safe_xy(hand_lms[HAND_THUMB_TIP])
        out[f"{prefix}_hand_pinky_tip"] = safe_xy(hand_lms[HAND_PINKY_TIP])

    return out


def build_feature_vector(pose_result, hand_result, face_result):
    pose_pts = extract_pose_points(pose_result)
    if "left_shoulder" not in pose_pts or "right_shoulder" not in pose_pts:
        return None

    face_pts = extract_face_points(face_result)
    hand_pts = extract_hand_points(hand_result)

    merged = {}
    merged.update(pose_pts)
    merged.update(face_pts)
    merged.update(hand_pts)

    normalized = normalize_by_shoulder_width(merged)
    if normalized is None:
        return None

    ordered_keys = [
        "nose",
        "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow",
        "left_wrist", "right_wrist",

        "face_left_eye_outer", "face_right_eye_outer",
        "face_nose_tip",
        "face_mouth_left", "face_mouth_right",
        "face_mouth_upper", "face_mouth_lower",

        "left_hand_wrist", "left_hand_thumb_tip", "left_hand_index_tip", "left_hand_pinky_tip",
        "right_hand_wrist", "right_hand_thumb_tip", "right_hand_index_tip", "right_hand_pinky_tip",
    ]

    return flatten_points(normalized, ordered_keys)


class StabilizeThenTrigger:
    """
    State machine:
      IDLE -> ACTIVE -> STABILIZING -> TRIGGER -> COOLDOWN

    Idea:
    - wait for movement to start
    - once moving, keep collecting features
    - when movement becomes quiet enough for long enough, fire once
    """

    def __init__(self):
        self.feature_history = deque(maxlen=FEATURE_HISTORY_LEN)
        self.motion_history = deque(maxlen=MOTION_HISTORY_LEN)

        self.prev_feature = None
        self.state = "IDLE"
        self.active_frames = 0
        self.stable_frames = 0
        self.cooldown_left = 0
        self.past_event = None

    def update(self, timestamp_ms: int, feature_vector: np.ndarray):
        if feature_vector is None:
            self.prev_feature = None
            return None, 0.0, self.state

        if self.prev_feature is None:
            motion = 0.0
        else:
            motion = float(np.linalg.norm(feature_vector - self.prev_feature) / np.sqrt(len(feature_vector)))

        self.prev_feature = feature_vector.copy()
        self.feature_history.append(FrameFeatures(timestamp_ms, feature_vector.copy(), motion))
        self.motion_history.append(motion)

        motion_avg = mean_of_last(self.motion_history, 5)

        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            self.state = "COOLDOWN"
            return self.past_event, motion_avg, self.state

        if self.state == "COOLDOWN":
            self.state = "IDLE"

        if self.state == "IDLE":
            self.active_frames = 0
            self.stable_frames = 0
            if motion_avg > MOTION_START_THRESHOLD:
                self.state = "ACTIVE"
                self.active_frames = 1

        elif self.state == "ACTIVE":
            self.active_frames += 1
            if motion_avg < MOTION_STOP_THRESHOLD:
                self.state = "STABILIZING"
                self.stable_frames = 1

        elif self.state == "STABILIZING":
            if motion_avg < MOTION_STOP_THRESHOLD:
                self.stable_frames += 1
            else:
                self.state = "ACTIVE"
                self.stable_frames = 0

            if self.active_frames >= MIN_ACTIVE_FRAMES and self.stable_frames >= STABLE_FRAMES_REQUIRED:
                event = self.make_trigger_event()
                self.state = "IDLE"
                self.cooldown_left = COOLDOWN_FRAMES
                self.active_frames = 0
                self.stable_frames = 0
                self.past_event = event
                return event, motion_avg, "ACTIVE"

        return None, motion_avg, self.state

    def make_trigger_event(self):
        """
        Returns the stabilized clip slice you can send to your LLM.
        For prototype simplicity, we use the most recent short window.
        """
        if len(self.feature_history) == 0:
            return None

        recent = list(self.feature_history)[-25:]  # roughly last ~0.8 sec at 30 FPS
        ts = [x.timestamp_ms for x in recent]
        feats = np.stack([x.vector for x in recent], axis=0)

        # Simple summary for prompting:
        mean_feat = feats.mean(axis=0)
        std_feat = feats.std(axis=0)
        peak_motion = max(x.motion_score for x in recent)

        return {
            "start_ts_ms": ts[0],
            "end_ts_ms": ts[-1],
            "num_frames": len(recent),
            "feature_window": feats,
            "mean_feature": mean_feat,
            "std_feature": std_feat,
            "peak_motion": peak_motion,
        }


def draw_pose(frame, pose_result):
    if not pose_result.pose_landmarks:
        return

    h, w = frame.shape[:2]
    lm = pose_result.pose_landmarks[0]
    pairs = [
        (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER),
        (POSE_LEFT_SHOULDER, POSE_LEFT_ELBOW),
        (POSE_LEFT_ELBOW, POSE_LEFT_WRIST),
        (POSE_RIGHT_SHOULDER, POSE_RIGHT_ELBOW),
        (POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST),
    ]

    for idx in [POSE_NOSE, POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER, POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW, POSE_LEFT_WRIST, POSE_RIGHT_WRIST]:
        x = int(lm[idx].x * w)
        y = int(lm[idx].y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    for a, b in pairs:
        xa, ya = int(lm[a].x * w), int(lm[a].y * h)
        xb, yb = int(lm[b].x * w), int(lm[b].y * h)
        cv2.line(frame, (xa, ya), (xb, yb), (0, 255, 0), 2)


def draw_hands(frame, hand_result):
    if not hand_result.hand_landmarks:
        return

    h, w = frame.shape[:2]
    for hand_lms in hand_result.hand_landmarks:
        for idx in [HAND_WRIST, HAND_THUMB_TIP, HAND_INDEX_TIP, HAND_PINKY_TIP]:
            x = int(hand_lms[idx].x * w)
            y = int(hand_lms[idx].y * h)
            cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)


def draw_face(frame, face_result):
    if not face_result.face_landmarks:
        return

    h, w = frame.shape[:2]
    lm = face_result.face_landmarks[0]
    for idx in FACE_IDX.values():
        if idx < len(lm):
            x = int(lm[idx].x * w)
            y = int(lm[idx].y * h)
            cv2.circle(frame, (x, y), 2, (0, 200, 255), -1)


def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    detectors = MPDetectors()
    trigger = StabilizeThenTrigger()

    print("Press q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame.")
                break

            timestamp_ms = int(time.time() * 1000)

            pose_result, hand_result, face_result = detectors.detect(frame, timestamp_ms)
            feature_vector = build_feature_vector(pose_result, hand_result, face_result)

            event, motion_avg, state = trigger.update(timestamp_ms, feature_vector)
            if state == "STABILIZING":
                state = "ACTIVE"

            if DRAW:
                draw_pose(frame, pose_result)
                draw_hands(frame, hand_result)
                draw_face(frame, face_result)

            if SHOW_DEBUG_TEXT:
                cv2.putText(frame, f"state: {state}", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"score: {motion_avg:.4f}", (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            if event is not None:
                print("=" * 80)
                print("TRIGGERED STABILIZED ACTION WINDOW")
                print(f"time range: {event['start_ts_ms']} -> {event['end_ts_ms']}")
                print(f"frames: {event['num_frames']}")
                print(f"peak_motion: {event['peak_motion']:.4f}")
                print(f"feature_window shape: {event['feature_window'].shape}")

                cv2.putText(frame, "action detected", (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

            cv2.imshow("stabilize-then-trigger prototype", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        detectors.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()