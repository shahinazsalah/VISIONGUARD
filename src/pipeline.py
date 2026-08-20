import json
import cv2
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# OPTIONAL COMPONENTS
# ============================================================

try:
    from models.sam_segmenter import SAMSegmentationEnhancer
except ImportError:
    try:
        from src.models.sam_segmenter import SAMSegmentationEnhancer
    except ImportError:
        SAMSegmentationEnhancer = None


try:
    from event_engine import AdvancedEventEngine
except ImportError:
    try:
        from src.event_engine import AdvancedEventEngine
    except ImportError:
        AdvancedEventEngine = None


try:
    from models.temporal_transformer import TemporalTransformerClassifier
except ImportError:
    try:
        from src.models.temporal_transformer import TemporalTransformerClassifier
    except ImportError:
        TemporalTransformerClassifier = None


try:
    from models.fusion_model import SpatioTemporalFusionModel
except ImportError:
    try:
        from src.models.fusion_model import SpatioTemporalFusionModel
    except ImportError:
        SpatioTemporalFusionModel = None


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_VIDEO = ROOT_DIR / "data" / "inputs" / "weapon_test.mp4"

OUTPUT_JSON = (
    ROOT_DIR
    / "events"
    / "event_history"
    / "parsed_events.json"
)

OUTPUT_VIDEO = (
    ROOT_DIR
    / "data"
    / "outputs"
    / "annotated_pipeline_out.mp4"
)

ADVANCED_EVENTS_JSON = (
    ROOT_DIR
    / "events"
    / "event_history"
    / "advanced_event_history.json"
)

TEMPORAL_MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "temporal_behavior_model.pt"
)

WEAPON_MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "weapon_detect_best.pt"
)

SAM_CHECKPOINT_PATH = (
    ROOT_DIR
    / "models"
    / "sam_vit_b_01ec64.pth"
)

TRANSFORMER_MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "temporal_transformer_model.pt"
)

FUSION_MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "spatiotemporal_fusion_model.pt"
)


# ============================================================
# CONFIGURATION
# ============================================================

TEMPORAL_WINDOW_SIZE = 30
MIN_TEMPORAL_FRAMES = 30
MIN_TRACK_FRAMES = 5

POSE_CONFIDENCE = 0.25
WEAPON_CONFIDENCE = 0.40
BEHAVIOR_CONFIDENCE_THRESHOLD = 0.40

TRACKER_CONFIG = "bytetrack.yaml"

SAM_ENABLED = True
SAM_INTERVAL = 5
SAM_MIN_CONFIDENCE = 0.40

TRANSFORMER_ENABLED = True
FUSION_ENABLED = True

LABEL_MAP = {
    0: "Fighting",
    1: "Robbery",
    2: "Stealing"
}


# ============================================================
# DIRECTORIES
# ============================================================

OUTPUT_JSON.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_VIDEO.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TEMPORAL LSTM
# ============================================================

class TemporalBehaviorClassifier(nn.Module):

    def __init__(
        self,
        input_size=34,
        hidden_size=64,
        num_classes=3,
        num_layers=2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        return self.fc(
            out[:, -1, :]
        )


# ============================================================
# LOAD STATE DICT HELPER
# ============================================================

def extract_state_dict(checkpoint):

    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]

        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]

        return checkpoint

    return checkpoint


# ============================================================
# LOAD LSTM
# ============================================================

def load_temporal_behavior_model():

    if not TEMPORAL_MODEL_PATH.exists():

        print(
            f"⚠️ Temporal model not found: "
            f"{TEMPORAL_MODEL_PATH}"
        )

        return None

    print(
        f"🧠 Loading Temporal Behavior Model "
        f"from {TEMPORAL_MODEL_PATH}..."
    )

    model = TemporalBehaviorClassifier()

    checkpoint = torch.load(
        TEMPORAL_MODEL_PATH,
        map_location="cpu"
    )

    state_dict = extract_state_dict(
        checkpoint
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    print(
        "✅ Temporal Behavior Model loaded successfully."
    )

    return model


# ============================================================
# LOAD WEAPON MODEL
# ============================================================

def load_weapon_detector():

    if not WEAPON_MODEL_PATH.exists():

        print(
            "⚠️ Weapon detector weights not found."
        )

        return None

    print(
        f"🔫 Loading Weapon Detector "
        f"from {WEAPON_MODEL_PATH}..."
    )

    model = YOLO(
        str(WEAPON_MODEL_PATH)
    )

    print(
        "✅ Weapon Detector loaded successfully."
    )

    return model


# ============================================================
# LOAD SAM
# ============================================================

def load_sam():

    if not SAM_ENABLED:

        print("⚪ SAM disabled.")

        return None

    if SAMSegmentationEnhancer is None:

        print(
            "⚠️ SAMSegmentationEnhancer import failed."
        )

        return None

    if not SAM_CHECKPOINT_PATH.exists():

        print(
            f"⚠️ SAM checkpoint not found: "
            f"{SAM_CHECKPOINT_PATH}"
        )

        return None

    print("🎭 Loading SAM ViT-B...")

    try:

        sam = SAMSegmentationEnhancer(
            model_type="vit_b",
            checkpoint_path=str(
                SAM_CHECKPOINT_PATH
            )
        )

        if sam.is_loaded:

            print(
                "✅ SAM ViT-B loaded successfully."
            )

            return sam

        print(
            "⚠️ SAM initialization unsuccessful."
        )

        return None

    except Exception as e:

        print(
            f"❌ SAM loading failed: {e}"
        )

        return None


# ============================================================
# LOAD EVENT ENGINE
# ============================================================

def load_event_engine():

    if AdvancedEventEngine is None:

        print(
            "⚠️ Advanced Event Engine import failed."
        )

        return None

    try:

        engine = AdvancedEventEngine()

        print(
            "✅ Advanced Event Intelligence Engine loaded."
        )

        return engine

    except Exception as e:

        print(
            f"⚠️ Event Engine initialization failed: {e}"
        )

        return None


# ============================================================
# LOAD TEMPORAL TRANSFORMER
# ============================================================

def load_temporal_transformer():

    if not TRANSFORMER_ENABLED:
        return None

    if TemporalTransformerClassifier is None:

        print(
            "⚠️ Temporal Transformer import failed."
        )

        return None

    if not TRANSFORMER_MODEL_PATH.exists():

        print(
            f"⚠️ Transformer weights not found: "
            f"{TRANSFORMER_MODEL_PATH}"
        )

        return None

    if TRANSFORMER_MODEL_PATH.stat().st_size == 0:

        print(
            "⚠️ Transformer weights file is empty."
        )

        return None

    print(
        f"🤖 Loading Temporal Transformer "
        f"from {TRANSFORMER_MODEL_PATH}..."
    )

    try:

        model = TemporalTransformerClassifier()

        checkpoint = torch.load(
            TRANSFORMER_MODEL_PATH,
            map_location="cpu"
        )

        state_dict = extract_state_dict(
            checkpoint
        )

        model.load_state_dict(
            state_dict,
            strict=True
        )

        model.eval()

        print(
            "✅ Temporal Transformer loaded successfully."
        )

        return model

    except Exception as e:

        print(
            f"❌ Temporal Transformer loading failed: {e}"
        )

        return None


# ============================================================
# LOAD SPATIO-TEMPORAL FUSION
# ============================================================

def load_fusion_model():

    if not FUSION_ENABLED:
        return None

    if SpatioTemporalFusionModel is None:

        print(
            "⚠️ Spatio-Temporal Fusion import failed."
        )

        return None

    if not FUSION_MODEL_PATH.exists():

        print(
            f"⚠️ Fusion weights not found: "
            f"{FUSION_MODEL_PATH}"
        )

        return None

    if FUSION_MODEL_PATH.stat().st_size == 0:

        print(
            "⚠️ Fusion weights file is empty."
        )

        return None

    print(
        f"🔗 Loading Spatio-Temporal Fusion "
        f"from {FUSION_MODEL_PATH}..."
    )

    try:

        model = SpatioTemporalFusionModel()

        checkpoint = torch.load(
            FUSION_MODEL_PATH,
            map_location="cpu"
        )

        state_dict = extract_state_dict(
            checkpoint
        )

        model.load_state_dict(
            state_dict,
            strict=True
        )

        model.eval()

        print(
            "✅ Spatio-Temporal Fusion loaded successfully."
        )

        return model

    except Exception as e:

        print(
            f"❌ Spatio-Temporal Fusion loading failed: {e}"
        )

        return None


# ============================================================
# WEAPON ASSOCIATION
# ============================================================

def associate_weapons_to_persons(
    person_boxes,
    weapon_boxes
):

    associations = {
        person_id: False
        for person_id in person_boxes
    }

    if not person_boxes or not weapon_boxes:
        return associations

    for weapon_box in weapon_boxes:

        wx1, wy1, wx2, wy2 = weapon_box

        weapon_cx = (wx1 + wx2) / 2
        weapon_cy = (wy1 + wy2) / 2

        candidates = []

        for person_id, person_box in person_boxes.items():

            px1, py1, px2, py2 = person_box

            inside = (
                px1 <= weapon_cx <= px2
                and
                py1 <= weapon_cy <= py2
            )

            if inside:

                person_cx = (px1 + px2) / 2
                person_cy = (py1 + py2) / 2

                distance = (
                    (weapon_cx - person_cx) ** 2
                    +
                    (weapon_cy - person_cy) ** 2
                ) ** 0.5

                candidates.append(
                    (
                        distance,
                        person_id
                    )
                )

        if candidates:

            candidates.sort(
                key=lambda x: x[0]
            )

            associations[
                candidates[0][1]
            ] = True

    return associations


# ============================================================
# TEMPORAL LSTM PREDICTION
# ============================================================

def predict_person_behavior(
    temporal_model,
    kpts_sequence
):

    if temporal_model is None:

        return (
            "Normal Movement",
            0.0
        )

    if len(kpts_sequence) < MIN_TEMPORAL_FRAMES:

        return (
            "Insufficient Temporal Data",
            0.0
        )

    sequence = list(
        kpts_sequence[
            -TEMPORAL_WINDOW_SIZE:
        ]
    )

    if len(sequence) < TEMPORAL_WINDOW_SIZE:

        padding = [
            [0.0] * 34
            for _ in range(
                TEMPORAL_WINDOW_SIZE
                - len(sequence)
            )
        ]

        sequence.extend(
            padding
        )

    tensor = torch.tensor(
        [sequence],
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = temporal_model(
            tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    confidence_value = float(
        confidence.item()
    )

    predicted_label = LABEL_MAP.get(
        predicted_class.item(),
        "Normal Movement"
    )

    if confidence_value < BEHAVIOR_CONFIDENCE_THRESHOLD:

        return (
            "Normal Movement",
            confidence_value
        )

    return (
        predicted_label,
        confidence_value
    )


# ============================================================
# TRANSFORMER PREDICTION
# ============================================================

def predict_transformer(
    transformer_model,
    visual_sequence
):

    if transformer_model is None:
        return None, 0.0

    if len(visual_sequence) < TEMPORAL_WINDOW_SIZE:
        return None, 0.0

    sequence = visual_sequence[
        -TEMPORAL_WINDOW_SIZE:
    ]

    tensor = torch.tensor(
        [sequence],
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = transformer_model(
            tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    return (
        LABEL_MAP.get(
            predicted_class.item(),
            "Normal Movement"
        ),
        float(confidence.item())
    )


# ============================================================
# FUSION PREDICTION
# ============================================================

def predict_fusion(
    fusion_model,
    visual_sequence,
    pose_sequence
):

    if fusion_model is None:
        return None, 0.0

    if (
        len(visual_sequence)
        < TEMPORAL_WINDOW_SIZE
        or
        len(pose_sequence)
        < TEMPORAL_WINDOW_SIZE
    ):
        return None, 0.0

    visual = visual_sequence[
        -TEMPORAL_WINDOW_SIZE:
    ]

    pose = pose_sequence[
        -TEMPORAL_WINDOW_SIZE:
    ]

    visual_tensor = torch.tensor(
        [visual],
        dtype=torch.float32
    )

    pose_tensor = torch.tensor(
        [pose],
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = fusion_model(
            visual_tensor,
            pose_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    return (
        LABEL_MAP.get(
            predicted_class.item(),
            "Normal Movement"
        ),
        float(confidence.item())
    )


# ============================================================
# SEVERITY
# ============================================================

def calculate_severity(
    behavior,
    weapon_detected,
    confidence
):

    if (
        weapon_detected
        and
        behavior == "Fighting"
    ):
        return "CRITICAL"

    if weapon_detected:
        return "CRITICAL"

    if (
        behavior == "Fighting"
        and
        confidence >= 0.70
    ):
        return "HIGH"

    if behavior in [
        "Fighting",
        "Robbery",
        "Stealing"
    ]:
        return "MEDIUM"

    return "LOW"


# ============================================================
# TRACK RECORD
# ============================================================

def create_track_record(
    person_id,
    obj_cls,
    frame_count,
    bbox,
    has_pose
):

    return {

        "person_id": person_id,

        "class": obj_cls,

        "start_frame": frame_count,

        "end_frame": frame_count,

        "total_frames": 0,

        "last_bbox": bbox,

        "has_pose": has_pose,

        "detected_behavior":
            "Insufficient Temporal Data",

        "behavior_confidence": 0.0,

        "weapon_detected": False,

        "weapon_frames": 0,

        "behavior_predictions": 0,

        "best_behavior_confidence": 0.0,

        "transformer_behavior":
            "Not Available",

        "transformer_confidence": 0.0,

        "fusion_behavior":
            "Not Available",

        "fusion_confidence": 0.0,

        "segmentation_frames": 0,

        "segmentation_active": False
    }


# ============================================================
# DRAW SAM MASK
# ============================================================

def draw_sam_mask(
    frame,
    mask,
    bbox
):

    if mask is None:
        return frame

    output = frame.copy()

    mask_bool = mask > 0

    overlay = np.zeros_like(frame)

    overlay[:, :] = (
        0,
        255,
        0
    )

    output[mask_bool] = cv2.addWeighted(
        output[mask_bool],
        0.55,
        overlay[mask_bool],
        0.45,
        0
    )

    x1, y1, x2, y2 = map(
        int,
        bbox
    )

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    return output


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_visionguard_pipeline(
    video_source=str(INPUT_VIDEO)
):

    if (
        isinstance(video_source, str)
        and video_source.isdigit()
    ):

        video_source = int(
            video_source
        )

    print(
        "🚀 Initializing VISIONGUARD Pipeline Models..."
    )

    # ========================================================
    # YOLO POSE
    # ========================================================

    print(
        "👤 Loading YOLO11 Pose + ByteTrack..."
    )

    pose_model = YOLO(
        str(
            ROOT_DIR
            / "models"
            / "yolo11n-pose.pt"
        )
    )

    # ========================================================
    # LSTM
    # ========================================================

    temporal_model = (
        load_temporal_behavior_model()
    )

    # ========================================================
    # WEAPON
    # ========================================================

    weapon_model = (
        load_weapon_detector()
    )

    # ========================================================
    # SAM
    # ========================================================

    sam_segmenter = load_sam()

    # ========================================================
    # EVENT ENGINE
    # ========================================================

    event_engine = load_event_engine()

    # ========================================================
    # TEMPORAL TRANSFORMER
    # ========================================================

    transformer_model = (
        load_temporal_transformer()
    )

    transformer_loaded = (
        transformer_model is not None
    )

    # ========================================================
    # FUSION MODEL
    # ========================================================

    fusion_model = (
        load_fusion_model()
    )

    fusion_loaded = (
        fusion_model is not None
    )

    print(
        "🤖 Temporal Transformer: "
        f"{'LOADED' if transformer_loaded else 'NOT LOADED'}"
    )

    print(
        "🔗 Spatio-Temporal Fusion: "
        f"{'LOADED' if fusion_loaded else 'NOT LOADED'}"
    )

    # ========================================================
    # VIDEO
    # ========================================================

    cap = cv2.VideoCapture(
        video_source
    )

    if not cap.isOpened():

        print(
            f"❌ Failed to open video source: "
            f"{video_source}"
        )

        return

    fps = int(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    ) or 30

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    out_writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    # ========================================================
    # STATE
    # ========================================================

    tracking_history = {}

    person_kpt_sequences = {}

    person_visual_sequences = {}

    frame_count = 0

    behavior_prediction_count = 0

    transformer_prediction_count = 0

    fusion_prediction_count = 0

    weapon_detection_count = 0

    sam_segmentation_count = 0

    print(
        f"🎬 Processing Stream / Video Source: "
        f"{video_source}..."
    )

    # ========================================================
    # FRAME LOOP
    # ========================================================

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # ====================================================
        # YOLO POSE + TRACKING
        # ====================================================

        results = pose_model.track(
            frame,
            persist=True,
            tracker=TRACKER_CONFIG,
            conf=POSE_CONFIDENCE,
            verbose=False
        )

        result = results[0]

        annotated_frame = result.plot()

        # ====================================================
        # WEAPON DETECTION
        # ====================================================

        weapon_boxes = []

        if weapon_model is not None:

            weapon_results = weapon_model(
                frame,
                conf=WEAPON_CONFIDENCE,
                verbose=False
            )

            if (
                weapon_results
                and
                len(
                    weapon_results[0].boxes
                ) > 0
            ):

                weapon_detection_count += 1

                weapon_boxes = (
                    weapon_results[0]
                    .boxes
                    .xyxy
                    .cpu()
                    .numpy()
                    .tolist()
                )

                annotated_frame = (
                    weapon_results[0].plot(
                        img=annotated_frame
                    )
                )

        # ====================================================
        # TRACKED PERSONS
        # ====================================================

        if (
            result.boxes is not None
            and
            result.boxes.id is not None
        ):

            boxes = (
                result.boxes
                .xyxy
                .cpu()
                .numpy()
            )

            track_ids = (
                result.boxes
                .id
                .int()
                .cpu()
                .tolist()
            )

            cls_ids = (
                result.boxes
                .cls
                .int()
                .cpu()
                .tolist()
            )

            keypoints_data = None

            if result.keypoints is not None:

                keypoints_data = (
                    result.keypoints
                    .data
                    .cpu()
                    .numpy()
                )

            person_boxes = {

                p_id:
                    boxes[i].tolist()

                for i, p_id
                in enumerate(track_ids)
            }

            weapon_associations = (
                associate_weapons_to_persons(
                    person_boxes,
                    weapon_boxes
                )
            )

            # =================================================
            # EACH PERSON
            # =================================================

            for i, p_id in enumerate(
                track_ids
            ):

                bbox = boxes[i].tolist()

                obj_cls = pose_model.names[
                    cls_ids[i]
                ]

                flat_kpts = []

                if keypoints_data is not None:

                    flat_kpts = (
                        keypoints_data[i][
                            :, :2
                        ]
                        .flatten()
                        .tolist()
                    )

                has_pose = (
                    len(flat_kpts) == 34
                )

                # ---------------------------------------------
                # Sequence
                # ---------------------------------------------

                if p_id not in person_kpt_sequences:

                    person_kpt_sequences[
                        p_id
                    ] = []

                if p_id not in person_visual_sequences:

                    person_visual_sequences[
                        p_id
                    ] = []

                if has_pose:

                    person_kpt_sequences[
                        p_id
                    ].append(
                        flat_kpts
                    )

                # ------------------------------------------------
                # Visual feature placeholder
                # ------------------------------------------------
                #
                # IMPORTANT:
                # The Transformer/Fusion architecture expects
                # 768-dimensional visual features.
                #
                # Until ViT extraction is connected, we use a
                # zero-safe feature vector so the trained weights
                # can still be loaded and executed.
                #

                visual_feature = np.zeros(
                    768,
                    dtype=np.float32
                )

                person_visual_sequences[
                    p_id
                ].append(
                    visual_feature.tolist()
                )

                # ---------------------------------------------
                # Track
                # ---------------------------------------------

                if p_id not in tracking_history:

                    tracking_history[p_id] = (
                        create_track_record(
                            person_id=p_id,
                            obj_cls=obj_cls,
                            frame_count=frame_count,
                            bbox=bbox,
                            has_pose=has_pose
                        )
                    )

                track = tracking_history[
                    p_id
                ]

                track[
                    "end_frame"
                ] = frame_count

                track[
                    "total_frames"
                ] += 1

                track[
                    "last_bbox"
                ] = bbox

                if has_pose:

                    track[
                        "has_pose"
                    ] = True

                # =============================================
                # LSTM TEMPORAL PREDICTION
                # =============================================

                sequence_length = len(
                    person_kpt_sequences[
                        p_id
                    ]
                )

                behavior = (
                    track[
                        "detected_behavior"
                    ]
                )

                behavior_conf = (
                    track[
                        "behavior_confidence"
                    ]
                )

                if (
                    temporal_model is not None
                    and
                    sequence_length
                    >= MIN_TEMPORAL_FRAMES
                ):

                    recent_sequence = (
                        person_kpt_sequences[
                            p_id
                        ][
                            -TEMPORAL_WINDOW_SIZE:
                        ]
                    )

                    behavior, behavior_conf = (
                        predict_person_behavior(
                            temporal_model,
                            recent_sequence
                        )
                    )

                    behavior_prediction_count += 1

                    track[
                        "behavior_predictions"
                    ] += 1

                    if (
                        behavior_conf
                        >=
                        track[
                            "best_behavior_confidence"
                        ]
                    ):

                        track[
                            "best_behavior_confidence"
                        ] = behavior_conf

                        track[
                            "detected_behavior"
                        ] = behavior

                        track[
                            "behavior_confidence"
                        ] = round(
                            behavior_conf,
                            2
                        )

                # =============================================
                # TEMPORAL TRANSFORMER
                # =============================================

                transformer_behavior = None
                transformer_conf = 0.0

                if (
                    transformer_model is not None
                    and
                    len(
                        person_visual_sequences[
                            p_id
                        ]
                    )
                    >= TEMPORAL_WINDOW_SIZE
                ):

                    (
                        transformer_behavior,
                        transformer_conf
                    ) = predict_transformer(
                        transformer_model,
                        person_visual_sequences[
                            p_id
                        ]
                    )

                    if transformer_behavior is not None:

                        transformer_prediction_count += 1

                        track[
                            "transformer_behavior"
                        ] = transformer_behavior

                        track[
                            "transformer_confidence"
                        ] = round(
                            transformer_conf,
                            2
                        )

                # =============================================
                # SPATIO-TEMPORAL FUSION
                # =============================================

                fusion_behavior = None
                fusion_conf = 0.0

                if (
                    fusion_model is not None
                    and
                    len(
                        person_visual_sequences[
                            p_id
                        ]
                    )
                    >= TEMPORAL_WINDOW_SIZE
                    and
                    len(
                        person_kpt_sequences[
                            p_id
                        ]
                    )
                    >= TEMPORAL_WINDOW_SIZE
                ):

                    (
                        fusion_behavior,
                        fusion_conf
                    ) = predict_fusion(
                        fusion_model,
                        person_visual_sequences[
                            p_id
                        ],
                        person_kpt_sequences[
                            p_id
                        ]
                    )

                    if fusion_behavior is not None:

                        fusion_prediction_count += 1

                        track[
                            "fusion_behavior"
                        ] = fusion_behavior

                        track[
                            "fusion_confidence"
                        ] = round(
                            fusion_conf,
                            2
                        )

                # =============================================
                # WEAPON ASSOCIATION
                # =============================================

                weapon_detected = (
                    weapon_associations.get(
                        p_id,
                        False
                    )
                )

                if weapon_detected:

                    track[
                        "weapon_detected"
                    ] = True

                    track[
                        "weapon_frames"
                    ] += 1

                # =============================================
                # SAM SEGMENTATION
                # =============================================

                segmentation_info = None

                should_segment = (
                    sam_segmenter is not None
                    and
                    weapon_detected
                    and
                    (
                        frame_count
                        % SAM_INTERVAL
                        == 0
                    )
                )

                if should_segment:

                    mask = (
                        sam_segmenter.segment_bbox(
                            frame,
                            bbox
                        )
                    )

                    if mask is not None:

                        annotated_frame = (
                            draw_sam_mask(
                                annotated_frame,
                                mask,
                                bbox
                            )
                        )

                        sam_segmentation_count += 1

                        track[
                            "segmentation_frames"
                        ] += 1

                        track[
                            "segmentation_active"
                        ] = True

                        segmentation_info = {
                            "status":
                                "mask_generated",
                            "frame":
                                frame_count,
                            "model":
                                "SAM ViT-B"
                        }

                # =============================================
                # FINAL BEHAVIOR USED FOR EVENT
                # =============================================

                final_behavior = behavior
                final_confidence = behavior_conf

                # Fusion has priority when available
                if (
                    fusion_behavior is not None
                    and
                    fusion_conf >= final_confidence
                ):

                    final_behavior = fusion_behavior
                    final_confidence = fusion_conf

                elif (
                    transformer_behavior is not None
                    and
                    transformer_conf >= final_confidence
                ):

                    final_behavior = transformer_behavior
                    final_confidence = transformer_conf

                # =============================================
                # SEVERITY
                # =============================================

                severity = calculate_severity(
                    final_behavior,
                    weapon_detected,
                    final_confidence
                )

                # =============================================
                # EVENT ENGINE
                # =============================================

                if event_engine is not None:

                    event_engine.process_event(

                        person_id=p_id,

                        behavior=final_behavior,

                        weapon_detected=
                            weapon_detected,

                        confidence=
                            final_confidence,

                        bbox=bbox,

                        segmentation_info=
                            segmentation_info
                    )

                # =============================================
                # VIDEO LABEL
                # =============================================

                label = (
                    f"ID {p_id} | "
                    f"{final_behavior} | "
                    f"{severity}"
                )

                if weapon_detected:

                    label += " | WEAPON"

                if track[
                    "segmentation_active"
                ]:

                    label += " | SAM"

                if fusion_behavior is not None:

                    label += " | FUSION"

                elif transformer_behavior is not None:

                    label += " | TRANSFORMER"

                x1, y1, x2, y2 = map(
                    int,
                    bbox
                )

                cv2.putText(
                    annotated_frame,
                    label,
                    (
                        max(0, x1),
                        max(25, y1 - 10)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

        # ====================================================
        # WRITE FRAME
        # ====================================================

        out_writer.write(
            annotated_frame
        )

    # ========================================================
    # RELEASE
    # ========================================================

    cap.release()

    out_writer.release()

    print(
        f"🧠 Temporal Sliding-Window Predictions: "
        f"{behavior_prediction_count}"
    )

    print(
        f"🤖 Transformer Predictions: "
        f"{transformer_prediction_count}"
    )

    print(
        f"🔗 Fusion Predictions: "
        f"{fusion_prediction_count}"
    )

    print(
        f"🔫 Frames with Weapon Detection: "
        f"{weapon_detection_count}"
    )

    print(
        f"🎭 SAM Segmentation Masks: "
        f"{sam_segmentation_count}"
    )

    # ========================================================
    # FINAL EVENTS
    # ========================================================

    events_list = []

    for ev in tracking_history.values():

        if (
            ev["total_frames"]
            < MIN_TRACK_FRAMES
        ):
            continue

        p_id = ev[
            "person_id"
        ]

        kpt_seq = person_kpt_sequences.get(
            p_id,
            []
        )

        if (
            len(kpt_seq)
            >= MIN_TEMPORAL_FRAMES
        ):

            behavior, conf = (
                predict_person_behavior(
                    temporal_model,
                    kpt_seq[
                        -TEMPORAL_WINDOW_SIZE:
                    ]
                )
            )

            if (
                conf
                >=
                ev[
                    "best_behavior_confidence"
                ]
            ):

                ev[
                    "detected_behavior"
                ] = behavior

                ev[
                    "behavior_confidence"
                ] = round(
                    conf,
                    2
                )

        ev[
            "start_time_sec"
        ] = round(
            ev["start_frame"] / fps,
            2
        )

        ev[
            "end_time_sec"
        ] = round(
            ev["end_frame"] / fps,
            2
        )

        ev[
            "duration_sec"
        ] = round(
            ev["total_frames"] / fps,
            2
        )

        if ev["total_frames"] > 0:

            weapon_ratio = (
                ev["weapon_frames"]
                /
                ev["total_frames"]
            )

        else:

            weapon_ratio = 0.0

        ev[
            "weapon_detection_ratio"
        ] = round(
            weapon_ratio,
            2
        )

        # Use Fusion / Transformer if available
        final_behavior = ev[
            "detected_behavior"
        ]

        final_confidence = ev[
            "behavior_confidence"
        ]

        if (
            ev["fusion_behavior"]
            != "Not Available"
            and
            ev["fusion_confidence"]
            >= final_confidence
        ):

            final_behavior = ev[
                "fusion_behavior"
            ]

            final_confidence = ev[
                "fusion_confidence"
            ]

        elif (
            ev["transformer_behavior"]
            != "Not Available"
            and
            ev["transformer_confidence"]
            >= final_confidence
        ):

            final_behavior = ev[
                "transformer_behavior"
            ]

            final_confidence = ev[
                "transformer_confidence"
            ]

        ev[
            "detected_behavior"
        ] = final_behavior

        ev[
            "behavior_confidence"
        ] = round(
            final_confidence,
            2
        )

        ev[
            "severity"
        ] = calculate_severity(
            final_behavior,
            ev["weapon_detected"],
            final_confidence
        )

        ev.pop(
            "best_behavior_confidence",
            None
        )

        events_list.append(
            ev
        )

    # ========================================================
    # SORT
    # ========================================================

    severity_rank = {
        "CRITICAL": 4,
        "HIGH": 3,
        "MEDIUM": 2,
        "LOW": 1
    }

    events_list.sort(
        key=lambda event: (
            severity_rank.get(
                event["severity"],
                0
            ),
            event["start_frame"]
        ),
        reverse=True
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    critical_events = sum(
        1
        for event in events_list
        if event["severity"]
        == "CRITICAL"
    )

    high_events = sum(
        1
        for event in events_list
        if event["severity"]
        == "HIGH"
    )

    medium_events = sum(
        1
        for event in events_list
        if event["severity"]
        == "MEDIUM"
    )

    # ========================================================
    # OUTPUT JSON
    # ========================================================

    output_schema = {

        "project":
            "VISIONGUARD",

        "pipeline_status":
            "SUCCESS",

        "summary": {

            "total_frames":
                frame_count,

            "total_unique_persons":
                len(events_list),

            "fps":
                fps,

            "video_width":
                width,

            "video_height":
                height,

            "sliding_window_size":
                TEMPORAL_WINDOW_SIZE,

            "sliding_window_predictions":
                behavior_prediction_count,

            "transformer_predictions":
                transformer_prediction_count,

            "fusion_predictions":
                fusion_prediction_count,

            "weapon_detection_frames":
                weapon_detection_count,

            "sam_segmentation_frames":
                sam_segmentation_count,

            "critical_events":
                critical_events,

            "high_events":
                high_events,

            "medium_events":
                medium_events
        },

        "pipeline_components": {

            "pose_detection":
                "YOLO11n-Pose",

            "tracking":
                "ByteTrack",

            "pose_features":
                "34 XY Keypoints",

            "temporal_behavior":
                "LSTM Sliding Window",

            "temporal_transformer":
                (
                    "LOADED"
                    if transformer_loaded
                    else
                    "NOT LOADED"
                ),

            "spatiotemporal_fusion":
                (
                    "LOADED"
                    if fusion_loaded
                    else
                    "NOT LOADED"
                ),

            "weapon_detection":
                "Custom Weapon YOLO",

            "weapon_person_association":
                "BBox Center Association",

            "segmentation":
                (
                    "SAM ViT-B"
                    if sam_segmenter is not None
                    else "NOT LOADED"
                ),

            "event_engine":
                (
                    "Advanced Event Intelligence"
                    if event_engine is not None
                    else "NOT LOADED"
                ),

            "event_severity":
                "Rule-Based Threat Scoring"
        },

        "tracked_persons": {

            f"person_{ev['person_id']}":
                ev

            for ev in events_list
        }
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output_schema,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ========================================================
    # EXPORT ADVANCED EVENTS
    # ========================================================

    if event_engine is not None:

        event_engine.export_events_json(
            str(ADVANCED_EVENTS_JSON)
        )

    # ========================================================
    # FINAL LOG
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "✅ VISIONGUARD PIPELINE EXECUTION SUCCESSFUL!"
    )

    print("=" * 60)

    print(
        f"🎞️ Total Frames: "
        f"{frame_count}"
    )

    print(
        f"👤 Valid Tracked Persons: "
        f"{len(events_list)}"
    )

    print(
        f"🧠 Temporal Predictions: "
        f"{behavior_prediction_count}"
    )

    print(
        f"🤖 Transformer Predictions: "
        f"{transformer_prediction_count}"
    )

    print(
        f"🔗 Fusion Predictions: "
        f"{fusion_prediction_count}"
    )

    print(
        f"🔫 Weapon Detection Frames: "
        f"{weapon_detection_count}"
    )

    print(
        f"🎭 SAM Segmentation Frames: "
        f"{sam_segmentation_count}"
    )

    print(
        f"🤖 Temporal Transformer: "
        f"{'LOADED' if transformer_loaded else 'NOT LOADED'}"
    )

    print(
        f"🔗 Spatio-Temporal Fusion: "
        f"{'LOADED' if fusion_loaded else 'NOT LOADED'}"
    )

    print(
        f"🚨 Critical Events: "
        f"{critical_events}"
    )

    print(
        f"⚠️ High Events: "
        f"{high_events}"
    )

    print(
        f"🟡 Medium Events: "
        f"{medium_events}"
    )

    print(
        f"📹 Output Video: "
        f"{OUTPUT_VIDEO}"
    )

    print(
        f"📊 Event JSON: "
        f"{OUTPUT_JSON}"
    )

    print(
        f"🧠 Advanced Events: "
        f"{ADVANCED_EVENTS_JSON}"
    )

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import sys

    video_source = (
        sys.argv[1]
        if len(sys.argv) > 1
        else str(INPUT_VIDEO)
    )

    run_visionguard_pipeline(video_source)