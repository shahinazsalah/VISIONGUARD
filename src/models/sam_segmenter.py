import torch
import numpy as np
import cv2
from pathlib import Path


class SAMSegmentationEnhancer:

    def __init__(
        self,
        model_type="vit_b",
        checkpoint_path="models/sam_vit_b_01ec64.pth"
    ):
        print("🔄 Initializing SAM Segmentation Enhancer...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_type = model_type
        self.checkpoint_path = Path(checkpoint_path)

        self.is_loaded = False
        self.predictor = None
        self.model = None

        try:
            from segment_anything import (
                sam_model_registry,
                SamPredictor
            )

            self.sam_model_registry = sam_model_registry
            self.SamPredictor = SamPredictor

            if not self.checkpoint_path.exists():
                print(
                    f"⚠️ SAM checkpoint not found: "
                    f"{self.checkpoint_path}"
                )
                print("⚠️ SAM will remain disabled.")
                return

            print(
                f"🧠 Loading SAM checkpoint from "
                f"{self.checkpoint_path}..."
            )

            self.model = sam_model_registry[
                self.model_type
            ](
                checkpoint=str(self.checkpoint_path)
            )

            self.model.to(
                device=self.device
            )

            self.predictor = SamPredictor(
                self.model
            )

            self.is_loaded = True

            print(
                f"✅ SAM loaded successfully "
                f"on {self.device}"
            )

        except ImportError:
            print(
                "⚠️ 'segment-anything' is not installed."
            )

        except Exception as e:
            print(
                f"❌ SAM initialization failed: {e}"
            )

    def segment_bbox(
        self,
        frame,
        bbox
    ):

        if not self.is_loaded:
            return None

        try:
            x1, y1, x2, y2 = map(
                int,
                bbox
            )

            h, w = frame.shape[:2]

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                return None

            self.predictor.set_image(frame)

            input_box = np.array(
                [
                    x1,
                    y1,
                    x2,
                    y2
                ]
            )

            masks, scores, _ = (
                self.predictor.predict(
                    box=input_box,
                    multimask_output=True
                )
            )

            if masks is None or len(masks) == 0:
                return None

            best_index = int(
                np.argmax(scores)
            )

            mask = masks[
                best_index
            ].astype(np.uint8) * 255

            return mask

        except Exception as e:
            print(
                f"⚠️ SAM segmentation error: {e}"
            )
            return None

    def overlay_mask(
        self,
        frame,
        mask,
        alpha=0.35
    ):

        if mask is None:
            return frame

        overlay = frame.copy()

        overlay[mask > 0] = (
            0,
            255,
            0
        )

        return cv2.addWeighted(
            overlay,
            alpha,
            frame,
            1 - alpha,
            0
        )


if __name__ == "__main__":

    segmenter = SAMSegmentationEnhancer()

    dummy_frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    dummy_bbox = [
        100,
        100,
        300,
        400
    ]

    mask = segmenter.segment_bbox(
        dummy_frame,
        dummy_bbox
    )

    if mask is not None:
        print(
            f"✅ SAM test successful: "
            f"{mask.shape}"
        )
    else:
        print(
            "⚠️ SAM test skipped/failed."
        )