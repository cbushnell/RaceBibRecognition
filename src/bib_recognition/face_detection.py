"""
Face detection and embedding extraction using InsightFace
"""

import cv2
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

from .device import is_out_of_memory, onnx_ctx_id, onnx_session_config

# Only detection + recognition are used; skipping the landmark and gender/age models saves VRAM and time.
FACE_MODULES = ["detection", "recognition"]
FACE_MODEL_ID = "insightface/buffalo_l:" + "+".join(FACE_MODULES)


class FaceDetector:
    """Handles face detection and embedding extraction"""

    def __init__(self, det_size=(640, 640), vram_budget=None):
        """
        Args:
            det_size: Detection size tuple (default: (640, 640))
            vram_budget: device.VramBudget limiting onnxruntime's CUDA arena (optional)
        """
        config = onnx_session_config(vram_budget)
        print(f"Loading face detection model (providers: {', '.join(config['providers'])})...")
        self.face_app = FaceAnalysis(allowed_modules=FACE_MODULES, **config)
        self.face_app.prepare(ctx_id=onnx_ctx_id(), det_size=det_size)

    def detect_faces(self, image):
        """
        Detect faces and extract embeddings. No confidence filtering is applied here; the
        association step filters with the current --min-face-confidence so cached detections
        stay valid when thresholds change.

        Args:
            image: PIL Image, RGB numpy array, or image path

        Returns:
            List of {'bbox': [x, y, w, h], 'confidence': float, 'embedding': float32[512]}
        """
        try:
            if isinstance(image, Image.Image):
                img = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            elif isinstance(image, np.ndarray):
                img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                img = cv2.imread(image)

            faces = self.face_app.get(img)
            del img

            results = []
            for face in faces:
                x1, y1, x2, y2 = (int(v) for v in face.bbox)
                results.append({
                    'bbox': [x1, y1, x2 - x1, y2 - y1],
                    'confidence': float(face.det_score),
                    'embedding': np.asarray(face.embedding, dtype=np.float32),
                })
            return results

        except Exception as e:
            if is_out_of_memory(e):
                raise
            print(f"Error detecting faces: {e}")
            import traceback
            traceback.print_exc()
            return []


# Backward-compatible re-export; association logic lives in association.py
from .association import associate_faces_with_bibs  # noqa: E402,F401
