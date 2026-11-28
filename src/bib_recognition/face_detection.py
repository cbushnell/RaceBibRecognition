"""
Face detection and embedding extraction using InsightFace
"""

import cv2
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

from .device import onnx_ctx_id, onnx_providers


class FaceDetector:
    """Handles face detection and embedding extraction"""

    def __init__(self, det_size=(640, 640)):
        """
        Initialize the face detection model

        Args:
            det_size: Detection size tuple (default: (640, 640))
        """
        providers = onnx_providers()
        print(f"Loading face detection model (providers: {', '.join(providers)})...")
        self.face_app = FaceAnalysis(providers=providers)
        self.face_app.prepare(ctx_id=onnx_ctx_id(), det_size=det_size)

    def detect_faces(self, image):
        """
        Detect faces in an image and extract their embeddings

        Args:
            image: PIL Image or image path

        Returns:
            List of dictionaries containing face info:
            - bbox: [x, y, w, h] bounding box
            - embedding: face embedding vector (512-dimensional)
            - confidence: detection confidence
        """
        try:
            # Convert PIL Image to numpy array
            if isinstance(image, Image.Image):
                img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            else:
                img = cv2.imread(image)

            # Detect faces and extract embeddings
            faces = self.face_app.get(img)

            results = []
            for face in faces:
                # Get bounding box - InsightFace returns [x1, y1, x2, y2]
                bbox_xyxy = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox_xyxy

                # Convert to [x, y, w, h] format
                x = x1
                y = y1
                w = x2 - x1
                h = y2 - y1

                # Get embedding (512-dimensional vector)
                embedding = face.embedding.tolist()

                # Get detection confidence
                confidence = float(face.det_score)

                results.append({
                    'bbox': [x, y, w, h],
                    'confidence': confidence,
                    'embedding': embedding
                })

            return results

        except Exception as e:
            print(f"Error detecting faces: {e}")
            import traceback
            traceback.print_exc()
            return []


# Backward-compatible re-export; association logic lives in association.py
from .association import associate_faces_with_bibs  # noqa: E402,F401
