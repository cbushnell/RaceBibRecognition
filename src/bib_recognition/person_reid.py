"""
Person detection and full-body re-identification embeddings.

- PersonDetector: torchvision Faster R-CNN (COCO) restricted to the "person" class.
- ReIDEmbedder: OSNet x1.0 trained on MSMT17, producing L2-normalized 512-d body embeddings.

Body embeddings capture clothing/appearance, so they are only meaningful within a single
race/session -- which matches how RunnerGallery is used (rebuilt per directory run).
"""

import numpy as np
import torch
from PIL import Image

from .device import torch_device
from .models.osnet import osnet_x1_0

OSNET_REPO = "kaiyangzhou/osnet"
OSNET_FILE = ("osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_"
              "b64_fb10_softmax_labelsmooth_flip_jitter.pth")

COCO_PERSON_LABEL = 1
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _detector_device():
    # torchvision detection ops are unreliable on MPS; use CUDA or CPU for the detector.
    return "cuda" if torch_device() == "cuda" else "cpu"


class PersonDetector:
    """Detects people and returns [x, y, w, h] boxes with confidences."""

    def __init__(self, min_confidence=0.6, max_side=1333):
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
        )

        self.device = _detector_device()
        print(f"Loading person detection model (device: {self.device})...")
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=min_confidence)
        self.model.eval().to(self.device)
        self.min_confidence = min_confidence
        self.max_side = max_side

    @torch.inference_mode()
    def detect(self, image):
        """
        Args:
            image: PIL Image (RGB)

        Returns:
            List of {'bbox': [x, y, w, h], 'confidence': float}
        """
        img = image.convert("RGB")
        # Downscale large photos before inference; the model resizes internally anyway.
        scale = min(1.0, self.max_side / max(img.size))
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)

        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([tensor])[0]

        people = []
        for box, label, score in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(),
                                     out["scores"].cpu().numpy()):
            if label != COCO_PERSON_LABEL or score < self.min_confidence:
                continue
            x1, y1, x2, y2 = (box / scale).astype(int).tolist()
            people.append({"bbox": [x1, y1, x2 - x1, y2 - y1], "confidence": float(score)})
        return people


def load_osnet(device):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(OSNET_REPO, OSNET_FILE)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items() if "classifier" not in k}

    model = osnet_x1_0()
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("classifier")]
    if missing or unexpected:
        raise RuntimeError(f"OSNet checkpoint mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.eval().to(device)


class ReIDEmbedder:
    """Extracts body appearance embeddings for person crops."""

    def __init__(self, input_size=(256, 128), batch_size=32):
        self.device = torch_device()
        print(f"Loading person ReID model OSNet x1.0/MSMT17 (device: {self.device})...")
        self.model = load_osnet(self.device)
        self.input_size = input_size  # (height, width)
        self.batch_size = batch_size

    def _preprocess(self, crops):
        h, w = self.input_size
        arrays = [np.asarray(c.convert("RGB").resize((w, h), Image.BILINEAR)) for c in crops]
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().div(255)
        return (batch - _IMAGENET_MEAN) / _IMAGENET_STD

    @torch.inference_mode()
    def embed(self, image, boxes):
        """
        Args:
            image: PIL Image
            boxes: list of [x, y, w, h]

        Returns:
            List of embeddings (list[float], L2-normalized), one per box
        """
        if not boxes:
            return []
        crops = []
        for x, y, w, h in boxes:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(image.width, x + w), min(image.height, y + h)
            crops.append(image.crop((x1, y1, max(x2, x1 + 1), max(y2, y1 + 1))))

        feats = []
        for i in range(0, len(crops), self.batch_size):
            batch = self._preprocess(crops[i:i + self.batch_size]).to(self.device)
            feats.append(torch.nn.functional.normalize(self.model(batch), dim=1).cpu())
        return torch.cat(feats).numpy().tolist()
