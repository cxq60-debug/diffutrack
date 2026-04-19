import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from torchvision import transforms
    HAS_TV = True
except ImportError:
    HAS_TV = False


class AppearanceEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, input_size: int = 128):
        super().__init__()
        self.input_size = input_size
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, embed_dim)
        self._transform = None

    @property
    def transform(self):
        if self._transform is None and HAS_TV:
            self._transform = transforms.Compose([
                transforms.Resize((self.input_size, self.input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        return self._transform

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.fc(self.features(x).flatten(1)), dim=-1)

    def encode_crops(self, crops: list) -> torch.Tensor:
        if not crops:
            return torch.empty(0, self.fc.out_features)
        tensors = []
        for crop in crops:
            if isinstance(crop, torch.Tensor):
                tensors.append(crop)
            elif isinstance(crop, np.ndarray):
                if HAS_TV and HAS_PIL:
                    img = Image.fromarray(crop)
                    tensors.append(self.transform(img))
                else:
                    t = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
                    t = F.interpolate(t.unsqueeze(0), size=(self.input_size, self.input_size),
                                      mode="bilinear", align_corners=False).squeeze(0)
                    tensors.append(t)
            elif HAS_PIL and isinstance(crop, Image.Image):
                tensors.append(self.transform(crop))
        batch = torch.stack(tensors)
        device = next(self.parameters()).device
        with torch.no_grad():
            return self.forward(batch.to(device))


def extract_crops(image: np.ndarray, boxes_xyxy: np.ndarray,
                  target_size: int = 128, padding_ratio: float = 0.1) -> list:
    H, W = image.shape[:2]
    crops = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        pad_w, pad_h = bw * padding_ratio, bh * padding_ratio
        cx1 = max(0, int(x1 - pad_w))
        cy1 = max(0, int(y1 - pad_h))
        cx2 = min(W, int(x2 + pad_w))
        cy2 = min(H, int(y2 + pad_h))
        crop = image[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        crops.append(crop)
    return crops


def load_frame_image(seq_dir: str, frame_id: int, img_subdir: str = "img1") -> Optional[np.ndarray]:
    img_dir = os.path.join(seq_dir, img_subdir)
    for ext in [".jpg", ".png"]:
        path = os.path.join(img_dir, f"{frame_id:06d}{ext}")
        if os.path.exists(path) and HAS_PIL:
            return np.array(Image.open(path).convert("RGB"))
    return None
