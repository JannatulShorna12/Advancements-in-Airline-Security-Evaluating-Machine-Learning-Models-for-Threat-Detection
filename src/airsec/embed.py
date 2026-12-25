"""Frozen ImageNet-pretrained CNN features for each X-ray scan.

Every image is fitted into a fixed canvas without cropping (aspect ratio kept,
border-coloured padding). Features are averaged over flips, since a scanned
object can lie in any orientation. Encoder weights are never updated.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Collection (pp. 88-89): the source of the 30 input features. Their first
    30 principal components (preprocess.py) take the place of the paper's 30
    tabular columns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def to_rgb(path: Path) -> Image.Image:
    """8-bit RGB view of a scan. 16-bit channels are stretched to their 0.5-99.5 percentiles."""
    with Image.open(path) as img:
        img.load()
        if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(img, dtype=np.float32)
            lo, hi = np.percentile(arr, (0.5, 99.5))
            arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
            return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        return img.convert("RGB")


def fit_pad(img: Image.Image, height: int = SIZE, width: int | None = None) -> Image.Image:
    """Resize to fit a height x width canvas without cropping; pad with the scan's border colour."""
    width = width or height
    w, h = img.size
    scale = min(height / h, width / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = img.resize((nw, nh), Image.Resampling.BILINEAR)
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))
    canvas = Image.new("RGB", (width, height), fill)
    canvas.paste(small, ((width - nw) // 2, (height - nh) // 2))
    return canvas


def image_info(paths: list[Path]) -> dict:
    modes, sizes = {}, set()
    for path in paths:
        with Image.open(path) as img:
            modes[img.mode] = modes.get(img.mode, 0) + 1
            sizes.add(img.size)
    widths = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]
    return dict(modes=modes, unique_sizes=len(sizes), width_range=[min(widths), max(widths)],
                height_range=[min(heights), max(heights)])


class Backbone:
    """Pooled features from a frozen pretrained network."""

    def __init__(self, arch: str, device: str, height: int = SIZE, width: int = SIZE, pool: str = "avg"):
        import torch
        import torch.nn.functional as F
        self.device, self.size = device, (height, width)
        if arch == "densenet201":
            import torchvision
            model = torchvision.models.densenet201(weights=torchvision.models.DenseNet201_Weights.IMAGENET1K_V1)

            def forward(x):
                maps = F.relu(model.features(x))
                avg = F.adaptive_avg_pool2d(maps, 1).flatten(1)  # 1,920
                if pool == "avg":
                    return avg
                return torch.cat([avg, F.adaptive_max_pool2d(maps, 1).flatten(1)], 1)  # 3,840
        elif arch == "dinov2_vitb14":
            model = self._dinov2((height, width))
            prefix = getattr(model, "num_prefix_tokens", 1)

            def forward(x):
                tokens = model.forward_features(x)
                if isinstance(tokens, dict):  # torch.hub implementation
                    cls, patches = tokens["x_norm_clstoken"], tokens["x_norm_patchtokens"]
                else:
                    cls, patches = tokens[:, 0], tokens[:, prefix:]
                parts = [cls, patches.mean(1)]  # 1,536
                if pool == "clsmeanmax":
                    parts.append(patches.amax(1))  # 2,304
                return torch.cat(parts, 1)
        else:
            raise ValueError(f"unknown architecture {arch}")
        self.forward = forward
        self.model = model.eval().requires_grad_(False).to(device)

    @staticmethod
    def _dinov2(size):
        try:
            import timm
            return timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                     num_classes=0, img_size=size)
        except Exception as exc:
            print(f"timm DINOv2 unavailable ({exc}); trying torch.hub", flush=True)
            import torch
            return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")


class _Images:
    def __init__(self, paths, size):
        self.paths, self.size = list(paths), size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        arr = np.asarray(fit_pad(to_rgb(self.paths[i]), *self.size), dtype=np.float32) / 255
        return ((arr - MEAN) / STD).transpose(2, 0, 1).copy()


def embed_paths(paths: list[Path], backbone: Backbone, batch: int = 64, workers: int = 4,
                flips: int = 4) -> np.ndarray:
    import torch
    loader = torch.utils.data.DataLoader(_Images(paths, backbone.size), batch_size=batch,
                                         num_workers=workers, shuffle=False)
    use_amp = backbone.device.startswith("cuda")
    out = []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(backbone.device, non_blocking=True)
            views = (xb, xb.flip(-1), xb.flip(-2), xb.flip(-1).flip(-2))[:flips]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                feats = sum(backbone.forward(v).float() for v in views) / len(views)
            out.append(feats.cpu().numpy())
    return np.concatenate(out).astype(np.float32)
