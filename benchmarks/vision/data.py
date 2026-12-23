"""Vision datasets (ImageNette v2, Galaxy10 DECaLS) and DINO-style multi-crop transforms."""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.common.artifacts import ensure_url_file, get_cache_dir

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

IMAGENETTE_V2_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
GALAXY10_HF_REPO = "matthieulel/galaxy10_decals"
GALAXY10_EXPECTED_TRAIN = 15_962
GALAXY10_EXPECTED_TEST = 1_774


@dataclass(frozen=True)
class VisionAugConfig:
    """DINO-style multi-crop augmentation config matching VISReg small-dataset recipe."""

    n_global: int = 4
    n_local: int = 0
    global_img_size: int = 128
    local_img_size: int = 64
    global_scale: tuple[float, float] = (0.08, 1.0)
    local_scale: tuple[float, float] = (0.05, 0.3)
    hflip_p: float = 0.5
    color_jitter_p: float = 0.8
    cj_brightness: float = 0.8
    cj_contrast: float = 0.8
    cj_saturation: float = 0.8
    cj_hue: float = 0.2
    grayscale_p: float = 0.2
    blur_p: float = 0.5
    blur_kernel_size: int = 9
    blur_sigma: tuple[float, float] = (0.1, 2.0)
    solarize_p: float = 0.2
    solarize_threshold: float = 0.5


class MultiCropTransform:
    """Picklable multi-crop transform (safe under ``spawn`` DataLoader workers)."""

    def __init__(self, n_global: int, n_local: int, g_tf: Any, l_tf: Any | None) -> None:
        self.n_global = int(n_global)
        self.n_local = int(n_local)
        self.g_tf = g_tf
        self.l_tf = l_tf

    def __call__(self, img: Any) -> Any:
        crops = [self.g_tf(img) for _ in range(self.n_global)]
        if self.l_tf is not None:
            crops.extend(self.l_tf(img) for _ in range(self.n_local))
        h0, w0 = int(crops[0].shape[-2]), int(crops[0].shape[-1])
        if all(int(c.shape[-2]) == h0 and int(c.shape[-1]) == w0 for c in crops):
            return torch.stack(crops, dim=0)
        return crops


def build_multicrop_transform(cfg: VisionAugConfig) -> MultiCropTransform:
    """Full CPU multi-crop transform returning ``[V, 3, H, W]``."""
    from torchvision.transforms import v2
    from torchvision.transforms.v2 import InterpolationMode

    def _shared_aug() -> Any:
        return v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.RandomHorizontalFlip(p=cfg.hflip_p),
                v2.RandomApply(
                    [
                        v2.ColorJitter(
                            brightness=cfg.cj_brightness,
                            contrast=cfg.cj_contrast,
                            saturation=cfg.cj_saturation,
                            hue=cfg.cj_hue,
                        )
                    ],
                    p=cfg.color_jitter_p,
                ),
                v2.RandomGrayscale(p=cfg.grayscale_p),
                v2.RandomApply(
                    [v2.GaussianBlur(kernel_size=cfg.blur_kernel_size, sigma=cfg.blur_sigma)],
                    p=cfg.blur_p,
                ),
                v2.RandomApply(
                    [v2.RandomSolarize(threshold=cfg.solarize_threshold)],
                    p=cfg.solarize_p,
                ),
                v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    g_tf = v2.Compose(
        [
            v2.RandomResizedCrop(
                cfg.global_img_size, scale=cfg.global_scale, interpolation=InterpolationMode.BICUBIC
            ),
            _shared_aug(),
        ]
    )
    l_tf = (
        v2.Compose(
            [
                v2.RandomResizedCrop(
                    cfg.local_img_size, scale=cfg.local_scale, interpolation=InterpolationMode.BICUBIC
                ),
                _shared_aug(),
            ]
        )
        if cfg.n_local > 0
        else None
    )
    return MultiCropTransform(cfg.n_global, cfg.n_local, g_tf, l_tf)


def build_crop_only_multicrop_transform(cfg: VisionAugConfig) -> MultiCropTransform:
    """CPU crop+flip transform returning uint8 ``[V, 3, H, W]`` for batched GPU aug."""
    from torchvision.transforms import v2
    from torchvision.transforms.v2 import InterpolationMode

    g_tf = v2.Compose(
        [
            v2.RandomResizedCrop(
                cfg.global_img_size, scale=cfg.global_scale, interpolation=InterpolationMode.BICUBIC
            ),
            v2.RandomHorizontalFlip(p=cfg.hflip_p),
            v2.ToImage(),
        ]
    )
    l_tf = (
        v2.Compose(
            [
                v2.RandomResizedCrop(
                    cfg.local_img_size, scale=cfg.local_scale, interpolation=InterpolationMode.BICUBIC
                ),
                v2.RandomHorizontalFlip(p=cfg.hflip_p),
                v2.ToImage(),
            ]
        )
        if cfg.n_local > 0
        else None
    )
    return MultiCropTransform(cfg.n_global, cfg.n_local, g_tf, l_tf)


def _rgb_to_hsv(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    maxc = rgb.max(dim=1).values
    minc = rgb.min(dim=1).values
    v = maxc
    deltac = maxc - minc
    s = torch.where(maxc > 0.0, deltac / maxc.clamp_min(1e-7), torch.zeros_like(maxc))
    rc = (maxc - r) / deltac.clamp_min(1e-7)
    gc = (maxc - g) / deltac.clamp_min(1e-7)
    bc = (maxc - b) / deltac.clamp_min(1e-7)
    h = torch.where(r == maxc, bc - gc, torch.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(deltac > 1e-7, (h / 6.0) % 1.0, torch.zeros_like(h))
    return h, s, v


def _hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h6 = (h % 1.0) * 6.0
    i = torch.floor(h6).long() % 6
    f = h6 - torch.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.stack([r, g, b], dim=1)


class BatchedGPUVisionAug:
    """Per-sample vectorized GPU color/grayscale/blur/solarize/normalize."""

    def __init__(self, cfg: VisionAugConfig, device: torch.device | str) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.gray_w = torch.tensor((0.2989, 0.5870, 0.1140), device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        k = int(cfg.blur_kernel_size)
        self.blur_pad = k // 2
        self.blur_grid = torch.arange(-self.blur_pad, self.blur_pad + 1, device=self.device, dtype=torch.float32).view(1, k)

    @staticmethod
    def _rand_mask(n: int, p: float, device: torch.device) -> torch.Tensor:
        return torch.rand(n, 1, 1, 1, device=device) < float(p)

    def __call__(self, vs: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        with torch.no_grad():
            bsz, n_views, ch, h, w = vs.shape
            n = bsz * n_views
            x = vs.reshape(n, ch, h, w).to(device=self.device, dtype=torch.float32, non_blocking=True)
            if vs.dtype == torch.uint8:
                x = x.mul_(1.0 / 255.0)

            m_cj = self._rand_mask(n, self.cfg.color_jitter_p, self.device)
            if bool(m_cj.any()):
                xc = x
                for op in torch.randperm(4).tolist():
                    if op == 0 and self.cfg.cj_brightness > 0:
                        lo, hi = max(0.0, 1.0 - self.cfg.cj_brightness), 1.0 + self.cfg.cj_brightness
                        fac = torch.empty(n, 1, 1, 1, device=self.device).uniform_(lo, hi)
                        xc = (xc * fac).clamp_(0.0, 1.0)
                    elif op == 1 and self.cfg.cj_contrast > 0:
                        lo, hi = max(0.0, 1.0 - self.cfg.cj_contrast), 1.0 + self.cfg.cj_contrast
                        fac = torch.empty(n, 1, 1, 1, device=self.device).uniform_(lo, hi)
                        gmean = (xc * self.gray_w).sum(dim=1, keepdim=True).mean(dim=(2, 3), keepdim=True)
                        xc = (xc * fac + (1.0 - fac) * gmean).clamp_(0.0, 1.0)
                    elif op == 2 and self.cfg.cj_saturation > 0:
                        lo, hi = max(0.0, 1.0 - self.cfg.cj_saturation), 1.0 + self.cfg.cj_saturation
                        fac = torch.empty(n, 1, 1, 1, device=self.device).uniform_(lo, hi)
                        gray = (xc * self.gray_w).sum(dim=1, keepdim=True)
                        xc = (xc * fac + (1.0 - fac) * gray).clamp_(0.0, 1.0)
                    elif op == 3 and self.cfg.cj_hue > 0:
                        dh = torch.empty(n, 1, 1, device=self.device).uniform_(-self.cfg.cj_hue, self.cfg.cj_hue)
                        hh, ss, vv = _rgb_to_hsv(xc)
                        xc = _hsv_to_rgb((hh + dh) % 1.0, ss, vv).clamp_(0.0, 1.0)
                x = torch.where(m_cj, xc, x)

            m_gs = self._rand_mask(n, self.cfg.grayscale_p, self.device)
            if bool(m_gs.any()):
                gray = (x * self.gray_w).sum(dim=1, keepdim=True).expand_as(x)
                x = torch.where(m_gs, gray, x)

            m_bl = self._rand_mask(n, self.cfg.blur_p, self.device).view(n)
            bl_idx = m_bl.nonzero(as_tuple=False).squeeze(-1)
            if bl_idx.numel() > 0:
                xb = x.index_select(0, bl_idx)
                m_cnt = xb.shape[0]
                sigmas = torch.empty(m_cnt, 1, device=self.device).uniform_(
                    self.cfg.blur_sigma[0], self.cfg.blur_sigma[1]
                )
                k1d = torch.exp(-0.5 * (self.blur_grid / sigmas) ** 2)
                k1d = k1d / k1d.sum(dim=1, keepdim=True)
                kw_h = k1d.unsqueeze(1).expand(m_cnt, 3, -1).reshape(m_cnt * 3, 1, 1, -1)
                kw_v = k1d.unsqueeze(1).expand(m_cnt, 3, -1).reshape(m_cnt * 3, 1, -1, 1)
                xb_g = xb.reshape(1, m_cnt * 3, h, w)
                xb_g = F.conv2d(xb_g, kw_h, padding=(0, self.blur_pad), groups=m_cnt * 3)
                xb_g = F.conv2d(xb_g, kw_v, padding=(self.blur_pad, 0), groups=m_cnt * 3)
                x = x.clone()
                x.index_copy_(0, bl_idx, xb_g.reshape(m_cnt, 3, h, w))

            m_sol = self._rand_mask(n, self.cfg.solarize_p, self.device)
            if bool(m_sol.any()):
                sol = torch.where(x >= float(self.cfg.solarize_threshold), 1.0 - x, x)
                x = torch.where(m_sol, sol, x)

            x = (x - self.mean) / self.std
            return x.reshape(bsz, n_views, ch, h, w)


def build_eval_transform(img_size: int = 128) -> Any:
    """Deterministic evaluation transform (Resize bilinear + CenterCrop + ImageNet Normalize)."""
    from torchvision.transforms import v2

    return v2.Compose(
        [
            v2.Resize(int(img_size)),
            v2.CenterCrop(int(img_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class RamCachedImageFolderDataset:
    """ImageFolder wrapper optionally caching compressed image bytes in RAM."""

    def __init__(
        self,
        root: str | Path,
        *,
        transform: Any,
        preload_bytes: bool = True,
        shared_bytes: list[bytes] | None = None,
        unsqueeze_view_dim: bool = False,
        return_index: bool = False,
    ) -> None:
        from torchvision.datasets import ImageFolder

        root_path = Path(root)
        if not root_path.is_dir():
            raise FileNotFoundError(f"Vision dataset split directory not found: {root_path}")
        folder = ImageFolder(str(root_path))
        self.classes: list[str] = list(folder.classes)
        self.class_to_idx: dict[str, int] = dict(folder.class_to_idx)
        self.num_classes: int = len(self.classes)
        self.samples: list[tuple[str, int]] = list(folder.samples)
        self.rel_paths: list[str] = [Path(p).relative_to(root_path).as_posix() for p, _ in self.samples]
        self.labels: list[int] = [int(lbl) for _, lbl in self.samples]
        self.transform = transform
        self.unsqueeze_view_dim = bool(unsqueeze_view_dim)
        self.return_index = bool(return_index)
        self._raw_bytes: list[bytes] | None = None
        if shared_bytes is not None:
            if len(shared_bytes) != len(self.samples):
                raise ValueError(f"shared_bytes length {len(shared_bytes)} != dataset length {len(self.samples)}")
            self._raw_bytes = shared_bytes
        elif preload_bytes:
            self._raw_bytes = [Path(p).read_bytes() for p, _ in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        from PIL import Image

        if self._raw_bytes is not None:
            with Image.open(io.BytesIO(self._raw_bytes[idx])) as im:
                img = im.convert("RGB")
        else:
            path, _ = self.samples[idx]
            with Image.open(path) as im:
                img = im.convert("RGB")
        x = self.transform(img)
        if self.unsqueeze_view_dim:
            x = x.unsqueeze(0)
        if self.return_index:
            return x, self.labels[idx], idx
        return x, self.labels[idx]


class SyntheticVisionDataset:
    """Deterministic class-structured synthetic RGB dataset for CPU smoke tests."""

    def __init__(
        self,
        *,
        n_samples: int = 64,
        num_classes: int = 4,
        img_size: int = 32,
        seed: int = 0,
        transform: Any,
        unsqueeze_view_dim: bool = False,
        return_index: bool = False,
    ) -> None:
        from PIL import Image

        rng = np.random.default_rng(seed)
        self.num_classes = int(num_classes)
        self.classes = [f"class_{c}" for c in range(self.num_classes)]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.rel_paths = [f"class_{i % self.num_classes}/{i:05d}.png" for i in range(int(n_samples))]
        self.transform = transform
        self.unsqueeze_view_dim = bool(unsqueeze_view_dim)
        self.return_index = bool(return_index)
        self._images: list[Any] = []
        self.labels: list[int] = []
        for i in range(int(n_samples)):
            cls = i % self.num_classes
            arr = rng.normal(loc=0.5, scale=0.12, size=(img_size, img_size, 3))
            arr[:, :, cls % 3] += 0.35 if (cls < 3) else -0.25
            if cls == 3:
                arr[: img_size // 2, :, 0] += 0.3
                arr[img_size // 2 :, :, 2] += 0.3
            arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            self._images.append(Image.fromarray(arr_u8, mode="RGB"))
            self.labels.append(cls)

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        x = self.transform(self._images[idx])
        if self.unsqueeze_view_dim:
            x = x.unsqueeze(0)
        if self.return_index:
            return x, self.labels[idx], idx
        return x, self.labels[idx]


def ensure_vision_dataset(
    dataset_name: str,
    *,
    cache_dir: str | Path | None = None,
    offline: bool = False,
) -> tuple[Path, Path]:
    """Download/extract ImageNette v2 or Galaxy10 DECaLS into cache and return (train, test) dirs."""
    base = get_cache_dir(cache_dir) / "vision"
    key = dataset_name.lower().strip()

    if key == "imagenette":
        root = base / "imagenette2-160"
        train_dir, val_dir = root / "train", root / "val"
        if train_dir.is_dir() and val_dir.is_dir():
            return train_dir, val_dir
        tgz_path = ensure_url_file(IMAGENETTE_V2_URL, base / "imagenette2-160.tgz", offline=offline)
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extractall(base, filter="data")
        return train_dir, val_dir

    if key == "galaxy10":
        root = base / "galaxy10_decals"
        ready_path = root / "ready.json"
        if ready_path.is_file():
            meta = json.loads(ready_path.read_text())
            if (
                meta["splits"]["train"]["n_samples"] == GALAXY10_EXPECTED_TRAIN
                and meta["splits"]["test"]["n_samples"] == GALAXY10_EXPECTED_TEST
            ):
                return root / "train", root / "test"
        if offline:
            raise FileNotFoundError(f"Offline mode enabled and Galaxy10 not prepared in {root}")
        from datasets import load_dataset

        ds = load_dataset(GALAXY10_HF_REPO)
        summary: dict[str, Any] = {"source": GALAXY10_HF_REPO, "splits": {}}
        for split_name in ("train", "test"):
            split_ds = ds[split_name]
            counts: dict[str, int] = {}
            for idx, row in enumerate(split_ds):
                lbl = int(row["label"])
                counts[str(lbl)] = counts.get(str(lbl), 0) + 1
                cls_dir = root / split_name / f"class_{lbl:02d}"
                cls_dir.mkdir(parents=True, exist_ok=True)
                img = row["image"].convert("RGB")
                img.save(cls_dir / f"{idx:05d}.png")
            summary["splits"][split_name] = {"n_samples": len(split_ds), "class_counts": counts}
        if (
            summary["splits"]["train"]["n_samples"] != GALAXY10_EXPECTED_TRAIN
            or summary["splits"]["test"]["n_samples"] != GALAXY10_EXPECTED_TEST
        ):
            raise RuntimeError(
                f"Unexpected Galaxy10 split sizes: {summary['splits']} "
                f"(expected {GALAXY10_EXPECTED_TRAIN}/{GALAXY10_EXPECTED_TEST})"
            )
        ready_path.write_text(json.dumps(summary, indent=2) + "\n")
        return root / "train", root / "test"

    raise ValueError(f"Unsupported dataset_name={dataset_name!r}; expected 'imagenette' or 'galaxy10'")
