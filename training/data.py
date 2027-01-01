"""Single-glyph CJK sampler for the v6 coarse classifier.

Glyphs are rasterized once per font into a small 32 x 32 bank, then every batch
picks a random font and applies a GPU mosaic. The crop follows the training
contract: x = pen start, y = baseline - 0.86 * size, side = size, resampled to
32 x 32. Ink is 0 paper / 1 full ink.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_SIZE = 32
RENDER_SIZE = 48
PAD = 12
BLOCK_TABLE = 1024
EXCLUDED_FONT_NAMES = ("pingfangsc", "vivo", "simsun")


def _font_candidates(root: Path) -> list[Path]:
    fonts = root / "fonts"
    preferred = [
        fonts / "NotoSansCJKsc-Regular.otf",
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        fonts / "HarmonyOS_Sans_Regular.ttf",
        fonts / "AlibabaPuHuiTi-3-55-Regular.ttf",
        fonts / "OPPOSans-Regular.ttf",
        fonts / "OPPOSans4-Regular.ttf",
        fonts / "WeChatSansStd-Regular.ttf",
        fonts / "NotoSans-Regular.ttf",
    ]
    picked: list[Path] = []
    for path in preferred:
        if not path.is_file():
            continue
        name = path.name.lower()
        if any(bad in name for bad in EXCLUDED_FONT_NAMES):
            continue
        if path not in picked:
            picked.append(path)
    return picked


def _coverage(path: Path, charset: str) -> np.ndarray:
    """Per-char glyph availability from the font cmap, not from blank pixels."""
    from unmosaic.raster import _get_ft_face

    face = _get_ft_face(str(Path(path).resolve()))
    return np.asarray([face.get_char_index(ord(ch)) != 0 for ch in charset], dtype=bool)


def _tile(sprites: np.ndarray, base_y: int, x_pad: int, size: int) -> torch.Tensor:
    """Crop x = pen start, y = baseline - 0.86 * size, side = size, then 32 x 32."""
    y0 = int(round(base_y - 0.86 * size))
    x0 = int(x_pad)
    tiles = sprites[:, y0 : y0 + size, x0 : x0 + size]
    out = torch.from_numpy(np.ascontiguousarray(tiles, dtype=np.float32)).unsqueeze(1)
    if size != IMAGE_SIZE:
        out = F.interpolate(out, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
    return out.clamp_(0.0, 1.0)


def sample_mix(n: int, *, device, generator=None) -> torch.Tensor:
    """Per-sample blend: 20% pure point, 30% pure block mean, rest mean-biased."""
    return sample_mix_plan(n, device=device, generator=generator)[0]


def sample_mix_plan(n: int, *, device, generator=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample blend plus a per-block snap chance, negative when the blend applies.

    20% pure point, 30% pure block mean, 30% pick mean or point per block with a
    sample-specific chance, and 20% stay mean-biased blends inside ``[0, 0.5)``.
    """
    kind = torch.rand(n, device=device, generator=generator)
    draw = torch.rand(n, device=device, generator=generator)
    chance = 0.1 + 0.8 * torch.rand(n, device=device, generator=generator)
    mix = torch.where(kind < 0.2, torch.ones_like(draw), torch.where(kind < 0.5, torch.zeros_like(draw), draw * 0.5))
    block_prob = torch.where((kind >= 0.5) & (kind < 0.8), chance, torch.full_like(chance, -1.0))
    return mix, block_prob


def mosaic(
    images: torch.Tensor,
    widths: torch.Tensor,
    phase_y: torch.Tensor,
    phase_x: torch.Tensor,
    shift_y: torch.Tensor,
    shift_x: torch.Tensor,
    mix: torch.Tensor,
    *,
    block_prob: torch.Tensor | None = None,
    noise: float = 0.0,
    generator=None,
) -> torch.Tensor:
    """Quantize ink into blocks aligned to x0 = ((x + phase) // w) * w - phase."""
    n = images.shape[0]
    dev = images.device
    w = widths.reshape(n, 1, 1, 1).to(torch.long)
    ph_y = phase_y.reshape(n, 1, 1, 1).to(torch.long)
    ph_x = phase_x.reshape(n, 1, 1, 1).to(torch.long)
    sh_y = shift_y.reshape(n, 1, 1, 1).to(torch.long)
    sh_x = shift_x.reshape(n, 1, 1, 1).to(torch.long)
    wt = w.to(images.dtype)

    padded = F.pad(images, (PAD, PAD, PAD, PAD), mode="constant", value=0.0)
    hp, wp = padded.shape[2], padded.shape[3]
    cum = F.pad(padded, (1, 0, 1, 0)).cumsum(2).cumsum(3).reshape(n, (hp + 1) * (wp + 1))

    rows = torch.arange(IMAGE_SIZE, device=dev).reshape(1, 1, IMAGE_SIZE, 1)
    cols = torch.arange(IMAGE_SIZE, device=dev).reshape(1, 1, 1, IMAGE_SIZE)
    by = (rows + ph_y) // w
    bx = (cols + ph_x) // w
    y0 = torch.minimum((by * w - ph_y + PAD + sh_y).clamp_min(0), (hp - w).expand(n, 1, 1, 1))
    x0 = torch.minimum((bx * w - ph_x + PAD + sh_x).clamp_min(0), (wp - w).expand(n, 1, 1, 1))
    y1 = torch.minimum(y0 + w, torch.full_like(y0, hp))
    x1 = torch.minimum(x0 + w, torch.full_like(x0, wp))

    def corners(yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
        return cum.gather(1, (yy * (wp + 1) + xx).reshape(n, -1)).reshape(n, 1, IMAGE_SIZE, IMAGE_SIZE)

    mean_img = (corners(y1, x1) - corners(y0, x1) - corners(y1, x0) + corners(y0, x0)) / (wt * wt)

    block = (by * IMAGE_SIZE + bx).clamp(0, BLOCK_TABLE - 1).reshape(n, -1)
    table = torch.rand(n, BLOCK_TABLE, 2, device=dev, generator=generator)
    jy = (table[:, :, 0].gather(1, block) * wt.reshape(n, 1)).to(torch.long).reshape(n, 1, IMAGE_SIZE, IMAGE_SIZE)
    jx = (table[:, :, 1].gather(1, block) * wt.reshape(n, 1)).to(torch.long).reshape(n, 1, IMAGE_SIZE, IMAGE_SIZE)
    py = torch.minimum(y0 + jy, torch.full_like(y0, hp - 1))
    px = torch.minimum(x0 + jx, torch.full_like(x0, wp - 1))
    point_img = padded.reshape(n, -1).gather(1, (py * wp + px).reshape(n, -1)).reshape(n, 1, IMAGE_SIZE, IMAGE_SIZE)

    weight = mix.reshape(n, 1, 1, 1).to(images.dtype)
    if block_prob is not None:
        roll = torch.rand(n, BLOCK_TABLE, device=dev, generator=generator).gather(1, block)
        chance = block_prob.reshape(n, 1, 1, 1).to(images.dtype)
        weight = torch.where(chance >= 0, (roll.reshape(n, 1, IMAGE_SIZE, IMAGE_SIZE) < chance.clamp_min(0)).to(images.dtype), weight)
    out = torch.lerp(mean_img, point_img, weight)
    if noise > 0.0:
        out = out + torch.randn(n, 1, IMAGE_SIZE, IMAGE_SIZE, device=dev, generator=generator) * float(noise)
    return out.clamp_(0.0, 1.0)


def _paste_neighbors(images, others, hit, left, width):
    """Overlay each neighbour glyph flush against the left or right edge band.

    ``hit`` marks the polluted samples, ``left`` picks the side and ``width`` the
    band in pixels. Only the outermost columns move, so no ink appears above or
    below the glyph.
    """
    n, dev = images.shape[0], images.device
    cols = torch.arange(IMAGE_SIZE, device=dev).reshape(1, 1, 1, IMAGE_SIZE).expand(n, 1, IMAGE_SIZE, IMAGE_SIZE)
    span = width.reshape(n, 1, 1, 1).expand_as(cols)
    touch = left.reshape(n, 1, 1, 1).expand_as(cols)
    src = torch.where(touch, cols + IMAGE_SIZE - span, cols - IMAGE_SIZE + span).clamp_(0, IMAGE_SIZE - 1)
    keep = hit.reshape(n, 1, 1, 1).expand_as(cols) & torch.where(touch, cols < span, cols >= IMAGE_SIZE - span)
    return torch.where(keep, others.gather(3, src), images)


class GlyphSampler:
    """Random single-glyph mosaic sampler shared by training and evaluation."""

    def __init__(self, charset: str, device, seed: int = 0, root: Path | None = None) -> None:
        self.charset = "".join(dict.fromkeys(charset))
        if not self.charset:
            raise ValueError("charset is empty")
        self.device = torch.device(device)
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
        self._cpu_gen = torch.Generator().manual_seed(int(seed))
        try:
            self._aug_gen = torch.Generator(device=self.device.type).manual_seed(int(seed) + 1)
        except (RuntimeError, TypeError):
            self._aug_gen = torch.Generator().manual_seed(int(seed) + 1)
        self.fonts = self._discover_fonts()
        self.bank, self.valid = self._build_bank()
        self.bank = self.bank.to(self.device)
        self.valid = self.valid.to(self.device)

    def _discover_fonts(self) -> list[Path]:
        found = []
        for path in _font_candidates(self.root):
            try:
                if bool(_coverage(path, "\u56fd\u4e2d").all()):
                    found.append(path)
            except Exception:
                continue
        if not found:
            raise RuntimeError("no usable CJK font found for GlyphSampler")
        return found

    def _build_bank(self) -> tuple[torch.Tensor, torch.Tensor]:
        from unmosaic.raster import render_sprite_bank

        banks, valids = [], []
        for path in self.fonts:
            sprites, _adv, _grad, _h, _w, base_y, x_pad = render_sprite_bank(path, RENDER_SIZE, self.charset)
            banks.append(_tile(sprites, base_y, x_pad, RENDER_SIZE))
            valids.append(torch.from_numpy(_coverage(path, self.charset)))
        bank = torch.stack(banks)  # [F, N, 1, 32, 32]
        valid = torch.stack(valids)  # [F, N]
        missing = ~valid.any(dim=0)
        if bool(missing.any()):
            lost = "".join(self.charset[i] for i in torch.nonzero(missing).flatten().tolist()[:16])
            raise RuntimeError(
                f"{int(missing.sum())} charset chars have no glyph in any of {len(self.fonts)} fonts: {lost!r}"
            )
        bank = bank.masked_fill(~valid[:, :, None, None, None], 0.0)
        return bank.contiguous(), valid.contiguous()

    def _pick(self, labels: torch.Tensor) -> torch.Tensor:
        """Draw one glyph per label from a random font that covers it."""
        scores = torch.rand(len(self.fonts), labels.shape[0], device=self.device, generator=self._aug_gen)
        scores = scores.masked_fill(~self.valid[:, labels], -1.0)
        return self.bank[scores.argmax(dim=0), labels]

    def _pollute_edges(self, images: torch.Tensor) -> torch.Tensor:
        """Press a random other glyph flush against the left or right edge."""
        n, dev, gen = images.shape[0], self.device, self._aug_gen
        hit = torch.rand(n, device=dev, generator=gen) < 0.25
        left = torch.rand(n, device=dev, generator=gen) < 0.5
        width = torch.randint(1, 4, (n,), device=dev, generator=gen)
        labels = torch.randint(0, len(self.charset), (n,), generator=self._cpu_gen).to(dev)
        return _paste_neighbors(images, self._pick(labels), hit, left, width)

    def _augment(self, images: torch.Tensor) -> torch.Tensor:
        n = images.shape[0]
        dev = self.device
        gen = self._aug_gen
        gain = 0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=dev, generator=gen)
        images = self._pollute_edges((images * gain).clamp_(0.0, 1.0))
        widths = (3 + (torch.rand(n, device=dev, generator=gen) ** 1.4 * 8).floor().to(torch.long)).clamp(3, 10)
        phase_y = (torch.rand(n, device=dev, generator=gen) * widths.to(images.dtype)).to(torch.long)
        phase_x = (torch.rand(n, device=dev, generator=gen) * widths.to(images.dtype)).to(torch.long)
        shift_y = torch.randint(-2, 3, (n,), device=dev, generator=gen) + torch.randint(-1, 2, (n,), device=dev, generator=gen)
        shift_x = torch.randint(-2, 3, (n,), device=dev, generator=gen) + torch.randint(-1, 2, (n,), device=dev, generator=gen)
        mix, block_prob = sample_mix_plan(n, device=dev, generator=gen)
        return mosaic(
            images, widths, phase_y, phase_x, shift_y, shift_x, mix, block_prob=block_prob, noise=0.02, generator=gen
        )

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return freshly mosaicked images and their charset labels on device."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        labels = torch.randint(0, len(self.charset), (batch_size,), generator=self._cpu_gen).to(self.device)
        return self._augment(self._pick(labels)), labels.to(torch.long)
