"""Single-glyph CJK sampler for the coarse classifier.

Glyphs are rasterized once per font into a small bank, then every batch picks a
random font and applies a GPU mosaic. The crop follows the training contract:
x = pen start, y = baseline - 0.86 * size, side = size. Ink is 0 paper / 1 full
ink.

Real images mosaic at the source glyph size and only then shrink the frame, so
``native_sizes`` builds one bank per source size, mosaics at that size and
antialias-resamples to 32 x 32 afterwards. An empty ``native_sizes`` keeps the
older order, render at 48 px, crop, resample to 32, then mosaic.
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
STRENGTH_RANGE = (0.07, 0.29)
WIDTH_RANGE = (2, 9)
WIDTH_FLOOR = 2
MIXED_SNAP_CHANCE = 0.5
BLEND_SHARE = 0.06
EDGE_POLLUTION_CHANCE = 0.25
PHASE_Y_ALIGNED_SHARE = 0.75


def _font_candidates(root: Path) -> list[Path]:
    from unmosaic.paths import FONTS_DIR

    fonts = root / "fonts"
    preferred = [
        fonts / "NotoSansCJKsc-Regular.otf",
        FONTS_DIR / "msyh.ttc",
        FONTS_DIR / "msyhbd.ttc",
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


def _tile(sprites: np.ndarray, base_y: int, x_pad: int, size: int, out_size: int | None = IMAGE_SIZE) -> torch.Tensor:
    """Crop x = pen start, y = baseline - 0.86 * size, side = size."""
    y0 = int(round(base_y - 0.86 * size))
    x0 = int(x_pad)
    tiles = sprites[:, y0 : y0 + size, x0 : x0 + size]
    out = torch.from_numpy(np.ascontiguousarray(tiles, dtype=np.float32)).unsqueeze(1)
    if out_size is not None and size != out_size:
        out = F.interpolate(out, size=(out_size, out_size), mode="bilinear", align_corners=False, antialias=True)
    return out.clamp_(0.0, 1.0)


def sample_mix(n: int, *, device, generator=None) -> torch.Tensor:
    """Per-sample blend from the same plan ``GlyphSampler`` draws from."""
    return sample_mix_plan(n, device=device, generator=generator)[0]


def sample_mix_plan(n: int, *, device, generator=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample fill plus a per-block snap chance, negative when the blend applies.

    Synthesis paints one fill per line, so the draw mimics a whole line: block
    mean, a single sampled point, or a per-block coin flip between the two at
    ``MIXED_SNAP_CHANCE``. The remaining ``BLEND_SHARE`` keeps continuous
    mean-to-point blends so the coarse stage still sees partial fills.
    """
    kind = torch.rand(n, device=device, generator=generator)
    draw = torch.rand(n, device=device, generator=generator)
    share = (1.0 - BLEND_SHARE) / 3.0
    point_end = 2.0 * share
    mixed_end = 3.0 * share
    mix = torch.where(
        kind < share,
        torch.zeros_like(draw),
        torch.where(kind < point_end, torch.ones_like(draw), draw * 0.5),
    )
    block_prob = torch.where(
        (kind >= point_end) & (kind < mixed_end),
        torch.full_like(draw, MIXED_SNAP_CHANCE),
        torch.full_like(draw, -1.0),
    )
    return mix, block_prob


def sample_widths(n: int, *, device, generator=None, base_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Block width in source pixels for a glyph of ``base_size`` at 0.07..0.29 strength."""
    low, high = STRENGTH_RANGE
    draw = torch.rand(n, device=device, generator=generator) * (high - low) + low
    width = (draw * base_size).round().to(torch.long)
    ceiling = max(WIDTH_FLOOR, int(round(high * base_size)))
    return width.clamp(WIDTH_FLOOR, ceiling)


def sample_phase(n: int, widths: torch.Tensor, *, device, generator=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase of the block grid relative to the training crop.

    The source mosaic starts 0..3 px above the crop top, so an aligned grid needs
    ``phase_y == pad (mod width)``. A minority of samples draw a fully random
    vertical phase so the model does not depend on a known crop phase, and the
    horizontal phase stays uniform because the crop origin and the mosaic origin
    are the same column but a different multiple of the block width.
    """
    pad = torch.randint(0, 4, (n,), device=device, generator=generator)
    aligned = pad % widths
    free_y = (torch.rand(n, device=device, generator=generator) * widths.to(torch.float32)).to(torch.long)
    use_aligned = torch.rand(n, device=device, generator=generator) < PHASE_Y_ALIGNED_SHARE
    phase_y = torch.where(use_aligned, aligned, free_y)
    phase_x = (torch.rand(n, device=device, generator=generator) * widths.to(torch.float32)).to(torch.long)
    return phase_y, phase_x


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
    """Quantize ink into blocks aligned to x0 = ((x + phase) // w) * w - phase.

    The frame side is taken from ``images`` so a batch can be mosaicked at its
    native glyph size before it is resampled to 32 x 32.
    """
    n = images.shape[0]
    dev = images.device
    side = images.shape[-1]
    w = widths.reshape(n, 1, 1, 1).to(torch.long)
    ph_y = phase_y.reshape(n, 1, 1, 1).to(torch.long)
    ph_x = phase_x.reshape(n, 1, 1, 1).to(torch.long)
    sh_y = shift_y.reshape(n, 1, 1, 1).to(torch.long)
    sh_x = shift_x.reshape(n, 1, 1, 1).to(torch.long)
    wt = w.to(images.dtype)

    padded = F.pad(images, (PAD, PAD, PAD, PAD), mode="constant", value=0.0)
    hp, wp = padded.shape[2], padded.shape[3]
    cum = F.pad(padded, (1, 0, 1, 0)).cumsum(2).cumsum(3).reshape(n, (hp + 1) * (wp + 1))

    rows = torch.arange(side, device=dev).reshape(1, 1, side, 1)
    cols = torch.arange(side, device=dev).reshape(1, 1, 1, side)
    by = (rows + ph_y) // w
    bx = (cols + ph_x) // w
    y0 = torch.minimum((by * w - ph_y + PAD + sh_y).clamp_min(0), (hp - w).expand(n, 1, 1, 1))
    x0 = torch.minimum((bx * w - ph_x + PAD + sh_x).clamp_min(0), (wp - w).expand(n, 1, 1, 1))
    y1 = torch.minimum(y0 + w, torch.full_like(y0, hp))
    x1 = torch.minimum(x0 + w, torch.full_like(x0, wp))

    def corners(yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
        return cum.gather(1, (yy * (wp + 1) + xx).reshape(n, -1)).reshape(n, 1, side, side)

    mean_img = (corners(y1, x1) - corners(y0, x1) - corners(y1, x0) + corners(y0, x0)) / (wt * wt)

    table_blocks = side * side if side != IMAGE_SIZE else BLOCK_TABLE
    block = (by * side + bx).clamp(0, table_blocks - 1).reshape(n, -1)
    table = torch.rand(n, table_blocks, 2, device=dev, generator=generator)
    jy = (table[:, :, 0].gather(1, block) * wt.reshape(n, 1)).to(torch.long).reshape(n, 1, side, side)
    jx = (table[:, :, 1].gather(1, block) * wt.reshape(n, 1)).to(torch.long).reshape(n, 1, side, side)
    py = torch.minimum(y0 + jy, torch.full_like(y0, hp - 1))
    px = torch.minimum(x0 + jx, torch.full_like(x0, wp - 1))
    point_img = padded.reshape(n, -1).gather(1, (py * wp + px).reshape(n, -1)).reshape(n, 1, side, side)

    weight = mix.reshape(n, 1, 1, 1).to(images.dtype)
    if block_prob is not None:
        roll = torch.rand(n, table_blocks, device=dev, generator=generator).gather(1, block)
        chance = block_prob.reshape(n, 1, 1, 1).to(images.dtype)
        weight = torch.where(chance >= 0, (roll.reshape(n, 1, side, side) < chance.clamp_min(0)).to(images.dtype), weight)
    out = torch.lerp(mean_img, point_img, weight)
    if noise > 0.0:
        out = out + torch.randn(n, 1, side, side, device=dev, generator=generator) * float(noise)
    return out.clamp_(0.0, 1.0)


def _paste_neighbors(images, others, hit, left, width):
    """Overlay each neighbour glyph flush against the left or right edge band.

    ``hit`` marks the polluted samples, ``left`` picks the side and ``width`` the
    band in pixels. Only the outermost columns move, so no ink appears above or
    below the glyph.
    """
    n, dev, side = images.shape[0], images.device, images.shape[-1]
    cols = torch.arange(side, device=dev).reshape(1, 1, 1, side).expand(n, 1, side, side)
    span = width.reshape(n, 1, 1, 1).expand_as(cols)
    touch = left.reshape(n, 1, 1, 1).expand_as(cols)
    src = torch.where(touch, cols + side - span, cols - side + span).clamp_(0, side - 1)
    keep = hit.reshape(n, 1, 1, 1).expand_as(cols) & torch.where(touch, cols < span, cols >= side - span)
    return torch.where(keep, others.gather(3, src), images)


class GlyphSampler:
    """Random single-glyph mosaic sampler shared by training and evaluation."""

    def __init__(
        self,
        charset: str,
        device,
        seed: int = 0,
        root: Path | None = None,
        native_sizes: tuple[int, ...] | None = None,
        legacy_share: float = 0.25,
    ) -> None:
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
        self.native_sizes = tuple(sorted({int(size) for size in (native_sizes or ())}))
        self.legacy_share = 0.0 if not self.native_sizes else min(1.0, max(0.0, float(legacy_share)))
        self._native_banks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for size in self.native_sizes:
            bank, valid = self._build_native_bank(size)
            self._native_banks[size] = (bank, valid.to(self.device))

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

    def _build_native_bank(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Rasterize the charset at its source glyph size, before any resample."""
        from unmosaic.raster import render_sprite_bank

        banks, valids = [], []
        for path in self.fonts:
            sprites, _adv, _grad, _h, _w, base_y, x_pad = render_sprite_bank(path, size, self.charset)
            banks.append(_tile(sprites, base_y, x_pad, size, out_size=None))
            valids.append(torch.from_numpy(_coverage(path, self.charset)))
        valid = torch.stack(valids)
        bank = torch.stack(banks).masked_fill(~valid[:, :, None, None, None], 0.0)
        return bank.contiguous().to(self.device), valid.contiguous()

    def _pick_native(self, labels: torch.Tensor, size: int) -> torch.Tensor:
        """Draw one glyph per label at native size from a font that covers it."""
        bank, valid = self._native_banks[size]
        scores = torch.rand(len(self.fonts), labels.shape[0], device=self.device, generator=self._aug_gen)
        scores = scores.masked_fill(~valid[:, labels], -1.0)
        return bank[scores.argmax(dim=0), labels]

    def _pollute_edges(self, images: torch.Tensor, scale: float = 1.0, picker=None) -> torch.Tensor:
        """Press a random other glyph flush against the left or right edge.

        The neighbour must be drawn at the same side as ``images``, so native-size
        batches pass a picker bound to their own bank.
        """
        n, dev, gen = images.shape[0], self.device, self._aug_gen
        hit = torch.rand(n, device=dev, generator=gen) < EDGE_POLLUTION_CHANCE
        left = torch.rand(n, device=dev, generator=gen) < 0.5
        band = torch.randint(1, 4, (n,), device=dev, generator=gen).to(torch.float32) * float(scale)
        width = band.round().to(torch.long).clamp_(1, max(1, int(round(3 * float(scale)))))
        labels = torch.randint(0, len(self.charset), (n,), generator=self._cpu_gen).to(dev)
        others = self._pick(labels) if picker is None else picker(labels)
        return _paste_neighbors(images, others, hit, left, width)

    def _augment(self, images: torch.Tensor) -> torch.Tensor:
        n = images.shape[0]
        dev = self.device
        gen = self._aug_gen
        gain = 0.92 + 0.16 * torch.rand(n, 1, 1, 1, device=dev, generator=gen)
        images = self._pollute_edges((images * gain).clamp_(0.0, 1.0))
        widths = sample_widths(n, device=dev, generator=gen)
        phase_y, phase_x = sample_phase(n, widths, device=dev, generator=gen)
        shift_y = torch.randint(-1, 2, (n,), device=dev, generator=gen)
        shift_x = torch.randint(-2, 3, (n,), device=dev, generator=gen) + torch.randint(-1, 2, (n,), device=dev, generator=gen)
        mix, block_prob = sample_mix_plan(n, device=dev, generator=gen)
        return mosaic(
            images, widths, phase_y, phase_x, shift_y, shift_x, mix, block_prob=block_prob, noise=0.01, generator=gen
        )

    def _augment_native(self, images: torch.Tensor, size: int) -> torch.Tensor:
        """Mosaic at the source glyph size, then let the caller shrink to 32 x 32."""
        n = images.shape[0]
        dev = self.device
        gen = self._aug_gen
        scale = size / float(IMAGE_SIZE)
        gain = 0.92 + 0.16 * torch.rand(n, 1, 1, 1, device=dev, generator=gen)
        pick = lambda neighbours: self._pick_native(neighbours, size)
        images = self._pollute_edges((images * gain).clamp_(0.0, 1.0), scale=scale, picker=pick)
        widths = sample_widths(n, device=dev, generator=gen, base_size=size)
        phase_y, phase_x = sample_phase(n, widths, device=dev, generator=gen)
        shift_y = torch.randint(-1, 2, (n,), device=dev, generator=gen)
        shift_x = torch.randint(-2, 3, (n,), device=dev, generator=gen) + torch.randint(-1, 2, (n,), device=dev, generator=gen)
        mix, block_prob = sample_mix_plan(n, device=dev, generator=gen)
        return mosaic(
            images, widths, phase_y, phase_x, shift_y, shift_x, mix, block_prob=block_prob, noise=0.01, generator=gen
        )

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return freshly mosaicked images and their charset labels on device."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        drawn = torch.randint(0, len(self.charset), (batch_size,), generator=self._cpu_gen)
        labels = drawn.to(self.device)
        use_native = bool(self.native_sizes) and float(torch.rand((), generator=self._cpu_gen)) >= self.legacy_share
        if not use_native:
            return self._augment(self._pick(labels)), labels.to(torch.long)
        pick = int(torch.randint(0, len(self.native_sizes), (), generator=self._cpu_gen))
        size = self.native_sizes[pick]
        mosaic_native = self._augment_native(self._pick_native(labels, size), size)
        if size == IMAGE_SIZE:
            return mosaic_native, labels.to(torch.long)
        shrunk = F.interpolate(mosaic_native, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
        return shrunk.clamp_(0.0, 1.0), labels.to(torch.long)

    def describe(self) -> dict:
        """Sampling parameters recorded with a run so a run can be reproduced."""
        share = round((1.0 - BLEND_SHARE) / 3.0, 4)
        return {
            "fonts": [path.name for path in self.fonts],
            "image_size": IMAGE_SIZE,
            "block_width_range_at_32": list(WIDTH_RANGE),
            "native_sizes": list(self.native_sizes),
            "legacy_share": self.legacy_share,
            "mosaic_order": "native-size mosaic then antialias to 32" if self.native_sizes else "resample to 32 then mosaic",
            "block_strength_range": list(STRENGTH_RANGE),
            "fill_weights": {"mean": share, "point": share, "mixed": share, "blend": BLEND_SHARE},
            "mixed_snap_chance": MIXED_SNAP_CHANCE,
            "phase_y": {"aligned_share": PHASE_Y_ALIGNED_SHARE, "aligned": "pad % width, pad in 0..3", "free": "uniform"},
            "phase_x": "uniform inside one block",
            "shift_y": [-1, 1],
            "shift_x": [-3, 3],
            "edge_pollution": EDGE_POLLUTION_CHANCE,
            "gain": [0.92, 1.08],
            "noise": 0.01,
        }
