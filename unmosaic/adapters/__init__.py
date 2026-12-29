"""Zero-rewrite subprocess adapters for upstream engines."""

from unmosaic.adapters.mosaic_lens_adapter import run_mosaic_lens
from unmosaic.adapters.unpixel_adapter import run_unpixel
from unmosaic.adapters.wechat_adapter import run_wechat_mosaic

__all__ = ["run_unpixel", "run_wechat_mosaic", "run_mosaic_lens"]
