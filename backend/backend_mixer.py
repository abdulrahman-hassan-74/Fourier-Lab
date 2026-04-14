"""
backend_mixer.py  (Team 1)
==========================
Backend logic for Part A: FT Magnitude/Phase Mixer.

All image mathematics is encapsulated inside ImageFTProcessor.
The API layer (api.py) must NOT import numpy or scipy directly.

Inherits shared FFT helpers from base.FTImageBase.
"""

import threading
import time
import uuid

import numpy as np
from PIL import Image

from base import FTImageBase


# ══════════════════════════════════════════════════════════════════
#  ImageFTProcessor
# ══════════════════════════════════════════════════════════════════

class ImageFTProcessor(FTImageBase):
    """
    Encapsulates one grayscale image and its complete Fourier-domain
    representations. One instance per loaded image slot.

    Attributes
    ----------
    image_id        : str          — Unique UUID
    original_pixels : np.ndarray   — Immutable reference to original float64 (H, W) pixels
    original_size   : tuple        — Immutable reference to original (width, height)
    raw_pixels      : np.ndarray   — Working copy of the float64 (H, W) pixel data
    fft_result      : np.ndarray   — complex128 (H, W) centered FFT
    size            : tuple        — (width, height) after the last resize operation
    """

    def __init__(self, image_id: str):
        self.image_id = image_id

        # Maintain original data for non-destructive resizing operations
        self.original_pixels = None
        self.original_size = (0, 0)

        self.raw_pixels = None
        self.fft_result = None
        self.size = (0, 0)

    # ── Load ─────────────────────────────────────────────────────

    def load_image(self, pil_image: Image.Image) -> None:
        """Convert to grayscale float64, initialize states, and compute FFT."""
        grey = pil_image.convert('L')

        # Store the immutable original data
        self.original_pixels = np.array(grey, dtype=np.float64)
        self.original_size = grey.size

        # Initialize the working copy
        self.raw_pixels = self.original_pixels.copy()
        self.size = grey.size
        self.compute_fft()

    # ── Resize ───────────────────────────────────────────────────

    def resize_to(self, target_width: int, target_height: int,
                  keep_aspect: bool = True) -> None:
        """
        Resize image to specified dimensions and recompute FFT.
        Always operates on `original_pixels` to prevent quality degradation
        and compounding aspect-ratio distortions across multiple resizes.
        """
        # Always initiate transformations from the original unscaled pixel data
        img = Image.fromarray(self.original_pixels.astype(np.uint8))

        if keep_aspect:
            img.thumbnail((target_width, target_height), Image.LANCZOS)

            # Fill padding with the image's mean pixel value to prevent
            # high-frequency artifacts (ringing crosses) in the Fourier domain.
            mean_val = int(np.mean(self.original_pixels))
            padded = Image.new('L', (target_width, target_height), mean_val)

            offset = ((target_width - img.width) // 2,
                      (target_height - img.height) // 2)
            padded.paste(img, offset)
            img = padded
        else:
            img = img.resize((target_width, target_height), Image.LANCZOS)

        self.raw_pixels = np.array(img, dtype=np.float64)
        self.size = (target_width, target_height)
        self.compute_fft()

    # ── FFT ──────────────────────────────────────────────────────

    def compute_fft(self) -> None:
        """Compute centred 2-D FFT of raw_pixels → fft_result."""
        self.fft_result = self._compute_fft(self.raw_pixels)

    # ── Component getters ─────────────────────────────────────────

    def get_magnitude(self) -> np.ndarray:
        """Log-scaled magnitude → uint8."""
        return self.get_display_component(self.fft_result, 'magnitude')

    def get_phase(self) -> np.ndarray:
        """Phase → uint8."""
        return self.get_display_component(self.fft_result, 'phase')

    def get_real(self) -> np.ndarray:
        """Normalised real part → uint8."""
        return self.get_display_component(self.fft_result, 'real')

    def get_imaginary(self) -> np.ndarray:
        """Normalised imaginary part → uint8."""
        return self.get_display_component(self.fft_result, 'imaginary')

    def get_component_array(self, component: str) -> np.ndarray:
        """Dispatcher → uint8 array for the requested component."""
        dispatch = {
            'magnitude': self.get_magnitude,
            'phase':     self.get_phase,
            'real':      self.get_real,
            'imaginary': self.get_imaginary,
        }
        fn = dispatch.get(component)
        if fn is None:
            raise ValueError(f'Unknown component: {component!r}')
        return fn()

    # ── Region mask ───────────────────────────────────────────────

    def get_fft_region(self, region_type: str,
                       region_size_pct: float) -> np.ndarray:
        """
        Return a masked copy of fft_result.

        region_type = 'inner'  → keep centre (low frequencies)
        region_type = 'outer'  → keep border (high frequencies)
        region_size_pct        → 0–100, controls rectangle half-size
        """
        H, W  = self.fft_result.shape
        cy, cx = H // 2, W // 2
        frac   = region_size_pct / 100.0
        rh     = int(H * frac / 2)
        rw     = int(W * frac / 2)

        mask = np.zeros((H, W), dtype=bool)
        mask[cy - rh: cy + rh, cx - rw: cx + rw] = True

        if region_type == 'outer':
            mask = ~mask

        result = np.zeros_like(self.fft_result)
        result[mask] = self.fft_result[mask]
        return result

    # ── Thumbnail helper ──────────────────────────────────────────

    def get_thumbnail_data_url(self, max_size: int = 512) -> str:
        """Return a thumbnail data-URL of raw_pixels (≤ max_size px)."""
        img = Image.fromarray(self.raw_pixels.astype(np.uint8))
        img.thumbnail((max_size, max_size), Image.LANCZOS)
        arr = np.array(img, dtype=np.uint8)
        return self.to_data_url(arr)


# ══════════════════════════════════════════════════════════════════
#  ImageRegistry
# ══════════════════════════════════════════════════════════════════

class ImageRegistry:
    """Maps image_id → ImageFTProcessor.  Max MAX_IMAGES entries."""

    MAX_IMAGES = 6

    def __init__(self):
        self._store: dict[str, ImageFTProcessor] = {}

    def register(self, pil_image: Image.Image) -> str:
        image_id = str(uuid.uuid4())
        proc = ImageFTProcessor(image_id)
        proc.load_image(pil_image)
        self._store[image_id] = proc
        return image_id

    def get(self, image_id: str) -> ImageFTProcessor:
        if image_id not in self._store:
            raise KeyError(f'Image {image_id!r} not found in registry')
        return self._store[image_id]

    def unify_sizes(self, image_ids: list, policy: str,
                    keep_aspect: bool) -> None:
        """
        Resize all processors to a common target determined by `policy`.
        Derives target dimensions using the *original* image sizes to avoid
        destructive size calculations.

        policy values: 'smallest' | 'largest' | 'fixed'
        """
        procs = [self.get(iid) for iid in image_ids if iid]
        if not procs:
            return

        if policy == 'fixed':
            tw, th = 512, 512
        else:
            # Extract target boundaries based on untouched original dimensions
            widths = [p.original_size[0] for p in procs]
            heights = [p.original_size[1] for p in procs]

            if policy == 'smallest':
                tw = min(widths);
                th = min(heights)
            else:  # largest
                tw = max(widths);
                th = max(heights)

        for p in procs:
            p.resize_to(tw, th, keep_aspect)


# ══════════════════════════════════════════════════════════════════
#  MixerEngine
# ══════════════════════════════════════════════════════════════════

class MixerEngine:
    """
    Weighted IFFT mix of multiple image FFTs.
    All maths live inside this class; the result is a uint8 ndarray.
    """

    def __init__(self, registry: ImageRegistry):
        self._registry = registry
        self.result: np.ndarray | None = None
        self.running: bool = False
        self._thread: threading.Thread | None = None

    # ── Core algorithm ────────────────────────────────────────────

    def compute_weighted_mix(
            self,
            image_ids: list,
            weights_a: list,
            weights_b: list,
            regions: list,
            region_size_pct: float,
            component_mode: str,
            slow_mode: bool = False,
            delay_ms: int = 0,
            abort_event: threading.Event | None = None,
    ) -> np.ndarray:

        valid = [
            (iid, wa, wb, r)
            for iid, wa, wb, r in zip(image_ids, weights_a, weights_b, regions)
            if iid
        ]
        if not valid:
            raise ValueError('No valid images provided.')

        if slow_mode and delay_ms > 0:
            elapsed = 0
            step = 200
            while elapsed < delay_ms:
                if abort_event and abort_event.is_set():
                    raise InterruptedError('Mix aborted.')
                time.sleep(step / 1000.0)
                elapsed += step

        if abort_event and abort_event.is_set():
            raise InterruptedError('Mix aborted.')

        first_proc = self._registry.get(valid[0][0])
        H, W = first_proc.fft_result.shape

        # ── Setup Mask Helper ─────────────────────────────────────────
        cy, cx = H // 2, W // 2
        frac = region_size_pct / 100.0
        rh = int(H * frac / 2)
        rw = int(W * frac / 2)

        def get_mask(region_type):
            """Returns a boolean array where the requested region is True."""
            mask = np.zeros((H, W), dtype=bool)
            mask[cy - rh: cy + rh, cx - rw: cx + rw] = True
            if region_type == 'outer':
                mask = ~mask
            return mask

        # ── Component-mode mixing ─────────────────────────────────────
        if component_mode == 'real_imag':
            real_acc = np.zeros((H, W), dtype=np.float64)
            imag_acc = np.zeros((H, W), dtype=np.float64)

            # Arrays to hold per-pixel weights (Fix for Issue 2)
            total_wa = np.zeros((H, W), dtype=np.float64)
            total_wb = np.zeros((H, W), dtype=np.float64)

            for iid, wa, wb, region in valid:
                proc = self._registry.get(iid)
                fft_reg = proc.get_fft_region(region, region_size_pct)
                mask = get_mask(region)

                real_acc += fft_reg.real * wa
                imag_acc += fft_reg.imag * wb
                total_wa[mask] += wa
                total_wb[mask] += wb

            # Safe per-pixel division
            real_acc = np.divide(real_acc, total_wa, out=np.zeros_like(real_acc), where=total_wa != 0)
            imag_acc = np.divide(imag_acc, total_wb, out=np.zeros_like(imag_acc), where=total_wb != 0)

            combined = real_acc + 1j * imag_acc

        else:  # mag_phase
            mag_acc = np.zeros((H, W), dtype=np.float64)
            phase_vec = np.zeros((H, W), dtype=np.complex128)

            # Arrays to hold per-pixel weights (Fix for Issue 2)
            total_wa = np.zeros((H, W), dtype=np.float64)
            total_wb = np.zeros((H, W), dtype=np.float64)

            for iid, wa, wb, region in valid:
                proc = self._registry.get(iid)
                fft_reg = proc.get_fft_region(region, region_size_pct)
                mask = get_mask(region)

                mag_acc += np.abs(fft_reg) * wa

                # Only extract phase where mask is True to avoid angle(0) logic error (Fix for Issue 1)
                phase_contribution = np.zeros((H, W), dtype=np.complex128)
                phase_contribution[mask] = np.exp(1j * np.angle(fft_reg[mask])) * wb
                phase_vec += phase_contribution

                total_wa[mask] += wa
                total_wb[mask] += wb

            # Safe per-pixel division
            mag_acc = np.divide(mag_acc, total_wa, out=np.zeros_like(mag_acc), where=total_wa != 0)

            # Normalise to unit magnitude → pure phase direction
            pv_abs = np.abs(phase_vec)
            phase_unit = np.divide(phase_vec, pv_abs, out=np.ones_like(phase_vec), where=pv_abs != 0)

            combined = mag_acc * phase_unit

        if abort_event and abort_event.is_set():
            raise InterruptedError('Mix aborted.')

        # ── IFFT → normalise → uint8 ──────────────────────────────────
        spatial = np.fft.ifft2(np.fft.ifftshift(combined))
        result = np.abs(spatial)

        mn, mx = result.min(), result.max()
        if mx > mn:
            result = ((result - mn) / (mx - mn) * 255).astype(np.uint8)
        else:
            result = np.zeros_like(result, dtype=np.uint8)

        return result

    # ── Thread runner ─────────────────────────────────────────────

    def run_in_thread(self, abort_event: threading.Event,
                      *args, **kwargs) -> threading.Thread:
        """
        Launch compute_weighted_mix in a daemon thread.
        Stores result in self.result; sets self.running accordingly.
        """
        def _run():
            self.running = True
            try:
                self.result = self.compute_weighted_mix(
                    *args, abort_event=abort_event, **kwargs)
            except InterruptedError:
                self.result = None
            finally:
                self.running = False

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        self._thread = t
        return t