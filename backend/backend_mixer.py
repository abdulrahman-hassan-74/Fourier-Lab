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
    representations.  One instance per loaded image slot.

    Attributes
    ----------
    image_id  : str          — unique UUID
    raw_pixels: np.ndarray   — float64 (H, W)  original pixel data
    fft_result: np.ndarray   — complex128 (H, W) centred FFT
    size      : tuple(int,int) — (width, height) after last resize
    """

    def __init__(self, image_id: str):
        self.image_id   = image_id
        self.raw_pixels = None
        self.fft_result = None
        self.size       = (0, 0)

    # ── Load ─────────────────────────────────────────────────────

    def load_image(self, pil_image: Image.Image) -> None:
        """Convert to greyscale float64, store, compute FFT."""
        grey = pil_image.convert('L')
        self.raw_pixels = np.array(grey, dtype=np.float64)
        self.size = grey.size          # (width, height)
        self.compute_fft()

    # ── Resize ───────────────────────────────────────────────────

    def resize_to(self, target_width: int, target_height: int,
                  keep_aspect: bool = True) -> None:
        """
        Resize raw_pixels in-place and recompute FFT.
        If keep_aspect=True the image is fitted inside the target box
        and zero-padded to exact dimensions.
        """
        img = Image.fromarray(self.raw_pixels.astype(np.uint8))

        if keep_aspect:
            img.thumbnail((target_width, target_height), Image.LANCZOS)
            padded = Image.new('L', (target_width, target_height), 0)
            offset = ((target_width  - img.width)  // 2,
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

        policy values: 'smallest' | 'largest' | 'fixed'
        """
        procs = [self.get(iid) for iid in image_ids if iid]
        if not procs:
            return

        if policy == 'fixed':
            tw, th = 512, 512
        else:
            widths  = [p.size[0] for p in procs]
            heights = [p.size[1] for p in procs]
            if policy == 'smallest':
                tw = min(widths);  th = min(heights)
            else:  # largest
                tw = max(widths);  th = max(heights)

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
        image_ids:       list,
        weights_a:       list,   # primary weights   — magnitude (mag_phase) or real (real_imag)
        weights_b:       list,   # secondary weights — phase     (mag_phase) or imaginary (real_imag)
        regions:         list,
        region_size_pct: float,
        component_mode:  str,
        slow_mode:       bool = False,
        delay_ms:        int  = 0,
        abort_event:     threading.Event | None = None,
    ) -> np.ndarray:
        """
        Weighted IFFT mix with *separate* weights for the two FT components.

        mag_phase mode
        --------------
        weights_a[i]  — how much image i contributes to the combined magnitude
        weights_b[i]  — how much image i contributes to the combined phase
                        (circular/phasor mean: sum of unit-phasors weighted by w_b)

        real_imag mode
        --------------
        weights_a[i]  — weight applied to image i's real component
        weights_b[i]  — weight applied to image i's imaginary component
        """
        valid = [
            (iid, wa, wb, r)
            for iid, wa, wb, r in zip(image_ids, weights_a, weights_b, regions)
            if iid
        ]
        if not valid:
            raise ValueError('No valid images provided.')

        # ── Slow-mode delay ───────────────────────────────────────────
        if slow_mode and delay_ms > 0:
            elapsed = 0
            step    = 200
            while elapsed < delay_ms:
                if abort_event and abort_event.is_set():
                    raise InterruptedError('Mix aborted.')
                time.sleep(step / 1000.0)
                elapsed += step

        if abort_event and abort_event.is_set():
            raise InterruptedError('Mix aborted.')

        # Determine spatial shape from first valid processor
        first_proc = self._registry.get(valid[0][0])
        H, W = first_proc.fft_result.shape

        # ── Component-mode mixing ─────────────────────────────────────
        if component_mode == 'real_imag':
            # Weighted average of real and imaginary parts independently
            real_acc = np.zeros((H, W), dtype=np.float64)
            imag_acc = np.zeros((H, W), dtype=np.float64)
            total_wa = 0.0
            total_wb = 0.0

            for iid, wa, wb, region in valid:
                proc    = self._registry.get(iid)
                fft_reg = proc.get_fft_region(region, region_size_pct)
                real_acc += fft_reg.real * wa
                imag_acc += fft_reg.imag * wb
                total_wa += wa
                total_wb += wb

            if total_wa > 0:
                real_acc /= total_wa
            if total_wb > 0:
                imag_acc /= total_wb

            combined = real_acc + 1j * imag_acc

        else:  # mag_phase
            # Magnitude: weighted average of |FFT|
            # Phase:     circular/phasor mean (sum of unit-phasors × w_b)
            mag_acc   = np.zeros((H, W), dtype=np.float64)
            phase_vec = np.zeros((H, W), dtype=np.complex128)
            total_wa  = 0.0
            total_wb  = 0.0

            for iid, wa, wb, region in valid:
                proc    = self._registry.get(iid)
                fft_reg = proc.get_fft_region(region, region_size_pct)
                mag_acc   += np.abs(fft_reg) * wa
                phase_vec += np.exp(1j * np.angle(fft_reg)) * wb
                total_wa  += wa
                total_wb  += wb

            if total_wa > 0:
                mag_acc /= total_wa

            if total_wb > 0:
                # Normalise to unit magnitude → pure phase direction
                pv_abs = np.abs(phase_vec)
                pv_abs[pv_abs == 0] = 1.0
                phase_unit = phase_vec / pv_abs
            else:
                # All phase weights are zero → use flat (zero) phase
                phase_unit = np.ones((H, W), dtype=np.complex128)

            combined = mag_acc * phase_unit

        if abort_event and abort_event.is_set():
            raise InterruptedError('Mix aborted.')

        # ── IFFT → normalise → uint8 ──────────────────────────────────
        spatial = np.fft.ifft2(np.fft.ifftshift(combined))
        result  = np.abs(spatial)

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