"""
base.py
=======
Abstract base class shared by both the Mixer (Part A) and the
Emphasizer (Part B) backends.

ALL mathematical operations that are common to both parts live here:
  - FFT / IFFT computation
  - uint8 normalization
  - Display-component extraction (magnitude, phase, real, imaginary)
  - Base64 PNG data-URL encoding

Team rule: subclasses MUST NOT duplicate any of the helpers below.
They may ONLY call `super()` or use the protected `_compute_fft`,
`_compute_ifft`, `_normalize`, `get_display_component`, and
`to_data_url` methods inherited from this class.
"""

import base64
from abc import ABC, abstractmethod
from io import BytesIO

import numpy as np
from PIL import Image


class FTImageBase(ABC):
    """
    Abstract base for any image that needs FFT processing.

    Subclasses must implement:
        load_image(pil_image)  — load pixels and initialise state
    """

    # ── Protected helpers (shared math) ─────────────────────────

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        """
        Linear-stretch any real-valued array to uint8 [0, 255].

        Works on both float and complex inputs by taking the absolute
        value first when given a complex array (callers should pass the
        already-extracted component, but this fallback is safe).
        """
        arr = np.abs(arr) if np.iscomplexobj(arr) else arr.astype(float)
        mn, mx = arr.min(), arr.max()
        if mx == mn:
            return np.zeros_like(arr, dtype=np.uint8)
        return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)

    @staticmethod
    def _normalize_symmetric(arr: np.ndarray) -> np.ndarray:
        """
        Symmetrically normalise a signed real array to uint8 [0, 255]
        with zero always mapping to 128.

        This is required for FFT real/imaginary components which are
        distributed around zero with large positive AND negative values.
        A plain min-max stretch (_normalize) collapses the distribution
        because a handful of extreme outlier values dominate abs_max,
        compressing the rest of the data into a flat uniform grey.

        Fix: clip to the 99th percentile of absolute values before
        scaling so the visible contrast range is not wasted on rare
        extremes.

        Mapping:  -clip_max → 0 | 0 → 128 | +clip_max → 255
        """
        arr = arr.astype(float)
        clip_max = np.percentile(np.abs(arr), 99)
        if clip_max == 0:
            return np.full(arr.shape, 128, dtype=np.uint8)
        arr_clipped = np.clip(arr, -clip_max, clip_max)
        normalised = (arr_clipped / clip_max + 1.0) * 127.5
        return np.clip(normalised, 0, 255).astype(np.uint8)

    @staticmethod
    def _compute_fft(array: np.ndarray) -> np.ndarray:
        """
        Compute the centred 2-D FFT.

        Returns complex128 array of same shape as `array`.
        """
        return np.fft.fftshift(np.fft.fft2(array.astype(complex)))

    @staticmethod
    def _compute_ifft(fft_array: np.ndarray) -> np.ndarray:
        """
        Compute the inverse centred 2-D FFT.

        Returns complex128 array.
        """
        return np.fft.ifft2(np.fft.ifftshift(fft_array))

    # ── Display extraction ───────────────────────────────────────

    def get_display_component(self, array: np.ndarray,
                              component: str) -> np.ndarray:
        """
        Extract a *displayable* uint8 (H, W) array from a possibly
        complex ndarray.

        component values
        ----------------
        'image'     — |real part|, normalised to [0, 255]
        'magnitude' — log(1 + |array|), normalised
        'phase'     — angle(array) mapped [-π, π] → [0, 255]
        'real'      — real(array), normalised
        'imaginary' — imag(array), normalised
        """
        component = component.lower()
        if component == 'magnitude':
            raw = np.log1p(np.abs(array))
            return self._normalize(raw)
        if component == 'phase':
            phase = np.angle(array)          # [-π, π]
            return ((phase + np.pi) / (2 * np.pi) * 255).astype(np.uint8)
        if component == 'real':
            return self._normalize_symmetric(array.real)
        if component == 'imaginary':
            return self._normalize_symmetric(array.imag)
        # default / 'image'
        return self._normalize(np.abs(array.real))

    # ── Data-URL encoder ────────────────────────────────────────

    def to_data_url(self, pixel_array: np.ndarray) -> str:
        """
        Convert a uint8 (H, W) numpy array to a base64 PNG data URL
        ready for `<img src="...">`.

        Accepts arrays of any shape as long as they are uint8.
        """
        img = Image.fromarray(pixel_array.astype(np.uint8))
        buf = BytesIO()
        img.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        return f'data:image/png;base64,{b64}'

    # ── Abstract interface ───────────────────────────────────────

    @abstractmethod
    def load_image(self, pil_image: Image.Image) -> None:  # noqa: F821
        """Load a PIL image and initialise all internal arrays."""
        ...