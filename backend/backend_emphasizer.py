"""
backend_emphasizer.py  (Team 2)
================================
Backend logic for Part B: FT Properties Emphasizer.

ALL mathematical operations are encapsulated inside EmphasizedImage.
The API layer (api.py) must NOT import numpy or scipy directly.

Inherits shared FFT helpers from base.FTImageBase.

Implements all 10 required FT properties:
  1  Shift                 6  Rotate
  2  Complex Exponential   7  Differentiate
  3  Stretch               8  Integrate
  4  Mirror                9  Window (Rect/Gauss/Hamming/Hanning)
  5  Even / Odd           10  Repeated Fourier Transform
"""

import uuid

import numpy as np
import scipy.ndimage as ndimage
from PIL import Image

from base import FTImageBase


# ══════════════════════════════════════════════════════════════════
#  EmphasizedImage
# ══════════════════════════════════════════════════════════════════

class EmphasizedImage(FTImageBase):
    """
    Encapsulates one image and exposes every FT-property transformation.

    Attributes
    ----------
    image_id        : str
    original        : np.ndarray complex128  — source pixels (real after load)
    transformed     : np.ndarray complex128  — result of latest action
    fft_original    : np.ndarray complex128  — shifted FFT of original
    fft_transformed : np.ndarray complex128  — shifted FFT of transformed
    """

    def __init__(self, image_id: str):
        self.image_id        = image_id
        self.original        = None
        self.transformed     = None
        self.fft_original    = None
        self.fft_transformed = None

    # ── Load ─────────────────────────────────────────────────────

    def load_image(self, pil_image: Image.Image) -> None:
        grey                 = pil_image.convert('L')
        self.original        = np.array(grey, dtype=np.complex128)
        self.fft_original    = self._compute_fft(self.original)
        self.transformed     = self.original.copy()
        self.fft_transformed = self.fft_original.copy()

    # ── Build response dict ───────────────────────────────────────

    def build_response_dict(self) -> dict:
        """
        Package all four panels into a JSON-serialisable dict.
        Each panel contains urls for image/magnitude/phase/real/imaginary.
        """
        def _panel(arr: np.ndarray) -> dict:
            return {
                'image_url':     self.to_data_url(
                                     self.get_display_component(arr, 'image')),
                'magnitude_url': self.to_data_url(
                                     self.get_display_component(arr, 'magnitude')),
                'phase_url':     self.to_data_url(
                                     self.get_display_component(arr, 'phase')),
                'real_url':      self.to_data_url(
                                     self.get_display_component(arr, 'real')),
                'imaginary_url': self.to_data_url(
                                     self.get_display_component(arr, 'imaginary')),
            }

        return {
            'spatial_original': _panel(self.original),
            'spatial_result':   _panel(self.transformed),
            'freq_original':    _panel(self.fft_original),
            'freq_result':      _panel(self.fft_transformed),
        }

    # ── Thumbnail ─────────────────────────────────────────────────

    def get_thumbnail_data_url(self, max_size: int = 512) -> str:
        arr = self.get_display_component(self.original, 'image')
        img = Image.fromarray(arr)
        img.thumbnail((max_size, max_size), Image.LANCZOS)
        return self.to_data_url(np.array(img, dtype=np.uint8))

    # ── Helper: pad/crop to target shape ─────────────────────────

    @staticmethod
    def _fit_to_shape(arr: np.ndarray,
                      target_h: int, target_w: int) -> np.ndarray:
        """Zero-pad or centre-crop arr to (target_h, target_w)."""
        h, w = arr.shape
        ph = max(0, target_h - h)
        pw = max(0, target_w - w)
        arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
        h, w = arr.shape
        ch = max(0, h - target_h)
        cw = max(0, w - target_w)
        arr = arr[ch // 2: ch // 2 + target_h, cw // 2: cw // 2 + target_w]
        return arr

    # ─────────────────────────────────────────────────────────────
    #  Action 1 — Shift
    # ─────────────────────────────────────────────────────────────

    def shift(self, shift_x: int, shift_y: int,
              domain: str = 'spatial') -> None:
        """
        Shift image by (shift_x, shift_y) pixels.

        Spatial domain : np.roll on original pixels.
        Frequency domain: multiply FFT by shift-theorem phase ramp.
        """
        if domain == 'spatial':
            shifted              = np.roll(self.original.real, shift_y, axis=0)
            shifted              = np.roll(shifted, shift_x, axis=1)
            self.transformed     = shifted.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            H, W  = self.fft_original.shape
            u     = np.fft.fftfreq(W)
            v     = np.fft.fftfreq(H)
            U, V  = np.meshgrid(u, v)
            ramp  = np.exp(-1j * 2 * np.pi * (U * shift_x + V * shift_y))
            fft_unshift          = np.fft.ifftshift(self.fft_original)
            fft_shifted          = fft_unshift * ramp
            self.fft_transformed = np.fft.fftshift(fft_shifted)
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 2 — Complex Exponential
    # ─────────────────────────────────────────────────────────────

    def multiply_complex_exponential(self, u0: float, v0: float,
                                     domain: str = 'spatial') -> None:
        """
        Multiply image by e^(j·2π·(u0·x/W + v0·y/H)).

        Spatial: element-wise complex multiply → spectrum shift in freq.
        Frequency: circular shift of spectrum by (u0, v0).
        """
        H, W = self.original.shape
        if domain == 'spatial':
            x, y     = np.arange(W), np.arange(H)
            X, Y     = np.meshgrid(x, y)
            exp_mat  = np.exp(1j * 2 * np.pi * (u0 * X / W + v0 * Y / H))
            self.transformed     = self.original * exp_mat
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            fft_unshifted = np.fft.ifftshift(self.fft_original)
            rolled               = np.roll(self.fft_original, int(round(u0)), axis=1)
            rolled               = np.roll(rolled, int(round(v0)), axis=0)
            self.fft_transformed = rolled
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 3 — Stretch
    # ─────────────────────────────────────────────────────────────

    def stretch(self, factor_x: float, factor_y: float,
                domain: str = 'spatial') -> None:
        """
        Scale image by (factor_x, factor_y) using scipy.ndimage.zoom.
        Result is padded/cropped back to original size.
        FT duality: stretch in spatial ↔ compress in frequency.
        """
        H, W = self.original.shape
        if domain == 'spatial':
            src    = self.original.real
            zoomed = ndimage.zoom(src, (factor_y, factor_x), order=1)
            fitted = self._fit_to_shape(zoomed, H, W)
            self.transformed     = fitted.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            fft_real   = ndimage.zoom(self.fft_original.real,
                                      (factor_y, factor_x), order=1)
            fft_imag   = ndimage.zoom(self.fft_original.imag,
                                      (factor_y, factor_x), order=1)
            fft_zoomed = (self._fit_to_shape(fft_real, H, W)
                          + 1j * self._fit_to_shape(fft_imag, H, W))
            self.fft_transformed = fft_zoomed
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 4 — Mirror
    # ─────────────────────────────────────────────────────────────

    def mirror(self, axis: str, domain: str = 'spatial') -> None:
        """
        Duplicate image to create a mirrored/symmetric composition.

        axis: 'horizontal' → [img | flip_lr(img)]
              'vertical'   → [img / flip_ud(img)]
              'both'       → 2×2 tile
        """
        def _mirror_array(arr: np.ndarray) -> np.ndarray:
            if axis == 'horizontal':
                return np.hstack([arr, np.fliplr(arr)])
            if axis == 'vertical':
                return np.vstack([arr, np.flipud(arr)])
            top    = np.hstack([arr, np.fliplr(arr)])
            bottom = np.hstack([np.flipud(arr), np.fliplr(np.flipud(arr))])
            return np.vstack([top, bottom])

        if domain == 'spatial':
            if axis == 'horizontal':
                mirrored = np.fliplr(self.original.real)
            elif axis == 'vertical':
                mirrored = np.flipud(self.original.real)
            else:
                mirrored = np.flip(self.original.real)

            self.transformed = mirrored.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:  # frequency domain
            if axis == 'horizontal':
                self.fft_transformed = np.fliplr(self.fft_original)
            elif axis == 'vertical':
                self.fft_transformed = np.flipud(self.fft_original)
            else:  # both
                self.fft_transformed = np.flip(self.fft_original)

            self.transformed = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 5 — Even / Odd
    # ─────────────────────────────────────────────────────────────

    def make_even_odd(self, symmetry_type: str) -> None:
        """
        Produce an even or odd signal version around the image centre.

        even: f_e(x,y) = [f(x,y) + f(-x,-y)] / 2
              → FT is purely real
        odd : f_o(x,y) = [f(x,y) - f(-x,-y)] / 2
              → FT is purely imaginary

        np.flip(f) performs a 180° rotation = f(-x,-y) in the periodic
        (circular) sense, which is correct for DFT-based signals.
        """
        f   = self.original.real
        f_r = np.flip(f)           # f(−x, −y)  via 180° rotation

        if symmetry_type == 'even':
            out = (f + f_r) / 2.0
        else:
            out = (f - f_r) / 2.0

        self.transformed     = out.astype(np.complex128)
        self.fft_transformed = self._compute_fft(self.transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 6 — Rotate
    # ─────────────────────────────────────────────────────────────

    def rotate(self, angle_deg: float, expand_canvas: bool = True,
               domain: str = 'spatial') -> None:
        """
        Rotate by angle_deg degrees (CCW) via scipy.ndimage.rotate.
        expand_canvas=True keeps all pixels (bounding-box enlarges).
        FT duality: rotating spatial by θ rotates its FT by θ.
        """
        def _rotate(arr: np.ndarray) -> np.ndarray:
            """Rotate any 2D array (real OR complex) using PIL."""
            if np.iscomplexobj(arr):
                real = Image.fromarray(arr.real)
                imag = Image.fromarray(arr.imag)

                real_rot = real.rotate(-angle_deg, expand=expand_canvas, fillcolor=0)
                imag_rot = imag.rotate(-angle_deg, expand=expand_canvas, fillcolor=0)

                return np.array(real_rot) + 1j * np.array(imag_rot)
            else:
                pil = Image.fromarray(arr)
                return np.array(pil.rotate(-angle_deg, expand=expand_canvas, fillcolor=0))

        if domain == 'spatial':
            # Rotate image directly
            self.transformed = _rotate(self.original)
            self.fft_transformed = self._compute_fft(self.transformed)

        else:  # frequency domain
            # Rotate the COMPLEX spectrum directly
            self.fft_transformed = _rotate(self.fft_original)

            # Go back to spatial domain
            self.transformed = self._compute_ifft(self.fft_transformed)
    # ─────────────────────────────────────────────────────────────
    #  Action 7 — Differentiate
    # ─────────────────────────────────────────────────────────────

    def differentiate(self, direction: str,
                      domain: str = 'spatial') -> None:
        """
        FT differentiation property:
            ∂/∂x f ↔ j·2π·u · F(u,v)
            ∂/∂y f ↔ j·2π·v · F(u,v)

        direction: 'x' | 'y' | 'both'
        domain parameter is kept for API consistency but differentiating
        always operates via the FFT (frequency-domain multiplication).
        """
        H, W = self.fft_original.shape
        u = np.fft.fftfreq(W)   # shape (W,)
        v = np.fft.fftfreq(H)   # shape (H,)
        U, V = np.meshgrid(u, v)

        fft_unshift = np.fft.ifftshift(self.fft_original)

        if direction == 'x':
            kernel = 1j * 2 * np.pi * U
            diff_fft = fft_unshift * kernel
            spatial  = np.fft.ifft2(diff_fft)
            self.transformed     = spatial
            self.fft_transformed = self._compute_fft(self.transformed)

        elif direction == 'y':
            kernel = 1j * 2 * np.pi * V
            diff_fft = fft_unshift * kernel
            spatial  = np.fft.ifft2(diff_fft)
            self.transformed     = spatial
            self.fft_transformed = self._compute_fft(self.transformed)

        else:  # 'both' — gradient magnitude
            dx_fft   = fft_unshift * (1j * 2 * np.pi * U)
            dy_fft   = fft_unshift * (1j * 2 * np.pi * V)
            dx       = np.fft.ifft2(dx_fft)
            dy       = np.fft.ifft2(dy_fft)
            grad_mag = np.sqrt(np.abs(dx) ** 2 + np.abs(dy) ** 2)
            self.transformed     = grad_mag.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)


    # ─────────────────────────────────────────────────────────────
    #  Action 8 — Integrate
    # ─────────────────────────────────────────────────────────────

    def integrate(self, direction: str,
                  domain: str = 'spatial') -> None:
        """
        Integrate using cumulative sum (np.cumsum).

        Spatial domain:
            Apply cumsum directly on the pixel values.

        Frequency domain:
            Apply cumsum directly on the spectrum values,
            then IFFT back to get the spatial result.

        direction: 'x' | 'y'
        """
        if domain == 'spatial':
            src = self.original.real
            if direction == 'x':
                integrated = np.cumsum(src, axis=1)   # left to right
            else:
                integrated = np.cumsum(src, axis=0)   # top to bottom

            self.transformed     = integrated.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)

        else:  # frequency domain — cumsum directly on the spectrum
            if direction == 'x':
                integrated_fft = np.cumsum(self.fft_original, axis=1)
            else:
                integrated_fft = np.cumsum(self.fft_original, axis=0)

            self.fft_transformed = integrated_fft

            # IFFT back to spatial
            spatial = self._compute_ifft(self.fft_transformed)

            # Take abs to capture both real and imaginary parts
            # then clip top 1% outliers — without clipping a few extreme
            # values dominate normalization and crush everything else to black
            display = np.abs(spatial)
            p99     = np.percentile(display, 99)
            display = np.clip(display, 0, p99)

            self.transformed = display.astype(np.complex128)
    # ─────────────────────────────────────────────────────────────
    #  Action 9 — Window
    # ─────────────────────────────────────────────────────────────

    def apply_window(self, window_type: str, width: int, height: int,
                     center_x: int, center_y: int,
                     sigma: float = 50.0,
                     domain: str = 'spatial') -> None:
        """
        Multiply by a 2-D window centred at (center_x, center_y).

        window_type: 'rectangular' | 'gaussian' | 'hamming' | 'hanning'
        All window parameters (width, height, sigma, center) are user-controllable.
        """
        H, W   = self.original.shape
        x, y   = np.arange(W), np.arange(H)
        X, Y   = np.meshgrid(x, y)
        cx, cy = center_x, center_y
        half_w, half_h = width / 2, height / 2

        if window_type == 'rectangular':
            win = ((np.abs(X - cx) <= half_w) & (np.abs(Y - cy) <= half_h)).astype(float)

        elif window_type == 'gaussian':
            win = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))

        elif window_type == 'hamming':
            nx   = np.clip((X - cx + half_w) / width,  0, 1)
            ny   = np.clip((Y - cy + half_h) / height, 0, 1)
            wx   = 0.54 - 0.46 * np.cos(2 * np.pi * nx)
            wy   = 0.54 - 0.46 * np.cos(2 * np.pi * ny)
            mask = (np.abs(X - cx) <= half_w) & (np.abs(Y - cy) <= half_h)
            win  = np.where(mask, wx * wy, 0.0)

        else:  # hanning
            nx   = np.clip((X - cx + half_w) / width,  0, 1)
            ny   = np.clip((Y - cy + half_h) / height, 0, 1)
            wx   = 0.5 * (1 - np.cos(2 * np.pi * nx))
            wy   = 0.5 * (1 - np.cos(2 * np.pi * ny))
            mask = (np.abs(X - cx) <= half_w) & (np.abs(Y - cy) <= half_h)
            win  = np.where(mask, wx * wy, 0.0)

        if domain == 'spatial':
            self.transformed     = (self.original * win).astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            self.fft_transformed = (self.fft_original * win).astype(np.complex128)
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 10 — Repeated Fourier Transform
    # ─────────────────────────────────────────────────────────────

    def apply_ft_repeat(self, n_times: int) -> None:
        """
        Apply FFT n_times in sequence starting from the original image.

        Verified mathematical cycle (period 4) using raw np.fft.fft2:
            FFT⁰  →  original image              (spatial)
            FFT¹  →  spectrum                     (frequency, DC at corner)
            FFT²  →  original circularly shifted  (spatial, = time-reversal)
            FFT³  →  spectrum of step-2 result    (frequency)
            FFT⁴  →  original * N^8 (same image)  (spatial, period resets)

        n % 4 reduces any number to its equivalent step — no upper limit.
        """
        effective = n_times % 4

        # Chain raw fft2 with NO fftshift — fftshift is display-only and
        # baking it into the loop scrambles results at every step past 1.
        result = self.original.real.astype(complex)
        for _ in range(effective):
            result = np.fft.fft2(result)

        if effective % 2 == 1:
            # Odd steps → result is a spectrum (DC at corner).
            # fftshift moves DC to center for display.
            # log1p compresses the huge dynamic range.
            # percentile clip removes the DC outlier so the rest is visible.
            display = np.fft.fftshift(result)
            display = np.log1p(np.abs(display))
            p99 = np.percentile(display, 99)
            display = np.clip(display, 0, p99)
        else:
            # Even steps → result is a spatial image, possibly scaled by N^(2k).
            # np.abs then normalize handles any scale — the shape is correct.
            display = np.abs(result)

        mn, mx = display.min(), display.max()
        if mx > mn:
            display = (display - mn) / (mx - mn) * 255

        self.transformed = display.astype(np.complex128)
        self.fft_transformed = self._compute_fft(self.transformed)




# ══════════════════════════════════════════════════════════════════
#  EmphasizerRegistry
# ══════════════════════════════════════════════════════════════════

class EmphasizerRegistry:
    """Maps image_id → EmphasizedImage."""

    def __init__(self):
        self._store: dict[str, EmphasizedImage] = {}

    def register(self, pil_image: Image.Image) -> str:
        image_id = str(uuid.uuid4())
        emp = EmphasizedImage(image_id)
        emp.load_image(pil_image)
        self._store[image_id] = emp
        return image_id

    def get(self, image_id: str) -> EmphasizedImage:
        if image_id not in self._store:
            raise KeyError(f'Image {image_id!r} not found in emphasizer registry')
        return self._store[image_id]


# ══════════════════════════════════════════════════════════════════
#  ActionDispatcher
# ══════════════════════════════════════════════════════════════════

class ActionDispatcher:
    """
    Stateless router: maps the frontend action string to the
    correct EmphasizedImage method, then returns build_response_dict().
    Keeps api.py free of if/elif chains and business logic.
    """

    _ACTION_MAP = {
        'shift':         '_dispatch_shift',
        'complex_exp':   '_dispatch_complex_exp',
        'stretch':       '_dispatch_stretch',
        'mirror':        '_dispatch_mirror',
        'even_odd':      '_dispatch_even_odd',
        'rotate':        '_dispatch_rotate',
        'differentiate': '_dispatch_differentiate',
        'integrate':     '_dispatch_integrate',
        'window':        '_dispatch_window',
        'ft_repeat':     '_dispatch_ft_repeat',
    }

    def __init__(self, registry: EmphasizerRegistry):
        self._registry = registry

    def dispatch(self, image_id: str, action: str, domain: str,
                 ft_repeat: int, params: dict,
                 stack_mode: bool = False) -> dict:
        """
        stack_mode=False  FRESH (default): reset to original each time.
        stack_mode=True   STACK: apply on top of previous result (chaining).
        The original left panels are always preserved for comparison.
        """
        img = self._registry.get(image_id)

        handler_name = self._ACTION_MAP.get(action)
        if handler_name is None:
            raise ValueError(f'Unknown action: {action!r}')

        if not stack_mode:
            # FRESH — start from the true original
            img.transformed     = img.original.copy()
            img.fft_transformed = img.fft_original.copy()
        else:
            # STACK — swap accumulated result into "original" slot so
            # every action method naturally reads from it, then restore.
            _real_orig      = img.original.copy()
            _real_fft_orig  = img.fft_original.copy()
            img.original    = img.transformed.copy()
            img.fft_original = img.fft_transformed.copy()

        getattr(self, handler_name)(img, domain, params)

        if stack_mode:
            img.original     = _real_orig
            img.fft_original = _real_fft_orig

        if ft_repeat > 1:
            img.apply_ft_repeat(ft_repeat - 1)

        return img.build_response_dict()

    # ── Private per-action dispatchers ────────────────────────────

    def _dispatch_shift(self, img, domain, p):
        img.shift(int(p.get('shiftX', 0)), int(p.get('shiftY', 0)), domain)

    def _dispatch_complex_exp(self, img, domain, p):
        img.multiply_complex_exponential(
            float(p.get('cexpU', 0)), float(p.get('cexpV', 0)), domain)

    def _dispatch_stretch(self, img, domain, p):
        img.stretch(float(p.get('stretchX', 1.0)),
                    float(p.get('stretchY', 1.0)), domain)

    def _dispatch_mirror(self, img, domain, p):
        img.mirror(str(p.get('mirrorAxis', 'horizontal')), domain)

    def _dispatch_even_odd(self, img, domain, p):
        img.make_even_odd(str(p.get('symmetry', 'even')))

    def _dispatch_rotate(self, img, domain, p):
        img.rotate(float(p.get('rotateAngle', 0)),
                   bool(p.get('expandCanvas', True)), domain)

    def _dispatch_differentiate(self, img, domain, p):
        img.differentiate(str(p.get('diffDir', 'x')), domain)

    def _dispatch_integrate(self, img, domain, p):
        img.integrate(str(p.get('intDir', 'x')), domain)

    def _dispatch_window(self, img, domain, p):
        img.apply_window(
            str(p.get('windowType', 'rectangular')),
            int(p.get('windowWidth',  256)),
            int(p.get('windowHeight', 256)),
            int(p.get('windowCX',     128)),
            int(p.get('windowCY',     128)),
            float(p.get('windowSigma', 50.0)),
            domain,
        )

    def _dispatch_ft_repeat(self, img, domain, p):
        n = int(p.get('ftRepeatCount', 1))
        img.apply_ft_repeat(n)