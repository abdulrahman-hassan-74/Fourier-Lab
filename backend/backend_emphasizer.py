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
        # Pad
        ph = max(0, target_h - h)
        pw = max(0, target_w - w)
        arr = np.pad(arr,
                     ((ph // 2, ph - ph // 2),
                      (pw // 2, pw - pw // 2)))
        # Crop
        h, w = arr.shape
        ch = max(0, h - target_h)
        cw = max(0, w - target_w)
        arr = arr[ch // 2: ch // 2 + target_h,
                  cw // 2: cw // 2 + target_w]
        return arr

    # ─────────────────────────────────────────────────────────────
    #  Action 1 — Shift
    # ─────────────────────────────────────────────────────────────

    def shift(self, shift_x: int, shift_y: int,
              domain: str = 'spatial') -> None:
        """
        Shift image by (shift_x, shift_y) pixels.

        Spatial domain : use np.roll on original pixels.
        Frequency domain: multiply FFT by the shift-theorem phase ramp,
            then IFFT back to spatial.
        """
        if domain == 'spatial':
            shifted     = np.roll(self.original.real, shift_y, axis=0)
            shifted     = np.roll(shifted,            shift_x, axis=1)
            self.transformed     = shifted.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            H, W  = self.fft_original.shape
            u     = np.fft.fftfreq(W)              # normalised x-frequencies
            v     = np.fft.fftfreq(H)              # normalised y-frequencies
            U, V  = np.meshgrid(u, v)
            ramp  = np.exp(-1j * 2 * np.pi * (U * shift_x + V * shift_y))
            # Apply ramp in *un-shifted* FFT space
            fft_unshift = np.fft.ifftshift(self.fft_original)
            fft_shifted = fft_unshift * ramp
            self.fft_transformed = np.fft.fftshift(fft_shifted)
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 2 — Complex Exponential
    # ─────────────────────────────────────────────────────────────

    def multiply_complex_exponential(self, u0: float, v0: float,
                                     domain: str = 'spatial') -> None:
        """
        Multiply image by e^(j·2π·(u0·x/W + v0·y/H)).

        Spatial: element-wise complex multiply.
        Frequency: equivalent circular shift of spectrum by (u0, v0).
        """
        H, W = self.original.shape
        if domain == 'spatial':
            x   = np.arange(W)
            y   = np.arange(H)
            X, Y = np.meshgrid(x, y)
            exp_mat          = np.exp(1j * 2 * np.pi
                                      * (u0 * X / W + v0 * Y / H))
            self.transformed = self.original * exp_mat
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            rolled = np.roll(self.fft_original, int(round(u0)), axis=1)
            rolled = np.roll(rolled,            int(round(v0)), axis=0)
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
            src   = self.original.real
            zoomed = ndimage.zoom(src, (factor_y, factor_x), order=1)
            fitted = self._fit_to_shape(zoomed, H, W)
            self.transformed     = fitted.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            # Stretch the FFT, then IFFT back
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
        Create a mirrored / symmetric version by duplicating the image.

        axis: 'horizontal' → left | fliplr(left)  side by side
              'vertical'   → top  | flipud(top)   stacked
              'both'       → 2×2 tile with all four mirror combinations
        """
        def _mirror_array(arr: np.ndarray) -> np.ndarray:
            if axis == 'horizontal':
                return np.hstack([arr, np.fliplr(arr)])
            if axis == 'vertical':
                return np.vstack([arr, np.flipud(arr)])
            # both
            top    = np.hstack([arr,             np.fliplr(arr)])
            bottom = np.hstack([np.flipud(arr),  np.fliplr(np.flipud(arr))])
            return np.vstack([top, bottom])

        if domain == 'spatial':
            mirrored             = _mirror_array(self.original.real)
            self.transformed     = mirrored.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            fft_r  = _mirror_array(self.fft_original.real)
            fft_im = _mirror_array(self.fft_original.imag)
            self.fft_transformed = fft_r + 1j * fft_im
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 5 — Even / Odd
    # ─────────────────────────────────────────────────────────────

    def make_even_odd(self, symmetry_type: str) -> None:
        """
        Produce an even or odd version of the image around its centre.

        even: f_e(x,y) = [f(x,y) + f(-x,-y)] / 2  → purely real FT
        odd : f_o(x,y) = [f(x,y) - f(-x,-y)] / 2  → purely imaginary FT
        """
        f   = self.original.real
        f_r = np.flip(f)           # f(-x, -y)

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
        Rotate image by angle_deg degrees (CCW) via scipy.ndimage.rotate.
        expand_canvas=True keeps all pixels; False clips to original size.
        FT duality: rotating spatial by θ rotates its FT by θ.
        """
        if domain == 'spatial':
            rotated = ndimage.rotate(self.original.real, angle_deg,
                                     reshape=expand_canvas,
                                     order=1, mode='constant', cval=0)
            self.transformed     = rotated.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            fft_mag = np.abs(self.fft_original)
            fft_ph  = np.angle(self.fft_original)
            rot_mag = ndimage.rotate(fft_mag, angle_deg,
                                     reshape=expand_canvas,
                                     order=1, mode='constant', cval=0)
            rot_ph  = ndimage.rotate(fft_ph,  angle_deg,
                                     reshape=expand_canvas,
                                     order=1, mode='constant', cval=0)
            self.fft_transformed = rot_mag * np.exp(1j * rot_ph)
            self.transformed     = self._compute_ifft(self.fft_transformed)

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
        FT integration property:
            ∫f dx  ↔  F(u,v) / (j·2π·u)   (DC set to 0)

        direction: 'x' | 'y'
        """
        H, W = self.fft_original.shape
        u = np.fft.fftfreq(W)
        v = np.fft.fftfreq(H)
        U, V = np.meshgrid(u, v)

        fft_unshift = np.fft.ifftshift(self.fft_original)

        if direction == 'x':
            denom = 1j * 2 * np.pi * U
        else:
            denom = 1j * 2 * np.pi * V

        # Avoid division by zero at DC — remove DC component
        with np.errstate(divide='ignore', invalid='ignore'):
            int_fft = np.where(denom != 0,
                               fft_unshift / denom,
                               0.0 + 0.0j)

        spatial = np.fft.ifft2(int_fft)
        self.transformed     = spatial
        self.fft_transformed = self._compute_fft(self.transformed)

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
        """
        H, W = self.original.shape
        x = np.arange(W)
        y = np.arange(H)
        X, Y = np.meshgrid(x, y)

        cx, cy = center_x, center_y
        half_w, half_h = width / 2, height / 2

        if window_type == 'rectangular':
            win = ((np.abs(X - cx) <= half_w) &
                   (np.abs(Y - cy) <= half_h)).astype(float)

        elif window_type == 'gaussian':
            win = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))

        elif window_type == 'hamming':
            # Separable 2-D Hamming
            nx = np.clip((X - cx + half_w) / width, 0, 1)
            ny = np.clip((Y - cy + half_h) / height, 0, 1)
            wx = 0.54 - 0.46 * np.cos(2 * np.pi * nx)
            wy = 0.54 - 0.46 * np.cos(2 * np.pi * ny)
            mask = ((np.abs(X - cx) <= half_w) & (np.abs(Y - cy) <= half_h))
            win  = np.where(mask, wx * wy, 0.0)

        else:  # hanning
            nx = np.clip((X - cx + half_w) / width, 0, 1)
            ny = np.clip((Y - cy + half_h) / height, 0, 1)
            wx = 0.5 * (1 - np.cos(2 * np.pi * nx))
            wy = 0.5 * (1 - np.cos(2 * np.pi * ny))
            mask = ((np.abs(X - cx) <= half_w) & (np.abs(Y - cy) <= half_h))
            win  = np.where(mask, wx * wy, 0.0)

        if domain == 'spatial':
            self.transformed     = (self.original * win).astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
            fft_windowed         = (self.fft_original * win).astype(np.complex128)
            self.fft_transformed = fft_windowed
            self.transformed     = self._compute_ifft(self.fft_transformed)

    # ─────────────────────────────────────────────────────────────
    #  Action 10 — Repeated Fourier Transform
    # ─────────────────────────────────────────────────────────────

    def apply_ft_repeat(self, n_times: int) -> None:
        """
        Apply FFT n_times in sequence on top of self.transformed.

        Mathematical cycle (period 4):
            FFT¹(f) = F(u,v)
            FFT²(f) = f(-x,-y)   time-reversal
            FFT⁴(f) = f(x,y)     identity
        """
        result = self.transformed.copy()
        for _ in range(n_times):
            result = self._compute_fft(result)

        self.transformed     = result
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
        'shift':        '_dispatch_shift',
        'complex_exp':  '_dispatch_complex_exp',
        'stretch':      '_dispatch_stretch',
        'mirror':       '_dispatch_mirror',
        'even_odd':     '_dispatch_even_odd',
        'rotate':       '_dispatch_rotate',
        'differentiate':'_dispatch_differentiate',
        'integrate':    '_dispatch_integrate',
        'window':       '_dispatch_window',
        'ft_repeat':    '_dispatch_ft_repeat',
    }

    def __init__(self, registry: EmphasizerRegistry):
        self._registry = registry

    def dispatch(self, image_id: str, action: str, domain: str,
                 ft_repeat: int, params: dict) -> dict:
        img = self._registry.get(image_id)

        handler_name = self._ACTION_MAP.get(action)
        if handler_name is None:
            raise ValueError(f'Unknown action: {action!r}')

        # Reset to original before applying new action
        img.transformed     = img.original.copy()
        img.fft_transformed = img.fft_original.copy()

        # Call the specific dispatcher method
        getattr(self, handler_name)(img, domain, params)

        # Optional: apply additional FT repetitions on top
        if ft_repeat > 1:
            img.apply_ft_repeat(ft_repeat - 1)   # action already applied once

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