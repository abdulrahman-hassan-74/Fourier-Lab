"""
backend_emphasizer.py  (Team 2)
================================
Backend logic for Part B: FT Properties Emphasizer.

ALL mathematical operations are encapsulated inside EmphasizedImage.
The API layer (api.py) must NOT import numpy or scipy directly.

Inherits shared FFT helpers from base.FTImageBase.

Implements all 10 required FT properties with correct FT duality:
  1  Shift                 ↔  Multiply by complex exponential
  2  Complex Exponential   ↔  Shift in frequency
  3  Stretch               ↔  Compress in frequency (1/factor)
  4  Mirror                ↔  Conjugate flip / symmetry in frequency
  5  Even / Odd            (symmetric/antisymmetric decomposition)
  6  Rotate                ↔  Rotate spectrum by same angle
  7  Differentiate         ↔  Multiply by j·2π·freq
  8  Integrate             ↔  Divide by j·2π·freq
  9  Window                ↔  Convolve in dual domain (applied directly)
 10  Repeated Fourier Transform (applied on top)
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

    State model
    -----------
    - original / fft_original: immutable reference for comparison
    - transformed / fft_transformed: current working state (stacking happens here)
    """

    def __init__(self, image_id: str):
        self.image_id = image_id
        self.original = None
        self.transformed = None
        self.fft_original = None
        self.fft_transformed = None

    # ── Load ─────────────────────────────────────────────────────

    def load_image(self, pil_image: Image.Image) -> None:
        grey = pil_image.convert('L')
        self.original = np.array(grey, dtype=np.complex128)
        self.fft_original = self._compute_fft(self.original)

        # working state starts as original
        self.transformed = self.original.copy()
        self.fft_transformed = self.fft_original.copy()

    # ── Current-state getters ─────────────────────────────────────

    def _spatial_input(self, stack_mode: bool) -> np.ndarray:
        """Return the spatial input array for this action."""
        return self.transformed if stack_mode else self.original

    def _freq_input(self, stack_mode: bool) -> np.ndarray:
        """Return the frequency input (centered FFT) array for this action."""
        return self.fft_transformed if stack_mode else self.fft_original

    # ── Build response dict ───────────────────────────────────────

    def build_response_dict(self) -> dict:
        """
        Package all four panels into a JSON-serialisable dict.
        Each panel contains urls for image/magnitude/phase/real/imaginary.
        """
        def _panel(arr: np.ndarray) -> dict:
            return {
                'image_url': self.to_data_url(self.get_display_component(arr, 'image')),
                'magnitude_url': self.to_data_url(self.get_display_component(arr, 'magnitude')),
                'phase_url': self.to_data_url(self.get_display_component(arr, 'phase')),
                'real_url': self.to_data_url(self.get_display_component(arr, 'real')),
                'imaginary_url': self.to_data_url(self.get_display_component(arr, 'imaginary')),
            }

        return {
            'spatial_original': _panel(self.original),
            'spatial_result': _panel(self.transformed),
            'freq_original': _panel(self.fft_original),
            'freq_result': _panel(self.fft_transformed),
        }

    # ── Thumbnail ─────────────────────────────────────────────────

    def get_thumbnail_data_url(self, max_size: int = 512) -> str:
        arr = self.get_display_component(self.original, 'image')
        img = Image.fromarray(arr)
        img.thumbnail((max_size, max_size), Image.LANCZOS)
        return self.to_data_url(np.array(img, dtype=np.uint8))

    # ── Internal helper: set results from spatial array ───────────

    def _set_from_spatial(self, spatial: np.ndarray) -> None:
        """Store spatial result and derive its FFT."""
        self.transformed = np.asarray(spatial, dtype=np.complex128)
        self.fft_transformed = self._compute_fft(self.transformed)

    # ── Internal helper: set results from frequency array ─────────

    def _set_from_freq(self, fft: np.ndarray) -> None:
        """Store frequency result and derive its IFFT (spatial result)."""
        self.fft_transformed = np.asarray(fft, dtype=np.complex128)
        self.transformed = self._compute_ifft(self.fft_transformed)

    # ── Helper: pad/crop to target shape ─────────────────────────

    @staticmethod
    def _fit_to_shape(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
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

    # ── Helper: phase ramp (shift theorem) ────────────────────────

    @staticmethod
    def _shift_ramp(H: int, W: int, shift_x: float, shift_y: float) -> np.ndarray:
        """
        Phase ramp for shift theorem in UN-SHIFTED FFT coordinates:
            e^{-j2π(u·dx/W + v·dy/H)}
        """
        u = np.fft.fftfreq(W)
        v = np.fft.fftfreq(H)
        U, V = np.meshgrid(u, v)
        return np.exp(-1j * 2 * np.pi * (U * shift_x + V * shift_y))

    # ── Helper: complex exponential modulation in spatial ─────────

    @staticmethod
    def _exp_modulation(H: int, W: int, u0: float, v0: float) -> np.ndarray:
        """
        Complex exponential modulation in the spatial domain:
            e^{j2π(u0·x/W + v0·y/H)}
        """
        x = np.arange(W)
        y = np.arange(H)
        X, Y = np.meshgrid(x, y)
        return np.exp(1j * 2 * np.pi * (u0 * X / W + v0 * Y / H))

    # ─────────────────────────────────────────────────────────────
    #  Action 1 — Shift  (Duality: spatial shift ↔ freq phase ramp,
    #                     freq shift ↔ spatial complex exponential)
    # ─────────────────────────────────────────────────────────────

    def shift(self, shift_x: int, shift_y: int, domain: str = 'spatial',
              stack_mode: bool = False) -> None:
        """
        Required behavior for the lab (duality illustration):
        - domain='spatial': shift the spatial image (roll). FFT shows phase ramp effect.
        - domain='frequency': shift the spectrum (roll). Spatial result becomes complex exponential modulation.
        """
        # Use current state depending on stacking
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)

        H, W = spatial_in.shape

        if domain == 'spatial':
            rolled = np.roll(spatial_in.real, int(shift_y), axis=0)
            rolled = np.roll(rolled, int(shift_x), axis=1)
            self._set_from_spatial(rolled)

        else:
            # Shift IN FREQUENCY (roll the centered spectrum)
            fft_shifted = np.roll(fft_in, int(shift_y), axis=0)
            fft_shifted = np.roll(fft_shifted, int(shift_x), axis=1)
            self._set_from_freq(fft_shifted)

    # ─────────────────────────────────────────────────────────────
    #  Action 2 — Complex Exponential (Modulation)
    # ─────────────────────────────────────────────────────────────

    def multiply_complex_exponential(self, u0: float, v0: float,
                                     domain: str = 'spatial',
                                     stack_mode: bool = False) -> None:
        """
        FT Modulation Property:
            f(x,y)·e^{j2π(u0·x/W + v0·y/H)} ↔ F(u-u0, v-v0)
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)

        H, W = spatial_in.shape

        if domain == 'spatial':
            exp_mat = self._exp_modulation(H, W, u0, v0)
            modulated = spatial_in * exp_mat
            self._set_from_spatial(modulated)
        else:
            sy = int(round(v0))
            sx = int(round(u0))
            fft_shifted = np.roll(fft_in, sy, axis=0)
            fft_shifted = np.roll(fft_shifted, sx, axis=1)
            self._set_from_freq(fft_shifted)

    # ─────────────────────────────────────────────────────────────
    #  Action 3 — Stretch (Scaling)
    # ─────────────────────────────────────────────────────────────

    def stretch(self, factor_x: float, factor_y: float,
                domain: str = 'spatial',
                stack_mode: bool = False) -> None:
        """
        FT Scaling Property:
            f(ax, by) ↔ (1/|ab|) · F(u/a, v/b)
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)

        H, W = spatial_in.shape
        factor_x = max(float(factor_x), 0.01)
        factor_y = max(float(factor_y), 0.01)

        if domain == 'spatial':
            src = spatial_in.real
            zoomed = ndimage.zoom(src, (factor_y, factor_x), order=1)
            fitted = self._fit_to_shape(zoomed, H, W)
            self._set_from_spatial(fitted)
        else:
            inv_fx = 1.0 / factor_x
            inv_fy = 1.0 / factor_y

            fft_real = ndimage.zoom(fft_in.real, (inv_fy, inv_fx), order=1)
            fft_imag = ndimage.zoom(fft_in.imag, (inv_fy, inv_fx), order=1)

            fft_real_fit = self._fit_to_shape(fft_real, H, W)
            fft_imag_fit = self._fit_to_shape(fft_imag, H, W)

            scale = 1.0 / abs(factor_x * factor_y)
            fft_new = (fft_real_fit + 1j * fft_imag_fit) * scale
            self._set_from_freq(fft_new)

    # ─────────────────────────────────────────────────────────────
    #  Action 4 — Mirror / Duplicate symmetry
    # ─────────────────────────────────────────────────────────────

    def mirror(self, axis: str, domain: str = 'spatial',
               stack_mode: bool = False) -> None:
        """
        Mirror by duplication in the chosen axis.
        In frequency domain, mirror the spectrum then IFFT.
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)

        H, W = spatial_in.shape

        def _tile(arr: np.ndarray, ax: str) -> np.ndarray:
            if ax == 'horizontal':
                return np.hstack([arr, np.fliplr(arr)])
            if ax == 'vertical':
                return np.vstack([arr, np.flipud(arr)])
            top = np.hstack([arr, np.fliplr(arr)])
            bottom = np.flipud(top)
            return np.vstack([top, bottom])

        def _resize_back(arr: np.ndarray) -> np.ndarray:
            if np.iscomplexobj(arr):
                r = np.array(Image.fromarray(arr.real.astype(np.float32)).resize((W, H), Image.LANCZOS), dtype=np.float64)
                im = np.array(Image.fromarray(arr.imag.astype(np.float32)).resize((W, H), Image.LANCZOS), dtype=np.float64)
                return r + 1j * im
            return np.array(Image.fromarray(arr.astype(np.float32)).resize((W, H), Image.LANCZOS), dtype=np.float64)

        if domain == 'spatial':
            tiled = _tile(spatial_in.real, axis)
            fitted = _resize_back(tiled)
            self._set_from_spatial(fitted)
        else:
            tiled = _tile(fft_in, axis)
            fitted = _resize_back(tiled)
            self._set_from_freq(fitted)

    # ─────────────────────────────────────────────────────────────
    #  Action 5 — Even / Odd decomposition
    # ─────────────────────────────────────────────────────────────

    def make_even_odd(self, symmetry_type: str, domain: str = 'spatial',
                      stack_mode: bool = False) -> None:
        """
        even: (f + f(-x,-y))/2
        odd : (f - f(-x,-y))/2
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)

        if domain == 'spatial':
            f = spatial_in.real
            f_r = np.flip(f)
            out = (f + f_r) / 2.0 if symmetry_type == 'even' else (f - f_r) / 2.0
            self._set_from_spatial(out)
        else:
            F = fft_in
            F_r = np.flip(F)
            out_fft = (F + F_r) / 2.0 if symmetry_type == 'even' else (F - F_r) / 2.0
            self._set_from_freq(out_fft)

    # ─────────────────────────────────────────────────────────────
    #  Action 6 — Rotate
    # ─────────────────────────────────────────────────────────────

    def rotate(self, angle_deg: float, expand_canvas: bool = True,
               domain: str = 'spatial', stack_mode: bool = False) -> None:
        """
        Rotating f by θ ↔ Rotating F by θ.
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)
        H, W = spatial_in.shape

        def _rotate_array(arr: np.ndarray, angle: float, expand: bool) -> np.ndarray:
            if np.iscomplexobj(arr):
                r_img = Image.fromarray(arr.real.astype(np.float32))
                i_img = Image.fromarray(arr.imag.astype(np.float32))
                # PIL rotate is CCW for positive angle; keep that consistent
                r_rot = np.array(r_img.rotate(angle, expand=expand, fillcolor=0), dtype=np.float64)
                i_rot = np.array(i_img.rotate(angle, expand=expand, fillcolor=0), dtype=np.float64)
                return r_rot + 1j * i_rot
            pil = Image.fromarray(arr.astype(np.float32))
            return np.array(pil.rotate(angle, expand=expand, fillcolor=0), dtype=np.float64)

        if domain == 'spatial':
            rotated = _rotate_array(spatial_in.real, float(angle_deg), bool(expand_canvas))
            # If expand changed shape, fit back
            if rotated.shape != (H, W):
                rotated = self._fit_to_shape(rotated, H, W)
            self._set_from_spatial(rotated)
        else:
            fft_rot = _rotate_array(fft_in, float(angle_deg), bool(expand_canvas))
            if fft_rot.shape != (H, W):
                fft_r = self._fit_to_shape(fft_rot.real, H, W)
                fft_i = self._fit_to_shape(fft_rot.imag, H, W)
                fft_rot = fft_r + 1j * fft_i
            self._set_from_freq(fft_rot)

    # ───────���─────────────────────────────────────────────────────
    #  Action 7 — Differentiate
    # ─────────────────────────────────────────────────────────────

    def differentiate(self, direction: str, domain: str = 'spatial',
                      stack_mode: bool = False) -> None:
        """
        ∂f/∂x ↔ j·2π·u·F
        ∂f/∂y ↔ j·2π·v·F
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)
        H, W = spatial_in.shape

        u = np.fft.fftfreq(W)
        v = np.fft.fftfreq(H)
        U, V = np.meshgrid(u, v)

        if domain == 'spatial':
            # Differentiate via frequency multiplication then IFFT
            # Use UN-SHIFTED fft coordinates
            fft_raw = np.fft.ifftshift(fft_in)

            if direction == 'x':
                diff_fft = fft_raw * (1j * 2 * np.pi * U)
                spatial = np.fft.ifft2(diff_fft)
            elif direction == 'y':
                diff_fft = fft_raw * (1j * 2 * np.pi * V)
                spatial = np.fft.ifft2(diff_fft)
            else:
                dx = np.fft.ifft2(fft_raw * (1j * 2 * np.pi * U))
                dy = np.fft.ifft2(fft_raw * (1j * 2 * np.pi * V))
                spatial = np.sqrt(np.abs(dx) ** 2 + np.abs(dy) ** 2).astype(np.complex128)

            self._set_from_spatial(spatial)

        else:
            # Frequency-domain: multiply centered spectrum by centered freqs
            u_c = np.fft.fftshift(u)
            v_c = np.fft.fftshift(v)
            Uc, Vc = np.meshgrid(u_c, v_c)

            if direction == 'x':
                kernel = 1j * 2 * np.pi * Uc
            elif direction == 'y':
                kernel = 1j * 2 * np.pi * Vc
            else:
                kx = 1j * 2 * np.pi * Uc
                ky = 1j * 2 * np.pi * Vc
                kernel = np.sqrt(np.abs(kx) ** 2 + np.abs(ky) ** 2)

            self._set_from_freq(fft_in * kernel)

    # ─────────────────────────────────────────────────────────────
    #  Action 8 — Integrate
    # ─────────────────────────────────────────────────────────────

    def integrate(self, direction: str, domain: str = 'spatial',
                  stack_mode: bool = False) -> None:
        """
        ∫f dx ↔ F/(j·2π·u), DC=0
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)
        H, W = spatial_in.shape

        u = np.fft.fftfreq(W)
        v = np.fft.fftfreq(H)
        U, V = np.meshgrid(u, v)

        EPS = 1e-10

        if domain == 'spatial':
            fft_raw = np.fft.ifftshift(fft_in)

            if direction == 'x':
                denom = 1j * 2 * np.pi * U
                mask = np.abs(U) > EPS
            else:
                denom = 1j * 2 * np.pi * V
                mask = np.abs(V) > EPS

            safe = np.where(mask, denom, 1.0)
            int_fft = np.where(mask, fft_raw / safe, 0.0)
            spatial = np.fft.ifft2(int_fft)
            self._set_from_spatial(spatial)

        else:
            u_c = np.fft.fftshift(u)
            v_c = np.fft.fftshift(v)
            Uc, Vc = np.meshgrid(u_c, v_c)

            if direction == 'x':
                denom = 1j * 2 * np.pi * Uc
                mask = np.abs(Uc) > EPS
            else:
                denom = 1j * 2 * np.pi * Vc
                mask = np.abs(Vc) > EPS

            safe = np.where(mask, denom, 1.0)
            fft_new = np.where(mask, fft_in / safe, 0.0)
            self._set_from_freq(fft_new)



    def apply_window(self, window_type: str, width: int, height: int,
                     sigma: float = 50.0,
                     stride: int = 1,
                     domain: str = 'spatial',
                     stack_mode: bool = False) -> None:
        """
        Convolve the image with a 2-D window kernel.
        The kernel is anchored at the top-left (start of the image) rather than the center.
        """
        spatial_in = self._spatial_input(stack_mode)
        fft_in = self._freq_input(stack_mode)

        H, W = spatial_in.shape
        stride = max(int(stride), 1)
        # Clamp kernel to image size — scipy.ndimage.convolve crashes when
        # kernel is larger than the input along any axis.
        kh = max(1, min(int(height), H))
        kw = max(1, min(int(width),  W))

        # ── 1. Build pristine, perfectly centered window kernels ─────────────
        # Instead of arbitrary center_x/y, we center the math to prevent distortion
        x_k = np.arange(kw) - (kw - 1) / 2.0
        y_k = np.arange(kh) - (kh - 1) / 2.0
        Xk, Yk = np.meshgrid(x_k, y_k)

        if window_type == 'rectangular':
            # A rectangular window over the defined w/h is just 1s
            kernel = np.ones((kh, kw), dtype=float)

        elif window_type == 'gaussian':
            sig = max(float(sigma), 1.0)
            kernel = np.exp(-(Xk ** 2 + Yk ** 2) / (2 * sig ** 2))

        elif window_type == 'hamming':
            nx = (Xk + (kw - 1) / 2.0) / (kw - 1) if kw > 1 else 0.5
            ny = (Yk + (kh - 1) / 2.0) / (kh - 1) if kh > 1 else 0.5
            kernel = (0.54 - 0.46 * np.cos(2 * np.pi * nx)) * \
                     (0.54 - 0.46 * np.cos(2 * np.pi * ny))

        else:  # hanning
            nx = (Xk + (kw - 1) / 2.0) / (kw - 1) if kw > 1 else 0.5
            ny = (Yk + (kh - 1) / 2.0) / (kh - 1) if kh > 1 else 0.5
            kernel = (0.5 * (1 - np.cos(2 * np.pi * nx))) * \
                     (0.5 * (1 - np.cos(2 * np.pi * ny)))

        # Normalize kernel so that the convolution preserves image intensity.
        # Without this, a large rectangular kernel multiplies the image by kh*kw.
        k_sum = kernel.sum()
        if k_sum > 0:
            kernel = kernel / k_sum

        # ── 2. Anchor convolution to the top-left ────────────────────────────
        # scipy origin shifts the kernel center by that many pixels.
        # To anchor top-left we need origin = -(ksize // 2).
        # For even kernels scipy requires |origin| <= (ksize-1)//2, so clamp.
        origin_y = -(kh // 2)
        origin_x = -(kw // 2)
        # Clamp to the allowed range scipy enforces
        origin_y = max(origin_y, -((kh - 1) // 2))
        origin_x = max(origin_x, -((kw - 1) // 2))

        def _strided_convolve(data: np.ndarray) -> np.ndarray:
            # We use 'convolve' instead of 'correlate' for correct math
            full = ndimage.convolve(data, kernel, mode='constant', cval=0.0, origin=(origin_y, origin_x))

            if stride == 1:
                return full

            # Keep only every stride-th sample; all other pixels become 0
            mask = np.zeros_like(full)
            mask[::stride, ::stride] = 1
            return full * mask

        if domain == 'spatial':
            out = _strided_convolve(spatial_in.real)
            self._set_from_spatial(out.astype(np.complex128))
        else:
            # ndimage.convolve does not support complex dtypes natively;
            # convolve real and imaginary parts independently.
            out_r = _strided_convolve(np.asarray(fft_in.real, dtype=float))
            out_i = _strided_convolve(np.asarray(fft_in.imag, dtype=float))
            self._set_from_freq((out_r + 1j * out_i).astype(np.complex128))

    # ─────────────────────────────────────────────────────────────
    #  Action 10 — Repeated Fourier Transform
    # ─────────────────────────────────────────────────────────────

    def apply_ft_repeat(self, n_times: int) -> None:
        """
        Apply FFT n_times in sequence starting from the current transformed image.

        The DFT has period 4 (up to a scale).
        """
        effective = max(int(n_times), 0) % 4

        result = self.transformed.astype(complex)

        for _ in range(effective):
            result = np.fft.fft2(result)

        if effective % 2 == 1:
            display = np.fft.fftshift(result)
            display = np.log1p(np.abs(display))
            p99 = np.percentile(display, 99)
            display = np.clip(display, 0, p99)
            mn, mx = display.min(), display.max()
            if mx > mn:
                display = (display - mn) / (mx - mn) * 255
            self.transformed = display.astype(np.complex128)
            self.fft_transformed = self._compute_fft(self.transformed)
        else:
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
    Stateless router: maps the frontend action string to the correct EmphasizedImage method.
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
        stack_mode=False  FRESH: reset working state to original each time.
        stack_mode=True   STACK: apply on top of previous transformed state.

        original/fft_original are ALWAYS preserved for comparison.
        """
        img = self._registry.get(image_id)

        handler_name = self._ACTION_MAP.get(action)
        if handler_name is None:
            raise ValueError(f'Unknown action: {action!r}')

        # Fresh: reset working state each time
        if not stack_mode:
            img.transformed = img.original.copy()
            img.fft_transformed = img.fft_original.copy()

        # Dispatch action (it will use current state based on stack_mode)
        getattr(self, handler_name)(img, domain, params, stack_mode=stack_mode)

        # Apply FT repeat on top (ft_repeat=1 => no extra repeat)
        if ft_repeat > 1:
            img.apply_ft_repeat(ft_repeat)

        return img.build_response_dict()

    # ── Private per-action dispatchers ────────────────────────────

    def _dispatch_shift(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.shift(int(p.get('shiftX', 0)), int(p.get('shiftY', 0)),
                  domain, stack_mode=stack_mode)

    def _dispatch_complex_exp(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.multiply_complex_exponential(float(p.get('cexpU', 0)),
                                         float(p.get('cexpV', 0)),
                                         domain, stack_mode=stack_mode)

    def _dispatch_stretch(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.stretch(float(p.get('stretchX', 1.0)),
                    float(p.get('stretchY', 1.0)),
                    domain, stack_mode=stack_mode)

    def _dispatch_mirror(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.mirror(str(p.get('mirrorAxis', 'horizontal')),
                   domain, stack_mode=stack_mode)

    def _dispatch_even_odd(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.make_even_odd(str(p.get('symmetry', 'even')),
                          domain, stack_mode=stack_mode)

    def _dispatch_rotate(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.rotate(float(p.get('rotateAngle', 0)),
                   bool(p.get('expandCanvas', True)),
                   domain, stack_mode=stack_mode)

    def _dispatch_differentiate(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.differentiate(str(p.get('diffDir', 'x')),
                          domain, stack_mode=stack_mode)

    def _dispatch_integrate(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.integrate(str(p.get('intDir', 'x')),
                      domain, stack_mode=stack_mode)

    def _dispatch_window(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        img.apply_window(
            str(p.get('windowType', 'rectangular')),
            max(1, int(p.get('windowWidth',  64))),
            max(1, int(p.get('windowHeight', 64))),
            max(1.0, float(p.get('windowSigma', 20.0))),
            max(1, int(p.get('windowStride', 1))),
            domain, stack_mode=stack_mode
        )

    def _dispatch_ft_repeat(self, img: EmphasizedImage, domain: str, p: dict, stack_mode: bool):
        # ft_repeat action applies independently (domain irrelevant here)
        n = int(p.get('ftRepeatCount', 1))
        img.apply_ft_repeat(n)