<div align="center">

<img width="3744" height="1120" alt="Image" src="https://github.com/user-attachments/assets/7362da1e-71d6-4672-8622-a4ef15785cfc" />

# FourierLab — Signal Processing Studio

### A full-stack interactive web application for exploring Fourier Transform properties on 2D images

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-black?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![NumPy](https://img.shields.io/badge/NumPy-scientific-blue?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-signal-blue?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org/)
[![License](https://img.shields.io/badge/License-Academic-green?style=flat-square)](LICENSE)

</div>

---

## 📖 Table of Contents

- [Project Overview](#-project-overview)
- [Architecture](#-architecture)
- [Part A — FT Magnitude/Phase Mixer](#-part-a--ft-magnitudephase-mixer)
  - [Image Viewports](#image-viewports)
  - [FT Components Display](#ft-components-display)
  - [Components Mixer](#components-mixer)
  - [Regions Mixer](#regions-mixer)
  - [Realtime Mixing & Threading](#realtime-mixing--threading)
  - [Output Ports](#output-ports)
  - [Brightness / Contrast](#brightness--contrast)
- [Part B — FT Properties Emphasizer](#-part-b--ft-properties-emphasizer)
  - [1. Shift](#1-shift)
  - [2. Complex Exponential](#2-complex-exponential)
  - [3. Stretch / Scale](#3-stretch--scale)
  - [4. Mirror](#4-mirror)
  - [5. Even / Odd Signal](#5-even--odd-signal)
  - [6. Rotate](#6-rotate)
  - [7. Differentiate](#7-differentiate)
  - [8. Integrate](#8-integrate)
  - [9. 2D Window](#9-2d-window)
  - [10. Repeated Fourier Transform](#10-repeated-fourier-transform)
  - [Domain Duality — Spatial ↔ Frequency](#domain-duality--spatial--frequency)
  - [Four-Panel Viewer](#four-panel-viewer)
- [Installation & Running](#-installation--running)
- [Project Structure](#-project-structure)
- [OOP Design & Code Practices](#-oop-design--code-practices)
- [API Reference](#-api-reference)

---

## 🌊 Project Overview

**FourierLab** is an interactive browser-based signal processing studio built as a full-stack web application. It teaches and demonstrates the mathematical properties of the **2D Discrete Fourier Transform (DFT)** visually and interactively using grayscale images as 2D signals.

The project is divided into two independent but co-hosted modes:

| Mode | Purpose |
|------|---------|
| **Part A — FT Mixer** | Mix the Fourier components (magnitude, phase, real, imaginary) of up to 4 images to produce a new image via weighted IFFT |
| **Part B — FT Emphasizer** | Apply and visualize 10 classic FT signal processing properties on a single image, in both spatial and frequency domains |

> **Why images?** A 2D grayscale image is simply a 2D signal f(x, y). All FT properties that apply to 1D signals extend naturally to 2D — making images the perfect visual medium to study them.

---

## 🏗 Architecture

```
fourierlab/
├── api.py                  ← Flask REST API (thin glue layer, zero math)
├── base.py                 ← Abstract base class: FFT/IFFT, normalise, data-URL
├── backend_mixer.py        ← Part A: ImageFTProcessor, ImageRegistry, MixerEngine
├── backend_emphasizer.py   ← Part B: EmphasizedImage, EmphasizerRegistry, ActionDispatcher
└── index.html              ← Single-page frontend (vanilla JS, no framework)
```

### Data flow

```
Browser (index.html)
      │  HTTP POST (JSON / multipart)
      ▼
  api.py  ←→  backend_mixer.py   (Part A math)
          ←→  backend_emphasizer.py (Part B math)
                    │
                 base.py  (shared FFT helpers)
```

All mathematical operations live **inside the backend classes**. `api.py` contains zero NumPy/SciPy/PIL math. The frontend is a pure HTML/CSS/JS single file that communicates via REST to `http://localhost:5000`.

---

## ⚗️ Part A — FT Magnitude/Phase Mixer

The Mixer lets you load up to **4 images** simultaneously, inspect their Fourier components, and produce a new image by combining their FFT spectra with customizable weights and frequency region masks.

### Image Viewports

Each of the 4 image slots provides two side-by-side displays:

| Display | Content |
|---------|---------|
| **Left** | Fixed — the spatial image (pixel domain) |
| **Right** | Selectable — one of: Magnitude · Phase · Real · Imaginary |

**Double-click** any viewport to open a file browser and replace that image.

<img width="1861" height="596" alt="Image" src="https://github.com/user-attachments/assets/ba70edfa-5316-4626-9276-b8b5b151563b" />

---

### FT Components Display

For each loaded image the backend computes the centred 2D FFT and exposes four display modes:

| Component | Math | Visual meaning |
|-----------|------|----------------|
| **Magnitude** | `log(1+\|F(u,v)\|)` | Energy distribution across frequencies |
| **Phase** | `∠F(u,v)` mapped to [0, 255] | Phase structure — encodes spatial arrangement |
| **Real** | `Re{F(u,v)}` normalized | Real part of the complex spectrum |
| **Imaginary** | `Im{F(u,v)}` normalized | Imaginary part of the complex spectrum |

<img width="3030" height="840" alt="Image" src="https://github.com/user-attachments/assets/3bf473e9-40c7-4ddf-9d79-f999e701b647" />

---

### Components Mixer

The output image is constructed as:

$$\text{Result} = \mathcal{F}^{-1}\left(\frac{\sum_{i} w_i \cdot F_i(u,v)}{\sum_i w_i}\right)$$

Two mixing modes are available:

| Mode | Formula applied per image |
|------|--------------------------|
| **Magnitude + Phase** | `w·\|F\| · e^(j·∠F)` — weight scales magnitude; phase is taken as-is |
| **Real + Imaginary** | `w·Re{F} + j·w·Im{F}` — weight scales both real and imaginary parts |

Each image slot has a **weight slider (0×–2×)** giving independent control.

<div align="center">
<img width="850" height="550" alt="Image" src="https://github.com/user-attachments/assets/37e53e92-8611-4598-9f89-c4031532e517" /> 
</div>
<div align="center">
  <img width="700" height="500" alt="Image" src="https://github.com/user-attachments/assets/f0c3574f-b599-4832-8a37-45e8c8c20ce0" />
</div>

---

### Regions Mixer

For each image you can choose which part of the frequency spectrum to include in the mix:

| Region | Frequencies included | Effect |
|--------|---------------------|--------|
| **Inner** (low frequencies) | Centre rectangle of the FFT | Overall structure, brightness, smooth blobs |
| **Outer** (high frequencies) | Everything outside the rectangle | Edges, fine details, textures |

- A **semi-transparent overlay rectangle** is drawn on the FT panel showing exactly which region is selected.
- A **single region-size slider (5%–95%)** applies the same rectangle size to all 4 images simultaneously — ensuring unified regions as required.
- The overlay updates in real-time as you drag the slider.

<div align="center">
<img width="1150" height="500" alt="Image" src="https://github.com/user-attachments/assets/c0fe4dde-0fc3-4220-86da-87f858a90671" />
</div>

---

### Realtime Mixing & Threading

The IFFT computation runs in a **background daemon thread** using Python's `threading` module. This prevents the Flask server from blocking.

**Cancel-and-restart pattern:** If you click Mix & Apply while a previous computation is still running, the old thread receives an abort signal via `threading.Event` and the new request starts immediately.

**Slow mode** (available in Settings ⚙): artificially inserts a configurable delay (500ms–10s) before the IFFT to simulate a bottleneck. This lets you observe and test the threading cancel behavior.

```
User clicks "Mix & Apply"
        │
        ├── Is a previous thread running?
        │       └── YES → set abort_event → join(timeout=0.5s)
        │
        └── Start new thread with fresh abort_event
                    │
                    ├── [optional slow-mode delay, checks abort every 200ms]
                    │
                    ├── Check abort_event → cancelled? → result = None
                    │
                    └── IFFT → normalize → return uint8 ndarray
```

A **progress bar** animates from 0% → 50% → 100% during the operation and auto-hides on completion.

<div align="center">
<img width="1907" height="190" alt="Image" src="https://github.com/user-attachments/assets/ae750681-1062-486c-b144-c0ca7c8095f5" />
</div>
---

### Output Ports

Mix results can be sent to one of **two output viewports** (Port 1 or Port 2). Click the port selector in the toolbar to choose the active destination before mixing. Each output port also has a component dropdown to view the result's FT.

<div align="center">
<img width="1867" height="536" alt="Image" src="https://github.com/user-attachments/assets/7f5c27f2-ebae-488b-89c1-6b6ee1198b25" />
</div>
---

### Brightness / Contrast

On **any** viewport (input images, FT panels, or output ports) you can adjust brightness and contrast via mouse drag:

| Drag direction | Effect |
|----------------|--------|
| Up / Down | Brightness (±200%) |
| Left / Right | Contrast (±200%) |

This uses the browser's CSS `filter` property applied during canvas re-draw, preserving the original data for re-application.

---

## 🔬 Part B — FT Properties Emphasizer

The Emphasizer mode lets you apply 10 classic Fourier Transform properties to a single image and observe both the spatial and frequency domain results simultaneously in a **4-panel view**.

### Domain Duality — Spatial ↔ Frequency

Every action (except Even/Odd and FT Repeat) can be applied in either domain:

| Toggle | What happens |
|--------|-------------|
| **Spatial domain** (default) | Action applied to `f(x,y)` → result shown in spatial panels; FT automatically computed for frequency panels |
| **Frequency domain** | Action applied directly to `F(u,v)` → result shown in frequency panels; IFFT automatically computed for spatial panels |

This duality illustrates that operations in one domain have corresponding dual effects in the other — the mathematical backbone of FT theory.

<img width="388" height="873" alt="Image" src="https://github.com/user-attachments/assets/da7fc086-42d5-4519-b2ee-cde7b045bc9a" />

---

### Four-Panel Viewer

| Panel | Default label | Contents |
|-------|--------------|---------|
| Top-left | SPATIAL — Original | f(x,y) the loaded image |
| Top-right | SPATIAL RESULT | f'(x,y) after applying the action |
| Bottom-left | FREQUENCY — Original | F(u,v) = FFT of original |
| Bottom-right | FREQUENCY RESULT | F'(u,v) = FFT of result |

When frequency domain mode is toggled, labels swap to reflect that the action is being applied on the spectrum side.

Each panel has its own component selector: **Image · Magnitude · Phase · Real · Imaginary**.

<img width="1536" height="711" alt="Image" src="https://github.com/user-attachments/assets/a4fbc779-0efd-4a85-9d9f-39e013c210e6" />

---

### 1. Shift

Translates the image by (Δx, Δy) pixels.

**Spatial domain:** `np.roll(f, shift_y, axis=0)` then `np.roll(..., shift_x, axis=1)` — circular wrap-around shift.

**Frequency domain (Shift Theorem):**

$$f(x - x_0,\ y - y_0) \xleftrightarrow{\mathcal{F}} F(u,v) \cdot e^{-j2\pi(u \cdot x_0 + v \cdot y_0)}$$

A spatial shift multiplies the spectrum by a linear phase ramp — **the magnitude is unchanged, only the phase shifts**.

**Controls:** Horizontal Shift slider (−256 to +256 px) · Vertical Shift slider (−256 to +256 px)

<img width="1908" height="872" alt="Image" src="https://github.com/user-attachments/assets/21ba4757-9284-46bc-b0ec-49ac04277b02" />


---

### 2. Complex Exponential

Multiplies the image by a complex sinusoidal modulator:

$$g(x, y) = f(x, y) \cdot e^{j2\pi\left(\frac{u_0 x}{W} + \frac{v_0 y}{H}\right)}$$

**Effect:** Modulation in the spatial domain = circular frequency shift in the spectrum. The DC peak in the FT moves by (u₀, v₀).

**Frequency domain:** Equivalent to a circular roll of the spectrum by (u₀, v₀) positions.

**Controls:** Frequency u₀ slider (horizontal, −128 to +128) · Frequency v₀ slider (vertical, −128 to +128)

<img width="1898" height="795" alt="Image" src="https://github.com/user-attachments/assets/5404389f-419e-4f84-9796-ddef28e399ff" />

---

### 3. Stretch / Scale

Scales the image by independent horizontal and vertical zoom factors using `scipy.ndimage.zoom`.

**FT Scaling / Similarity Theorem:**

$$f(ax, by) \xleftrightarrow{\mathcal{F}} \frac{1}{|ab|}\, F\!\left(\frac{u}{a}, \frac{v}{b}\right)$$

Stretching spatially **compresses** the spectrum and vice versa. The result is padded/cropped to maintain the original canvas size.

**Frequency domain:** The spectrum itself is zoomed, and the spatial result is obtained via IFFT.

**Controls:** Horizontal Factor slider (0.1×–5×) · Vertical Factor slider (0.1×–5×)

<img width="1897" height="797" alt="Image" src="https://github.com/user-attachments/assets/ea16c1d4-cb16-4c95-87fe-aca2fab0cd2f" />

---

### 4. Mirror

Flips the image to create a symmetric composition.

| Axis | Spatial operation | FT effect |
|------|-------------------|-----------|
| **Horizontal** | `np.fliplr(f)` | Conjugate reversal along u |
| **Vertical** | `np.flipud(f)` | Conjugate reversal along v |
| **Both** | `np.flip(f)` | 180° rotation of spectrum |

**Frequency domain:** Flip the spectrum directly.

**Controls:** Axis selector — Horizontal / Vertical / Both

> 📸 **[Screenshot: mirror both axes applied — 2×2 symmetric image in spatial, symmetric spectrum in frequency]**

---

### 5. Even / Odd Signal

Decomposes the image into its **even** or **odd** symmetric component around the image centre.

| Symmetry | Formula | FT property |
|----------|---------|-------------|
| **Even** | $f_e(x,y) = \frac{f(x,y) + f(-x,-y)}{2}$ | FT is **purely real** (zero imaginary part) |
| **Odd** | $f_o(x,y) = \frac{f(x,y) - f(-x,-y)}{2}$ | FT is **purely imaginary** (zero real part) |

`f(-x,-y)` is computed via `np.flip(f)` which performs a 180° rotation — correct for circular (DFT) signals.

**Frequency domain:** The same formula is applied directly on F(u,v).

**Controls:** Symmetry type selector — Even / Odd

<img width="1906" height="864" alt="Image" src="https://github.com/user-attachments/assets/6b42a06b-ac35-4cb2-8d52-8a775028644c" />

<img width="1905" height="817" alt="Image" src="https://github.com/user-attachments/assets/cc6d2473-d3f4-453f-ba0a-39fdae7e6480" />

---

### 6. Rotate

Rotates the image by any integer angle (0°–360° CCW).

**FT Rotation Property:**

$$f(x, y) \text{ rotated by } \theta \xleftrightarrow{\mathcal{F}} F(u, v) \text{ rotated by the same } \theta$$

**Expand canvas** mode enlarges the output canvas to prevent clipping during rotation (uses PIL's `expand=True`).

**Frequency domain:** The complex spectrum is rotated directly (real and imaginary parts separately), then IFFT for the spatial result.

**Controls:** Rotation Angle slider (0°–360°) · Expand Canvas to Fit toggle

<img width="1905" height="798" alt="Image" src="https://github.com/user-attachments/assets/fc6516c6-715e-4d47-9e44-bbda2ed10463" />

---

### 7. Differentiate

Applies the FT differentiation property to detect edges/gradients.

**FT Differentiation Property:**

$$\frac{\partial f}{\partial x} \xleftrightarrow{\mathcal{F}} j \cdot 2\pi u \cdot F(u,v)$$

$$\frac{\partial f}{\partial y} \xleftrightarrow{\mathcal{F}} j \cdot 2\pi v \cdot F(u,v)$$

**How it works:** Multiply the un-shifted FFT by the kernel `j·2πu` (or `j·2πv`), then IFFT. High frequencies (edges) are amplified; low frequencies are suppressed.

| Direction | Kernel |
|-----------|--------|
| ∂/∂x (Horizontal) | `j·2π·U` |
| ∂/∂y (Vertical) | `j·2π·V` |
| \|∇\| Gradient Magnitude | `√(|∂x|² + |∂y|²)` |

**Frequency domain:** Multiplies the spectrum itself by the kernel — differentiating the spectrum as a function of its own spatial frequency coordinates.

**Controls:** Direction selector — ∂/∂x · ∂/∂y · |∇| Gradient

<img width="1902" height="804" alt="Image" src="https://github.com/user-attachments/assets/69228fe8-3721-4699-9067-27a1beaf7925" />


---

### 8. Integrate

Applies the FT integration property — the inverse of differentiation.

**FT Integration Property:**

$$\int f\, dx \xleftrightarrow{\mathcal{F}} \frac{F(u,v)}{j \cdot 2\pi u}$$

**DC zeroed:** The DC component (u=0 or v=0) is forced to zero to avoid division by zero, removing the undefined constant of integration.

**Effect:** Suppresses high frequencies and boosts low frequencies — a low-pass smoothing/blurring effect.

**Frequency domain:** Divides the spectrum itself by the kernel, preserving the dual nature of the operation.

**Controls:** Direction selector — ∫dx Horizontal · ∫dy Vertical

> 📸 **[Screenshot: integration applied — blurred/smoothed image in spatial result, high frequencies suppressed in FT]**

---

### 9. 2D Window

Multiplies the image by a 2D window function to reduce spectral leakage. All window parameters are fully user-controllable.

**Available window types:**

| Type | Formula | Use case |
|------|---------|---------|
| **Rectangular** | `1` inside region, `0` outside | Sharpest cutoff but highest side-lobes |
| **Gaussian** | `exp(-(x²+y²) / 2σ²)` | Smooth falloff, no side-lobes |
| **Hamming** | `0.54 - 0.46·cos(2πn)` inside region | Good side-lobe suppression |
| **Hanning** | `0.5·(1 - cos(2πn))` inside region | Better side-lobe than Hamming at main-lobe cost |

**Controls:**
- Window Type — Rectangular / Gaussian / Hamming / Hanning
- Gaussian Sigma σ (Gaussian only)
- Window Width (px)
- Window Height (px)
- Center X (px)
- Center Y (px)

**Frequency domain:** Window applied directly to the spectrum — multiplying the spectrum by a window modifies the spatial image via convolution with the window's FT.

<img width="1910" height="871" alt="Image" src="https://github.com/user-attachments/assets/016f4af1-657a-40ba-b901-25562d4aabb4" />

---

### 10. Repeated Fourier Transform

Applies the FFT N times sequentially, demonstrating the **periodicity property** of the DFT:

| N (mod 4) | Result |
|-----------|--------|
| **0** | Identity — original image (scaled) |
| **1** | The frequency spectrum F(u,v) |
| **2** | Time-reversed image f(-x,-y) |
| **3** | Inverse-like transform |
| **4** | Back to original (cycle resets) |

This uses raw `np.fft.fft2` without `fftshift` in the chain — `fftshift` is display-only and must not be baked into the iteration.

**Controls:** Number of FFT Applications N (1–12)

<img width="1903" height="800" alt="Image" src="https://github.com/user-attachments/assets/a2f521ae-0263-4933-9b61-c5561f20fb89" />

---

## 🚀 Installation & Running

### Prerequisites

- Python 3.10 or higher
- pip

### Step 1 — Install dependencies

```bash
pip install flask flask-cors pillow numpy scipy
```

### Step 2 — Organize project files

Place all files in the same folder:

```
fourierlab/
├── api.py
├── base.py
├── backend_mixer.py
├── backend_emphasizer.py
└── index.html
```

### Step 3 — Start the backend

```bash
python api.py
```

You should see:
```
 * Running on http://0.0.0.0:5000
 * Debug mode: on
```

### Step 4 — Open in browser

**Option A — Recommended (served by Flask):**
```
http://localhost:5000
```

**Option B — Open index.html directly from IDE (JetBrains, VS Code):**

This also works. The JavaScript `const FLASK_BASE = 'http://localhost:5000'` constant ensures all API calls go to Flask on port 5000, regardless of which port the IDE's preview server uses.

### Backend Connection Status

When the page loads, it automatically checks the Flask connection and shows a **status indicator** in the top bar:

| Indicator | Meaning |
|-----------|---------|
| 🟡 Connecting… | Initial connection check in progress |
| 🟢 Backend connected | Flask is running, all endpoints reachable |
| 🔴 Offline — click to retry | Flask is not running or unreachable |

A **settings panel** (⚙ icon) shows per-endpoint status for the server root, Mixer API, and Emphasizer API.

---

## 📁 Project Structure

```
fourierlab/
│
├── base.py                         ← Abstract base (FTImageBase)
│   ├── _normalize(arr)             ← Linear stretch → uint8
│   ├── _compute_fft(array)         ← Centred 2D FFT
│   ├── _compute_ifft(fft_array)    ← Inverse centred 2D FFT
│   ├── get_display_component()     ← Extract Mag/Phase/Real/Imag for display
│   └── to_data_url()               ← uint8 array → base64 PNG data URL
│
├── backend_mixer.py                ← Part A backend
│   ├── ImageFTProcessor            ← One image + its FFT; resize; component getters
│   ├── ImageRegistry               ← UUID → ImageFTProcessor store
│   └── MixerEngine                 ← Weighted IFFT mix; thread runner; abort logic
│
├── backend_emphasizer.py           ← Part B backend
│   ├── EmphasizedImage             ← All 10 FT property operations
│   │   ├── shift()
│   │   ├── multiply_complex_exponential()
│   │   ├── stretch()
│   │   ├── mirror()
│   │   ├── make_even_odd()
│   │   ├── rotate()
│   │   ├── differentiate()         ← Full spatial + frequency domain support
│   │   ├── integrate()             ← Full spatial + frequency domain support
│   │   ├── apply_window()
│   │   └── apply_ft_repeat()
│   ├── EmphasizerRegistry          ← UUID → EmphasizedImage store
│   └── ActionDispatcher            ← Stateless string→method router
│
├── api.py                          ← Flask REST endpoints (no math)
│   ├── GET  /                      ← Serve index.html
│   ├── GET  /health                ← Connection check
│   ├── POST /api/mixer/upload      ← Register image in mixer
│   ├── POST /api/mixer/ft_component← Get FT display for a component
│   ├── POST /api/mixer/mix         ← Run weighted IFFT mix
│   ├── POST /api/mixer/resize      ← Unify sizes, return new thumbnails
│   ├── POST /api/emphasizer/upload ← Register image in emphasizer
│   ├── POST /api/emphasizer/ft     ← Get FT display
│   ├── POST /api/emphasizer/apply  ← Apply an action, return 4-panel result
│   └── POST /api/emphasizer/get_component ← Get one panel component view
│
└── index.html                      ← Single-page frontend
    ├── BackendStatus               ← Connection polling, status pill, banner
    ├── Backend                     ← HTTP bridge (all calls to FLASK_BASE:5000)
    ├── MixerState + Mixer          ← Part A UI logic
    └── EmpState + Emp              ← Part B UI logic
```

---

## 🎯 OOP Design & Code Practices

### Inheritance hierarchy

```
FTImageBase  (base.py)          ← ABC with all shared math
    │
    ├── ImageFTProcessor        ← Part A: one mixer image slot
    └── EmphasizedImage         ← Part B: one emphasizer image
```

### Design principles applied

| Principle | How it's applied |
|-----------|-----------------|
| **Encapsulation** | All math lives inside class methods — zero NumPy/SciPy in `api.py` |
| **Inheritance** | `_compute_fft`, `_compute_ifft`, `get_display_component`, `to_data_url` inherited from base; never duplicated |
| **Single Responsibility** | `api.py` only routes HTTP; `MixerEngine` only computes; `ImageRegistry` only stores |
| **DRY (No repetition)** | The 5 shared helpers in `FTImageBase` serve both Part A and Part B without any code duplication |
| **Strategy / Dispatcher** | `ActionDispatcher._ACTION_MAP` maps string names to method names — adding a new action requires only 2 lines |

### Thread safety

The mixer uses a `threading.Lock` around the abort/restart pattern and a `threading.Event` for cooperative cancellation. This prevents race conditions when the user requests a new mix before the previous one finishes.

---

## 📡 API Reference

All endpoints expect and return JSON (except file uploads which use `multipart/form-data`).

### Part A — Mixer

| Method | Endpoint | Payload | Returns |
|--------|----------|---------|---------|
| POST | `/api/mixer/upload` | `multipart: image=<file>` | `{image_id, thumbnail, width, height}` |
| POST | `/api/mixer/ft_component` | `{image_id, component}` | `{data_url}` |
| POST | `/api/mixer/mix` | `{image_ids[], weights_a[], weights_b[], regions[], region_size, component_mode, resize_policy, keep_aspect, slowMode, delay}` | `{result_data_url, result_image_id}` |
| POST | `/api/mixer/resize` | `{image_ids[], resize_policy, keep_aspect}` | `{results: {id: {width, height, thumbnail}}}` |

### Part B — Emphasizer

| Method | Endpoint | Payload | Returns |
|--------|----------|---------|---------|
| POST | `/api/emphasizer/upload` | `multipart: image=<file>` | `{image_id, thumbnail, width, height}` |
| POST | `/api/emphasizer/ft` | `{image_id, component}` | `{data_url}` |
| POST | `/api/emphasizer/apply` | `{image_id, action, domain, ft_repeat, params{}, stack_mode}` | `{spatial_original, spatial_result, freq_original, freq_result}` each with `{image_url, magnitude_url, phase_url, real_url, imaginary_url}` |
| POST | `/api/emphasizer/get_component` | `{image_id, panel, component}` | `{data_url}` |

### `component` values

`magnitude` · `phase` · `real` · `imaginary` · `image`

### `action` values

`shift` · `complex_exp` · `stretch` · `mirror` · `even_odd` · `rotate` · `differentiate` · `integrate` · `window` · `ft_repeat`

---

<div align="center">

---

## 👥 Team

| Name | GitHub |
|---|---|
| Abdullah Gamil | [@AbdullahGamil05](https://github.com/AbdullahGamil05) |
| Abdulrahman Hassan | [@AbdulrahmanHassan](https://github.com/abdulrahman-hassan-74) |
| Saga Sadek | [@SagaSadek](https://github.com/saga913) |
| Alaa Essam | [@AlaaEssam](https://github.com/Alaa-Essam5) |

---

**FourierLab** — *Seeing the invisible structure of images*

</div>
