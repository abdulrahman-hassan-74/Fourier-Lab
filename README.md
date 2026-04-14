# 🌌 FourierLab — Precision Signal Processing Studio

**Version:** 1.0.0 (2025 Edition)  
**Core Technologies:** HTML5/JS/CSS (Frontend), Python 3.8+ (Flask, NumPy, SciPy, Pillow)

FourierLab is a comprehensive, educational web application designed to help users interactively visualize, manipulate, and comprehend 2D Fourier Transforms (FT) of images. Built with a strict separation of concerns, the application ensures that complex matrix mathematics never block the web server, providing a buttery-smooth, cyberpunk-themed interface for real-time signal processing.

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Features & Capabilities](#-features--capabilities)
3. [System Architecture](#-system-architecture)
4. [File-by-File Deep Dive](#-file-by-file-deep-dive)
5. [The Mathematical Pipeline](#-the-mathematical-pipeline)
6. [API & Data Flow](#-api--data-flow)
7. [Installation & Setup](#-installation--setup)

---

## 🔭 Project Overview

FourierLab is divided into two major educational workspaces:
* **Part A: Magnitude/Phase Mixer (Team 1)** — Allows users to combine the structural data (Phase) of one image with the brightness/intensity data (Magnitude) of another.
* **Part B: FT Properties Emphasizer (Team 2)** — Demonstrates 10 fundamental mathematical properties of the Fourier Transform, allowing users to apply transformations in either the spatial or frequency domains and observe the dual effects.

---

## ✨ Features & Capabilities

### Part A: Mixer Engine
* **Non-Destructive Scaling:** Images are resized mathematically without compounding distortion, relying on immutable original pixel references.
* **Real-time Component Extraction:** View the Magnitude, Phase, Real, or Imaginary components of any uploaded image.
* **Asynchronous Mixing:** Magnitude/Phase combination calculations are delegated to background daemon threads to prevent UI freezing. 

### Part B: Emphasizer Engine (The 10 Properties)
The Emphasizer demonstrates the following properties interactively:
1.  **Shift:** Translate an image in the spatial domain and watch the phase shift in the frequency domain.
2.  **Complex Exponential:** Multiply the spatial image by a complex exponential and observe the frequency domain shift.
3.  **Stretch:** Scale the image (watch the frequency domain compress as the spatial domain expands, and vice versa).
4.  **Mirror:** Flip the image horizontally or vertically.
5.  **Even/Odd Decomposition:** Deconstruct the signal into its symmetric (Even) and anti-symmetric (Odd) parts.
6.  **Rotate:** Rotate the spatial matrix and observe the exact same rotation in the frequency matrix.
7.  **Differentiate:** Apply X or Y derivatives to highlight edges.
8.  **Integrate:** Apply mathematical integration across the X or Y axes.
9.  **Windowing:** Apply Rectangular, Gaussian, Hamming, or Hanning windows to mitigate spectral leakage.
10. **Repeated FT:** Apply the Fourier Transform multiple times consecutively to demonstrate the spatial reversal property.

---

## 🏗 System Architecture

The most critical design philosophy of FourierLab is the **"Thin API" Rule**. 

1.  **No Math in the API:** `api.py` is strictly forbidden from importing `numpy` or `scipy`. It acts solely as a router and traffic controller.
2.  **Abstract Mathematical Foundation:** All repetitive Fourier Transform logic (FFT, IFFT, normalizations) is centralized in an abstract base class (`base.py`).
3.  **Registry Pattern for State:** Instead of sending massive complex matrices (which can be megabytes in size) back and forth over HTTP, the backend holds the images in memory using a `Registry` system. The frontend only communicates using lightweight UUID strings.

---

## 📂 File-by-File Deep Dive

### 1. `index.html` (The Frontend)
A standalone, single-page application built without heavy JavaScript frameworks.
* **Aesthetics:** Uses a cyberpunk-inspired palette (`--bg: #080b12`, cyan accents). Typography relies on `Syne` for UI displays and `Space Mono` for technical data readings.
* **Connection Polling:** Contains a `checkBackend()` function that continuously pings the Flask server, updating a visual connection bar (`✓ Backend connected` vs `✗ Cannot reach Flask backend`).
* **Dynamic Viewports:** Generates UI panels programmatically to display Spatial Original, Spatial Result, Frequency Original, and Frequency Result.

### 2. `api.py` (The Routing Layer)
A Flask-based REST API that glues the frontend to the mathematics.
* **Static Serving:** Automatically resolves paths using `os.path.dirname` to safely serve `index.html` regardless of the launch directory.
* **Concurrency Controls:** Utilizes `threading.Event()` (`_mix_abort_event`) and `threading.Lock()` (`_mix_lock`). If a user violently moves a mixing slider, the API fires an abort event to kill the currently running thread and immediately starts a new one, saving CPU cycles.
* **Error Handling:** Implements standardized JSON error wrapping (`jsonify(error=str(e))`) with appropriate HTTP status codes (400, 404, 500).

### 3. `base.py` (The Mathematical Core)
Defines the `FTImageBase` abstract class.
* **Logarithmic Scaling:** The `get_display_component` method intelligently handles magnitude by applying `np.log1p(np.abs(array))` so human eyes can actually perceive the frequency spikes.
* **Phase Mapping:** Maps raw phase angles from the `[-π, π]` range into a viewable `[0, 255]` grayscale integer array.
* **In-Memory Encoders:** The `to_data_url` method uses Python's `BytesIO` and `base64` modules to convert mathematical arrays directly into Base64 PNG strings. This means the server never pollutes the hard drive with temporary image files.

### 4. `backend_mixer.py` (Part A Engine)
Encapsulates single-image processing and multi-image mixing.
* **`ImageFTProcessor`:** Maintains `original_pixels` (immutable float64) and `raw_pixels` (working copy). 
* **Unit Phase Calculation:** During mixing, it extracts the phase direction by dividing the complex phase vector by its absolute value (`np.divide(phase_vec, pv_abs...)`), ensuring pure phase extraction without magnitude interference.

### 5. `backend_emphasizer.py` (Part B Engine)
Powers the 10 mathematical properties.
* **`EmphasizedImage`:** Tracks 4 distinct states simultaneously for a single image:
    1.  `original` (Spatial)
    2.  `transformed` (Spatial)
    3.  `fft_original` (Frequency)
    4.  `fft_transformed` (Frequency)
* **Action Dispatcher:** Uses a command pattern (`_dispatch_shift`, `_dispatch_rotate`, etc.) to securely parse incoming JSON parameters from the API and map them to SciPy/NumPy functions.

---

## 🧮 The Data Flow Pipeline

How a single image is processed from upload to display:
1.  **Upload:** User drags `cat.jpg` into the browser UI.
2.  **HTTP POST:** `index.html` converts it to a binary blob and sends it to `/api/mixer/upload`.
3.  **Ingestion:** `api.py` passes the file to `backend_mixer.py`.
4.  **Math:** The backend converts it to grayscale, stores the original pixels, and calculates the 2D Fast Fourier Transform (`complex128`).
5.  **Storage:** The image is stored in `ImageRegistry` under a unique UUID (e.g., `123e4567-e89b-12d3...`).
6.  **Extraction:** The frontend requests the "Magnitude" component of `123e4567...`.
7.  **Encoding:** `base.py` applies logarithmic scaling, converts to `uint8`, encodes as a Base64 PNG.
8.  **Render:** The browser receives the Base64 string and updates the `<img src="...">` tag instantly.

---

## 🚀 Installation & Setup

### Prerequisites
* Python 3.8 or higher.
* A modern web browser (Chrome, Firefox, Edge, Safari).

### 1. Install Dependencies
Open your terminal and install the required numerical and web routing libraries:
```bash
pip install flask flask-cors numpy scipy pillow
