"""
api.py  — Flask REST API (thin glue layer)
==========================================
ALL mathematical work is delegated to backend_mixer / backend_emphasizer.
This file contains NO numpy, scipy, or PIL Image math.

Run:  python api.py
"""

import os
import threading
from io import BytesIO

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image

from backend_mixer import ImageRegistry, MixerEngine
from backend_emphasizer import EmphasizerRegistry, ActionDispatcher

# Always resolve paths relative to this file so the app works regardless
# of which directory you launch it from (fixes 404 on "/" in IDEs like PyCharm).
_HERE = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# ── Shared singletons ────────────────────────────────────────────
mixer_registry  = ImageRegistry()
mixer_engine    = MixerEngine(mixer_registry)
emp_registry    = EmphasizerRegistry()
emp_dispatcher  = ActionDispatcher(emp_registry)

_mix_abort_event = threading.Event()
_mix_thread: threading.Thread | None = None
_mix_lock        = threading.Lock()


# ════════════════════════════════════════════════════════════════
#  Static serving
# ════════════════════════════════════════════════════════════════

@app.route('/')
def serve_index():
    return send_from_directory(_HERE, 'index.html')


@app.route('/health')
def health():
    """Lightweight health-check (used by IDE live-reload pollers)."""
    return jsonify(status='ok')


# ════════════════════════════════════════════════════════════════
#  PART A — Mixer
# ════════════════════════════════════════════════════════════════

@app.route('/api/mixer/upload', methods=['POST'])
def mixer_upload():
    if 'image' not in request.files:
        return jsonify(error='No image in request'), 400
    try:
        data     = request.files['image'].read()
        pil_img  = Image.open(BytesIO(data))
        image_id = mixer_registry.register(pil_img)
        proc     = mixer_registry.get(image_id)
        w, h     = proc.size
        thumb    = proc.get_thumbnail_data_url()
        return jsonify(image_id=image_id, thumbnail=thumb,
                       width=w, height=h)
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/mixer/resize', methods=['POST'])
def mixer_resize():
    """
    Immediately unify image sizes according to the chosen policy and return
    the new thumbnail + dimensions for every affected image so the frontend
    can refresh the viewports without waiting for Mix & Apply.
    """
    body         = request.get_json(force=True) or {}
    image_ids    = body.get('image_ids', [])
    resize_policy = body.get('resize_policy', 'smallest')
    keep_aspect  = bool(body.get('keep_aspect', True))

    valid_ids = [iid for iid in image_ids if iid]
    if not valid_ids:
        return jsonify(error='No valid images'), 400
    try:
        mixer_registry.unify_sizes(valid_ids, resize_policy, keep_aspect)
        results = {}
        for iid in valid_ids:
            proc  = mixer_registry.get(iid)
            w, h  = proc.size
            thumb = proc.get_thumbnail_data_url()
            results[iid] = {'width': int(w), 'height': int(h), 'thumbnail': thumb}
        return jsonify(results=results)
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/mixer/reset_sizes', methods=['POST'])
def mixer_reset_sizes():
    """
    Restore every listed image to its original (upload-time) dimensions
    and recompute their FFTs, then return fresh thumbnails + sizes.
    """
    body      = request.get_json(force=True) or {}
    image_ids = body.get('image_ids', [])

    valid_ids = [iid for iid in image_ids if iid]
    if not valid_ids:
        return jsonify(error='No valid images'), 400
    try:
        results = {}
        for iid in valid_ids:
            proc      = mixer_registry.get(iid)
            ow, oh    = proc.original_size
            # Restore from original without any aspect padding
            proc.resize_to(ow, oh, keep_aspect=False)
            thumb = proc.get_thumbnail_data_url()
            results[iid] = {'width': int(ow), 'height': int(oh), 'thumbnail': thumb}
        return jsonify(results=results)
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/mixer/ft_component', methods=['POST'])
def mixer_ft_component():
    body      = request.get_json(force=True) or {}
    image_id  = body.get('image_id')
    component = body.get('component', 'magnitude')
    if not image_id:
        return jsonify(error='Missing image_id'), 400
    try:
        proc    = mixer_registry.get(image_id)
        arr     = proc.get_component_array(component)
        data_url = proc.to_data_url(arr)
        return jsonify(data_url=data_url)
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/mixer/mix', methods=['POST'])
def mixer_mix():
    global _mix_abort_event, _mix_thread

    body = request.get_json(force=True) or {}

    image_ids      = body.get('image_ids',      [None]*4)
    weights_a      = body.get('weights_a',      body.get('weights', [1.0]*4))
    weights_b      = body.get('weights_b',      body.get('weights', [1.0]*4))
    regions        = body.get('regions',         ['inner']*4)
    region_size    = float(body.get('region_size',    50))
    component_mode = body.get('component_mode', 'mag_phase')
    resize_policy  = body.get('resize_policy',  'smallest')
    keep_aspect    = bool(body.get('keep_aspect', True))
    slow_mode      = bool(body.get('slowMode',    False))
    delay_ms       = int(body.get('delay',         0))

    valid_ids = [iid for iid in image_ids if iid]
    if not valid_ids:
        return jsonify(error='No valid images'), 400

    # Cancel-and-restart pattern
    with _mix_lock:
        if _mix_thread and _mix_thread.is_alive():
            _mix_abort_event.set()
            _mix_thread.join(timeout=0.5)
        _mix_abort_event = threading.Event()

    try:
        mixer_registry.unify_sizes(valid_ids, resize_policy, keep_aspect)
    except Exception as exc:
        return jsonify(error=f'Resize failed: {exc}'), 500

    try:
        t = mixer_engine.run_in_thread(
            _mix_abort_event,
            image_ids       = image_ids,
            weights_a       = weights_a,
            weights_b       = weights_b,
            regions         = regions,
            region_size_pct = region_size,
            component_mode  = component_mode,
            slow_mode       = slow_mode,
            delay_ms        = delay_ms,
        )
        _mix_thread = t
        t.join()   # synchronous for now — replace with SSE for production

        if mixer_engine.result is None:
            return jsonify(error='Mix was cancelled or failed'), 500

        # Use the first valid processor's to_data_url helper
        proc = mixer_registry.get(valid_ids[0])
        data_url = proc.to_data_url(mixer_engine.result)

        # Register the result as a new image so the output-port component
        # dropdown can request its FT views via /api/mixer/ft_component.
        result_pil = Image.fromarray(mixer_engine.result)
        result_image_id = mixer_registry.register(result_pil)

        return jsonify(result_data_url=data_url,
                       result_image_id=result_image_id)


    except Exception as exc:
        return jsonify(error=str(exc)), 500


# ════════════════════════════════════════════════════════════════
#  PART B — Emphasizer
# ════════════════════════════════════════════════════════════════

@app.route('/api/emphasizer/upload', methods=['POST'])
def emphasizer_upload():
    if 'image' not in request.files:
        return jsonify(error='No image in request'), 400
    try:
        data     = request.files['image'].read()
        pil_img  = Image.open(BytesIO(data))
        image_id = emp_registry.register(pil_img)
        emp      = emp_registry.get(image_id)
        h, w     = emp.original.shape
        thumb    = emp.get_thumbnail_data_url()
        return jsonify(image_id=image_id, thumbnail=thumb,
                       width=int(w), height=int(h))
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/emphasizer/ft', methods=['POST'])
def emphasizer_ft():
    body      = request.get_json(force=True) or {}
    image_id  = body.get('image_id')
    component = body.get('component', 'magnitude')
    if not image_id:
        return jsonify(error='Missing image_id'), 400
    try:
        emp      = emp_registry.get(image_id)
        arr      = emp.get_display_component(emp.fft_original, component)
        data_url = emp.to_data_url(arr)
        return jsonify(data_url=data_url)
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/emphasizer/apply', methods=['POST'])
def emphasizer_apply():
    body      = request.get_json(force=True) or {}
    image_id  = body.get('image_id')
    action    = body.get('action', 'shift')
    domain    = body.get('domain', 'spatial')
    ft_repeat = int(body.get('ft_repeat', 1))
    params    = body.get('params', {})

    if not image_id:
        return jsonify(error='Missing image_id'), 400
    try:
        stack_mode = bool(body.get('stack_mode', False))
        result = emp_dispatcher.dispatch(image_id, action, domain,
                                         ft_repeat, params,
                                         stack_mode=stack_mode)
        return jsonify(**result)
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.route('/api/emphasizer/get_component', methods=['POST'])
def emphasizer_get_component():
    body      = request.get_json(force=True) or {}
    image_id  = body.get('image_id')
    panel     = body.get('panel', 'spatialOrig')
    component = body.get('component', 'image')

    if not image_id:
        return jsonify(error='Missing image_id'), 400
    try:
        emp = emp_registry.get(image_id)
        panel_map = {
            'spatialOrig':   emp.original,
            'spatialResult': emp.transformed,
            'freqOrig':      emp.fft_original,
            'freqResult':    emp.fft_transformed,
        }
        arr = panel_map.get(panel)
        if arr is None:
            return jsonify(error=f'Unknown panel: {panel}'), 400
        arr_display = emp.get_display_component(arr, component)
        data_url    = emp.to_data_url(arr_display)
        return jsonify(data_url=data_url)
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except Exception as exc:
        return jsonify(error=str(exc)), 500


# ════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)