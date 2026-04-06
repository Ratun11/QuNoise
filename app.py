from flask import Flask, request, send_file, render_template, jsonify, Response, stream_with_context
import io
import os
import time
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import traceback

# Optional URL fetch for images; app still works if requests is missing.
try:
    import requests
except Exception:
    requests = None

app = Flask(__name__)

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
USER_UPLOAD_PATH = os.path.join(UPLOAD_DIR, "user_image.png")

# ----------------------------------------------------------------------
# Noise models (simple pedagogical proxies in [-1, 1])
# ----------------------------------------------------------------------
def apply_noise(x_norm, model, param):
    x = x_norm.astype(np.float32)
    if model == "ad":       # amplitude damping: pull toward +1
        gamma = np.clip(param, 0.0, 1.0)
        y = (1.0 - gamma) * x + gamma
    elif model == "deph":   # phase damping: shrink toward 0
        lam = np.clip(param, 0.0, 1.0)
        y = (1.0 - lam) * x
    elif model == "dep":    # depolarizing: contract toward 0
        p = np.clip(param, 0.0, 1.0)
        y = (1.0 - p) * x
    else:
        y = x
    return y

def to_uint8(x_norm):
    y = (x_norm + 1.0) * 0.5
    y = np.clip(y, 0.0, 1.0)
    return (y * 255.0).astype(np.uint8)

# ----------------------------------------------------------------------
# Color image helpers
# ----------------------------------------------------------------------
def synthetic_image_rgb(height=224):
    H = int(height); W = H
    y = np.linspace(-1, 1, H)
    x = np.linspace(-1, 1, W)
    X, Y = np.meshgrid(x, y)
    R = 0.6 * np.sin(6*np.pi*X) + 0.4 * np.exp(-4*(X**2 + Y**2))
    G = 0.6 * np.sin(6*np.pi*Y + np.pi/3) + 0.4 * np.exp(-6*(X**2 + Y**2))
    B = 0.6 * np.sin(6*np.pi*(X+Y) + 2*np.pi/3) + 0.4 * np.exp(-8*(X**2 + Y**2))
    rgb = np.stack([R, G, B], axis=-1)
    rgb = np.clip(rgb, -1.0, 1.0)
    return to_uint8(rgb)

def resize_keep_aspect_rgb(img: Image.Image, target_h: int) -> Image.Image:
    ow, oh = img.width, img.height
    if oh == 0: return img
    new_h = int(target_h)
    new_w = max(1, int(round(ow * (new_h / float(oh)))))
    return img.resize((new_w, new_h), Image.LANCZOS)

def load_source_image_rgb(source: str, url: str | None, target_h: int):
    try:
        if source == "uploaded" and os.path.exists(USER_UPLOAD_PATH):
            img = Image.open(USER_UPLOAD_PATH).convert("RGB")
            img = resize_keep_aspect_rgb(img, target_h)
            return np.array(img, dtype=np.uint8)
        if source == "url" and url and requests is not None:
            resp = requests.get(url, timeout=5)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img = resize_keep_aspect_rgb(img, target_h)
            return np.array(img, dtype=np.uint8)
    except Exception:
        pass
    return synthetic_image_rgb(height=target_h)

# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/visualization")
def visualization():
    return render_template("visualization.html")

@app.route("/methods")
def methods():
    return render_template("methods.html")

@app.route("/docs")
def docs():
    return render_template("docs.html")

@app.route("/about")
def about():
    return render_template("about.html")

# Legacy combined live page (if you still keep it)
@app.route("/benchmarks")
def benchmarks():
    return render_template("benchmarks.html")

# NEW split pages
@app.route("/benchmarks-noise")
def benchmarks_noise():
    return render_template("benchmarks_noise.html")

@app.route("/benchmarks-mit")
def benchmarks_mit():
    return render_template("benchmarks_mit.html")

# ----------------------------------------------------------------------
# Upload image
# ----------------------------------------------------------------------
@app.route("/upload-image", methods=["POST"])
def upload_image():
    file = request.files.get("file")
    if not file:
        return jsonify({"ok": False, "error": "No file"}), 400
    try:
        im = Image.open(file.stream).convert("RGB")
        im.save(USER_UPLOAD_PATH)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

# ----------------------------------------------------------------------
# Signal generators (used by visualization & mitigation)
# ----------------------------------------------------------------------
def signal_generator(t, kind="sine", amp=1.0, freq=2.0, duty=0.5, slope=1.0, f1=6.0, step_time=0.5, tau=0.5):
    kind = (kind or "sine").lower()
    if kind == "sine":
        x = np.sin(2*np.pi*freq*t)
    elif kind == "square":
        x = np.sin(2*np.pi*freq*t)
        th = np.quantile(x, 1.0 - duty) if 0 < duty < 1 else 0.0
        x = np.where(x >= th, 1.0, -1.0)
    elif kind == "triangle":
        x = (2/np.pi) * np.arcsin(np.sin(2*np.pi*freq*t))
    elif kind == "sawtooth":
        frac = (freq*t) % 1.0
        base = 2.0*frac - 1.0
        x = base if slope >= 0 else -base
    elif kind == "chirp":
        f0 = freq
        k = (f1 - f0)
        phase = 2*np.pi*(f0*t + 0.5*k*(t**2))
        x = np.sin(phase)
    elif kind == "step":
        x = (t >= step_time).astype(np.float32)*2 - 1
    elif kind == "expdecay":
        x = np.exp(-t/max(tau, 1e-6))
        x = 2*(x - x.min())/(x.max()-x.min()+1e-9) - 1
    else:
        x = np.sin(2*np.pi*freq*t)
    y = np.clip(amp * x, -1.0, 1.0)
    return y.astype(np.float32)

# ----------------------------------------------------------------------
# Visualization: signal plot with multiple noisy lines
# ----------------------------------------------------------------------
def _render_signal_plot(req):
    raw_lines = req.args.get("lines", "")
    sep = "|" if "|" in raw_lines else ","
    entries = [e.strip() for e in raw_lines.split(sep) if e.strip()] if raw_lines else []

    kind = req.args.get("signal", "sine")
    freq = float(req.args.get("freq", "2.0"))
    amp = float(req.args.get("amp", "1.0"))
    noise_scale = float(req.args.get("scale", "1.0"))

    duty = float(req.args.get("duty", "0.5"))
    slope = float(req.args.get("slope", "1.0"))
    f1 = float(req.args.get("f1", "6.0"))
    step_time = float(req.args.get("step_time", "0.5"))
    tau = float(req.args.get("tau", "0.5"))

    t = np.linspace(0, 1, 1000)
    clean = signal_generator(t, kind=kind, amp=amp, freq=freq, duty=duty, slope=slope, f1=f1, step_time=step_time, tau=tau)
    clean = np.clip(clean, -1.0, 1.0)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t, clean, label="clean", linewidth=2.6, color="k")

    if not entries:
        entries = ["ad:0.3"]

    rng = np.random.default_rng(0)
    for token in entries:
        try:
            model, sval = token.split(":"); param = float(sval)
        except Exception:
            continue
        noisy = apply_noise(clean, model, param)
        noisy = noisy + noise_scale * 0.02 * rng.standard_normal(noisy.shape)
        noisy = np.clip(noisy, -1.0, 1.0)
        ax.plot(t, noisy, label=f"{model}:{param:.2f}", linewidth=1.6)

    ax.set_xlabel("t"); ax.set_ylabel("signal (normalized)")
    ax.set_title(f"Signal ({kind}): clean + multiple noisy lines")
    ax.legend(loc="upper right", frameon=False, ncol=2); ax.grid(True, alpha=0.3)
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig); buf.seek(0); return send_file(buf, mimetype="image/png")

@app.route("/plot/signal.png")
def plot_signal():
    return _render_signal_plot(request)

@app.route("/plot/signal")
def plot_signal_alias():
    return _render_signal_plot(request)

# ----------------------------------------------------------------------
# Visualization: image endpoints (clean & noisy)
# ----------------------------------------------------------------------
@app.route("/plot/image_clean.png")
def plot_image_clean():
    height = int(float(request.args.get("height", "224")))
    source = request.args.get("source", "url")
    url = request.args.get("url", "https://cdn.wallpapersafari.com/53/57/HWpn6R.jpg")
    base_rgb = load_source_image_rgb(source, url, target_h=height)
    img = Image.fromarray(base_rgb, mode="RGB")
    buf = io.BytesIO(); img.save(buf, format="PNG"); buf.seek(0)
    return send_file(buf, mimetype="image/png")

@app.route("/plot/image.png")
def plot_image():
    model = request.args.get("model", "ad")
    param = float(request.args.get("param", "0.3"))
    height = int(float(request.args.get("height", "224")))
    source = request.args.get("source", "url")
    url = request.args.get("url", "https://cdn.wallpapersafari.com/53/57/HWpn6R.jpg")
    base_rgb = load_source_image_rgb(source, url, target_h=height)
    base_norm = (base_rgb.astype(np.float32) / 255.0) * 2.0 - 1.0
    noisy_norm = apply_noise(base_norm, model, param)
    noisy_u8 = to_uint8(noisy_norm)
    img = Image.fromarray(noisy_u8, mode="RGB")
    buf = io.BytesIO(); img.save(buf, format="PNG"); buf.seek(0)
    return send_file(buf, mimetype="image/png")

# ----------------------------------------------------------------------
# Benchmarks (SSE) — multi-var, multi-run simulator
# ----------------------------------------------------------------------
def simulate_epoch_curve_single(epochs, dataset, gamma, lam, pdep, depth, jitter, seed=0):
    rng = np.random.default_rng(seed)
    diff = {"mnist": 0.9, "fashionmnist": 1.0, "cifar10": 1.3, "signal1d": 0.8}.get((dataset or "").lower(), 1.0)
    gap = 0.70*max(0.0, min(1.0, gamma)) \
        + 0.50*max(0.0, min(1.0, lam)) \
        + 0.90*max(0.0, min(1.0, pdep)) \
        + 0.02*max(0, depth-1) \
        + 0.03*max(0.0, jitter)
    gap = float(np.clip(gap, 0.0, 0.95))

    loss = acc = None
    for e in range(1, epochs + 1):
        t = e / max(1, epochs)
        target_loss_clean = diff * (1.2 * (1 - t) + 0.05) + 0.02 * rng.standard_normal()
        target_acc_clean  = max(0.0, min(1.0, (1.0 - 1.0/(1 + 3*t)) * (1.0/diff) + 0.02 * rng.standard_normal()))
        target_loss = target_loss_clean * (1.0 + gap) + 0.01 * rng.standard_normal()
        target_acc  = max(0.0, min(1.0, target_acc_clean - gap + 0.01 * rng.standard_normal()))
        if loss is None:
            loss, acc = target_loss, target_acc
        else:
            alpha = 0.35
            loss = (1-alpha)*loss + alpha*target_loss
            acc  = (1-alpha)*acc  + alpha*target_acc
        yield {"epoch": e, "loss": float(max(0.02, loss)), "acc": float(max(0.0, min(1.0, acc)))}

@app.route("/train/run")
def train_run():
    try:
        dataset = (request.args.get("dataset", "mnist") or "mnist").lower()
        gamma   = float(request.args.get("gamma", "0.0"))
        lam     = float(request.args.get("lam", "0.0"))
        pdep    = float(request.args.get("pdep", "0.0"))
        depth   = int(request.args.get("depth", "1"))
        jitter  = float(request.args.get("jitter", "0.0"))
        epochs  = int(request.args.get("epochs", "100"))
        delay   = float(request.args.get("delay", "0.1"))
        seed    = int(request.args.get("seed", "0"))
        label   = request.args.get("label", "")
        run_id  = request.args.get("run_id", "")
    except Exception:
        return jsonify({"ok": False, "error": "Bad query parameters"}), 400

    @stream_with_context
    def event_stream():
        try:
            head = json.dumps({
                "dataset": dataset, "gamma": gamma, "lam": lam, "pdep": pdep,
                "depth": depth, "jitter": jitter, "epochs": epochs,
                "label": label, "run_id": run_id
            })
            yield f"event: start\ndata: {head}\n\n"
            hb = 0
            for item in simulate_epoch_curve_single(epochs, dataset, gamma, lam, pdep, depth, jitter, seed=seed):
                yield f"event: epoch\ndata: {json.dumps(item)}\n\n"
                hb += 1
                if hb % 12 == 0:
                    yield ": keep-alive\n\n"
                time.sleep(max(0.0, delay))
            yield "event: done\ndata: {}\n\n"
        except GeneratorExit:
            return
        except Exception:
            traceback.print_exc()
            err = json.dumps({"message": "server error while streaming"})
            yield f"event: error\ndata: {err}\n\n"

    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return Response(event_stream(), headers=headers)

# ----------------------------------------------------------------------
# Mitigation helpers/endpoints (used by methods page and benchmarks-mit)
# ----------------------------------------------------------------------
def _mitigation_strength(method: str, param: float) -> float:
    m = (method or "").lower()
    x = max(0.0, float(param))
    if m == "zne":  return float(np.clip(1.0 - np.exp(-0.55 * x), 0.0, 0.95))
    if m == "pec":  return float(np.clip(0.6 * x, 0.0, 0.9))
    if m == "cdr":  return float(np.clip(0.75 * x, 0.0, 0.9))
    if m == "mem":  return float(np.clip(0.45 * x, 0.0, 0.7))
    return 0.0

def _apply_mitigation(noisy_norm: np.ndarray, clean_norm: np.ndarray, method: str, param: float) -> np.ndarray:
    k = _mitigation_strength(method, param)
    return np.clip(noisy_norm + k * (clean_norm - noisy_norm), -1.0, 1.0)

# ---------- Mitigation: SIGNAL plot (methods page) ----------
@app.route("/plot/mit_signal.png")
def plot_mit_signal():
    kind = request.args.get("signal", "sine")
    freq = float(request.args.get("freq", "2.0"))
    amp  = float(request.args.get("amp", "1.0"))
    duty = float(request.args.get("duty", "0.5"))
    slope= float(request.args.get("slope", "1.0"))
    f1   = float(request.args.get("f1", "6.0"))
    step_time = float(request.args.get("step_time", "0.5"))
    tau  = float(request.args.get("tau", "0.5"))

    gamma = float(request.args.get("gamma", "0.2"))
    lam   = float(request.args.get("lam", "0.1"))
    pdep  = float(request.args.get("pdep", "0.05"))
    depth = int(float(request.args.get("depth", "1")))
    jitter= float(request.args.get("jitter", "0.0"))

    def compose_noise(x):
        base = x.copy()
        base = apply_noise(base, "ad",   gamma)
        base = apply_noise(base, "deph", lam)
        base = apply_noise(base, "dep",  pdep)
        if depth > 1:
            for _ in range(max(0, depth-1)):
                base = 0.98 * base
        if jitter > 0:
            rng = np.random.default_rng(0)
            base = base + jitter * 0.02 * rng.standard_normal(base.shape)
        return np.clip(base, -1.0, 1.0)

    methods_raw = request.args.get("methods", "").strip()
    methods = []
    if methods_raw:
        for token in methods_raw.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" in token:
                name, sval = token.split(":", 1)
                try:
                    methods.append((name.strip().lower(), float(sval)))
                except:
                    pass
            else:
                methods.append((token.lower(), 1.0))

    t = np.linspace(0, 1, 1000)
    clean = signal_generator(t, kind=kind, amp=amp, freq=freq, duty=duty, slope=slope, f1=f1, step_time=step_time, tau=tau)
    noisy = compose_noise(clean)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, clean, label="clean", linewidth=2.6, linestyle="--", alpha=0.6, color="#7f7f7f")
    ax.plot(t, noisy, label="noisy (no mitigation)", linewidth=2.0, color="#d62728")

    palette = ["#1f77b4","#2ca02c","#ff7f0e","#9467bd","#17becf","#e377c2","#bcbd22","#8c564b"]
    ci = 0
    for name, param in methods:
        mitig = _apply_mitigation(noisy, clean, name, param)
        clr = palette[ci % len(palette)]; ci += 1
        label = f"{name.upper()} (param={param:g})"
        ax.plot(t, mitig, label=label, linewidth=2.0, color=clr)

    ax.set_xlabel("t")
    ax.set_ylabel("signal (normalized)")
    ax.set_title(f"Signal ({kind}) — noise & mitigation")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=False, ncol=2)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

# ---------- Mitigation: IMAGE generator (methods page) ----------
@app.route("/plot/mit_image.png")
def plot_mit_image():
    mode   = (request.args.get("mode", "clean") or "clean").lower()
    height = int(float(request.args.get("height", "224")))
    source = request.args.get("source", "url")
    url    = request.args.get("url", "https://cdn.wallpapersafari.com/53/57/HWpn6R.jpg")

    gamma = float(request.args.get("gamma", "0.2"))
    lam   = float(request.args.get("lam", "0.1"))
    pdep  = float(request.args.get("pdep", "0.05"))
    depth = int(float(request.args.get("depth", "1")))
    jitter= float(request.args.get("jitter", "0.0"))

    method = request.args.get("method", "zne")
    mparam = float(request.args.get("mparam", "1.0"))

    base_u8 = load_source_image_rgb(source, url, target_h=height)
    clean_norm = (base_u8.astype(np.float32) / 255.0) * 2.0 - 1.0

    def compose_noise_rgb(x):
        y = apply_noise(x, "ad",   gamma)
        y = apply_noise(y, "deph", lam)
        y = apply_noise(y, "dep",  pdep)
        if depth > 1:
            for _ in range(max(0, depth-1)):
                y = 0.98 * y
        if jitter > 0:
            rng = np.random.default_rng(0)
            y = y + jitter * 0.02 * rng.standard_normal(y.shape)
        return np.clip(y, -1.0, 1.0)

    if mode == "clean":
        out_u8 = base_u8
    elif mode == "noisy":
        noisy_norm = compose_noise_rgb(clean_norm)
        out_u8 = to_uint8(noisy_norm)
    else:  # "mit"
        noisy_norm = compose_noise_rgb(clean_norm)
        mitig_norm = _apply_mitigation(noisy_norm, clean_norm, method, mparam)
        out_u8 = to_uint8(mitig_norm)

    img = Image.fromarray(out_u8, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

# ---------- NEW: SSE endpoint used by benchmarks_mit (noisy vs mitigated) ----------
@app.route("/train/run_mit")
def train_run_mit():
    """
    Same contract as /train/run, plus:
      method=zne|pec|cdr|mem
      mparam=<float>
    We simulate mitigation by shrinking the effective noise gap by a factor (1 - strength).
    """
    try:
        dataset = (request.args.get("dataset", "mnist") or "mnist").lower()
        gamma   = float(request.args.get("gamma", "0.0"))
        lam     = float(request.args.get("lam", "0.0"))
        pdep    = float(request.args.get("pdep", "0.0"))
        depth   = int(request.args.get("depth", "1"))
        jitter  = float(request.args.get("jitter", "0.0"))
        epochs  = int(request.args.get("epochs", "100"))
        delay   = float(request.args.get("delay", "0.1"))
        seed    = int(request.args.get("seed", "0"))
        label   = request.args.get("label", "")
        run_id  = request.args.get("run_id", "")
        method  = request.args.get("method", "zne")
        mparam  = float(request.args.get("mparam", "3"))
    except Exception:
        return jsonify({"ok": False, "error": "Bad query parameters"}), 400

    def simulate_with_mit():
        base = simulate_epoch_curve_single(epochs, dataset, gamma, lam, pdep, depth, jitter, seed=seed)
        clean = simulate_epoch_curve_single(epochs, dataset, 0.0, 0.0, 0.0, 1, 0.0, seed=seed)
        k = _mitigation_strength(method, mparam)  # in [0, 1]
        for (b, c) in zip(base, clean):
            loss = b["loss"] + k * (c["loss"] - b["loss"])
            acc  = b["acc"]  + k * (c["acc"]  - b["acc"])
            yield {"epoch": b["epoch"], "loss": float(loss), "acc": float(acc)}

    @stream_with_context
    def event_stream():
        try:
            head = json.dumps({
                "dataset": dataset, "gamma": gamma, "lam": lam, "pdep": pdep,
                "depth": depth, "jitter": jitter, "epochs": epochs,
                "label": label, "run_id": run_id, "method": method, "mparam": mparam
            })
            yield f"event: start\ndata: {head}\n\n"
            hb = 0
            for item in simulate_with_mit():
                yield f"event: epoch\ndata: {json.dumps(item)}\n\n"
                hb += 1
                if hb % 12 == 0:
                    yield ": keep-alive\n\n"
                time.sleep(max(0.0, delay))
            yield "event: done\ndata: {}\n\n"
        except GeneratorExit:
            return
        except Exception:
            err = json.dumps({"message": "server error while streaming"})
            yield f"event: error\ndata: {err}\n\n"

    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return Response(event_stream(), headers=headers)

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("QNoise Studio running at http://localhost:8000")
    app.run(host="0.0.0.0", port=8000, debug=True, threaded=True)
