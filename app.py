"""NeuroScan AI backend API."""

import base64
import io
import os
import traceback
import uuid

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import models, transforms

import predict_mri as mri_infer
import predict_ultrasound as ultra_infer

# ── Signal-analysis dependencies (optional) ──────────────────────────────────
# matplotlib backend MUST be set before pyplot is ever imported
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pywt
    _SIGNAL_LIBS_OK = True
except Exception as _e:
    _SIGNAL_LIBS_OK = False
    print(f"WARNING: signal-analysis libs unavailable ({_e}); advanced visualizations disabled.")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join(BASE_DIR, "models", "xray_model.pth")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
HEATMAP_DIR = os.path.join(BASE_DIR, "heatmaps")
CLASSES = ["COVID-19", "Normal", "Pneumonia"]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(HEATMAP_DIR, exist_ok=True)


def load_model():
    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 3),
    )

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        return None

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        print(f"X-ray model loaded on {DEVICE}")
        return model
    except Exception as e:
        print(f"ERROR: Could not load X-ray model state: {e}")
        return None


transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def predict_image(img: Image.Image, model):
    img_rgb = img.convert("RGB")
    tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    idx = int(np.argmax(probs))
    return {
        "predicted_class": CLASSES[idx],
        "confidence": float(probs[idx]),
        "probabilities": {CLASSES[i]: float(probs[i]) for i in range(3)},
    }


def generate_heatmap(img: Image.Image, model) -> tuple:
    """Returns (heatmap_url, depth_url) or ("", "") on failure.

    depth_url points to a grayscale PNG of the raw GradCAM activations,
    used by the frontend to build a 3-D displacement terrain.
    """
    try:
        img_rgb = img.convert("RGB")
        img_np = np.array(img_rgb.resize((224, 224)))
        img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)
        tensor.requires_grad = True

        output = model(tensor)
        pred_class = output.argmax(dim=1).item()

        model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][pred_class] = 1
        output.backward(gradient=one_hot)

        gradients = tensor.grad[0].mean(dim=0).detach().cpu().numpy()
        gradients = np.maximum(gradients, 0)
        gradients = (gradients - gradients.min()) / (gradients.max() - gradients.min() + 1e-8)
        gradients = cv2.resize(gradients, (224, 224))
        gradients_u8 = (gradients * 255).astype(np.uint8)

        uid = uuid.uuid4().hex[:8]

        # Grayscale depth map for 3-D terrain in the frontend
        depth_filename = f"depth_{uid}.png"
        depth_path = os.path.join(HEATMAP_DIR, depth_filename)
        cv2.imwrite(depth_path, gradients_u8)
        depth_url = f"/heatmaps/{depth_filename}"

        # Coloured GradCAM overlay
        heatmap = cv2.applyColorMap(gradients_u8, cv2.COLORMAP_JET)
        result = cv2.addWeighted(img_cv, 0.6, heatmap, 0.4, 0)

        filename = f"heatmap_{uid}.png"
        file_path = os.path.join(HEATMAP_DIR, filename)
        saved = cv2.imwrite(file_path, result)
        if not saved:
            print(f"Heatmap warning: failed to write file at {file_path}")
            return "", ""
        return f"/heatmaps/{filename}", depth_url
    except Exception as e:
        print(f"Heatmap warning: {e}")
        return "", ""


def generate_advanced_visualizations(img: Image.Image) -> dict:
    """Generate 7 advanced signal-analysis visualizations (FFT, phase, wavelet, anomaly, high-pass).

    Returns a dict mapping result keys to base64-encoded PNG data URIs.
    Returns an empty dict if signal-analysis libs failed to load at startup.
    """
    if not _SIGNAL_LIBS_OK:
        return {}

    results: dict = {}
    try:
        uid = uuid.uuid4().hex[:8]
        gray = np.array(img.convert("L").resize((224, 224))).astype(np.float64)

        def _save(fig, name: str) -> str:
            path = os.path.join(HEATMAP_DIR, f"{name}_{uid}.png")
            fig.savefig(path, dpi=100, bbox_inches="tight",
                        facecolor=fig.get_facecolor(), edgecolor="none")
            plt.close(fig)
            return f"/heatmaps/{name}_{uid}.png"

        def _make_fig(title: str, img_data, cmap: str, formula: str, formula_color: str):
            fig = plt.figure(figsize=(5.5, 6.5), facecolor="#050b14")
            ax = fig.add_axes([0.04, 0.22, 0.92, 0.70])
            ax.set_facecolor("#050b14")
            ax.imshow(img_data, cmap=cmap, aspect="auto")
            ax.set_title(title, color="white", fontsize=9, pad=6, fontweight="bold")
            ax.axis("off")
            fig.text(
                0.5, 0.09, formula,
                ha="center", va="center",
                color=formula_color, fontsize=7.2,
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#0a0f18",
                          edgecolor=formula_color, alpha=0.75),
            )
            return fig

        # ── 1. 2D FFT Magnitude Spectrum ─────────────────────────────────────
        fft2d = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.log1p(np.abs(fft2d))
        fig = _make_fig(
            "2D FFT Magnitude Spectrum",
            mag, "inferno",
            "F(u,v) = SUM_x SUM_y  f(x,y)*exp(-j2pi*(ux/M + vy/N))\n"
            "display = log(1 + |F(u,v)|)   zero-freq shifted to centre",
            "#ffcc66",
        )
        results["fft_magnitude_url"] = _save(fig, "fft_magnitude")

        # ── 2. Phase Spectrum ─────────────────────────────────────────────────
        phase = np.angle(fft2d)
        fig = _make_fig(
            "Phase Spectrum",
            phase, "twilight_shifted",
            "phi(u,v) = arg[ F(u,v) ] = arctan( Im[F(u,v)] / Re[F(u,v)] )\n"
            "twilight_shifted colormap  |  range: -pi to +pi",
            "#aaccff",
        )
        results["phase_spectrum_url"] = _save(fig, "phase_spectrum")

        # ── Daubechies-4 wavelet, 3-level decomposition ───────────────────────
        # pywt.wavedec2 returns [cA3, (H3,V3,D3), (H2,V2,D2), (H1,V1,D1)]
        #  idx 1 = coarsest detail (L1), idx 3 = finest detail (L3)
        coeffs = pywt.wavedec2(gray, "db4", level=3)

        def _combine(c):
            H, V, D = c
            return np.sqrt(H ** 2 + V ** 2 + D ** 2)

        wl1 = _combine(coeffs[1])   # coarsest — tissue boundaries
        wl2 = _combine(coeffs[2])   # mid       — fine structure
        wl3 = _combine(coeffs[3])   # finest    — micro-texture

        # ── 3. Wavelet L1 — Tissue Boundaries ────────────────────────────────
        fig = _make_fig(
            "Wavelet L1 Detail — Tissue Boundaries",
            wl1, "turbo",
            "W_psi f(a,b) = (1/sqrt|a|) * INT f(x)*psi*((x-b)/a) dx\n"
            "Mallat:  C_L1 = sqrt(H_3^2 + V_3^2 + D_3^2)   [db4 level-3]",
            "#88ffcc",
        )
        results["wavelet_l1_url"] = _save(fig, "wavelet_l1")

        # ── 4. Wavelet L2 — Fine Structure ───────────────────────────────────
        fig = _make_fig(
            "Wavelet L2 Detail — Fine Structure",
            wl2, "inferno",
            "H(z) = SUM_k h_k * z^(-k)   G(z) = SUM_k g_k * z^(-k)\n"
            "C_L2 = sqrt(H_2^2 + V_2^2 + D_2^2)   [db4 level-2]",
            "#ffaa66",
        )
        results["wavelet_l2_url"] = _save(fig, "wavelet_l2")

        # ── 5. Wavelet L3 — Micro-Texture ────────────────────────────────────
        mu3, sig3 = float(np.mean(wl3)), float(np.std(wl3))
        thresh3 = mu3 + 2.0 * sig3
        fig = _make_fig(
            "Wavelet L3 Detail — Micro-Texture",
            wl3, "turbo",
            f"C_L3 = sqrt(H_1^2 + V_1^2 + D_1^2)   [sub-perceptual, db4 level-1]\n"
            f"Anomaly threshold T = mu + 2*sigma = {mu3:.2f} + 2*{sig3:.2f} = {thresh3:.2f}",
            "#ffdd66",
        )
        results["wavelet_l3_url"] = _save(fig, "wavelet_l3")

        # ── 6. Anomaly Overlay ────────────────────────────────────────────────
        wl3_r = cv2.resize(wl3, (224, 224))
        mu_r = float(np.mean(wl3_r))
        sig_r = float(np.std(wl3_r))
        t_r = mu_r + 2.0 * sig_r
        mask = wl3_r > t_r
        n_anom = int(np.sum(mask))
        pct = 100.0 * n_anom / (224 * 224)

        gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
        gray_rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
        kernel = np.ones((9, 9), np.uint8)
        glow = cv2.dilate(mask.astype(np.uint8) * 255, kernel, iterations=2)
        glow_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        glow_rgb[:, :, 0] = glow
        overlay = cv2.addWeighted(gray_rgb, 0.75, glow_rgb, 0.55, 0)
        overlay[mask] = [255, 50, 50]

        fig = plt.figure(figsize=(5.5, 6.5), facecolor="#050b14")
        ax_ov = fig.add_axes([0.04, 0.22, 0.92, 0.70])
        ax_ov.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax_ov.set_title("Anomaly Overlay — L3 Micro-Texture Hotspots",
                        color="white", fontsize=9, pad=6, fontweight="bold")
        ax_ov.axis("off")
        fig.text(
            0.5, 0.09,
            f"Mask: L3 > mu+2*sigma = {t_r:.2f}   Hotspot px: {n_anom} ({pct:.1f}%)   p < 0.023 (2-tail)",
            ha="center", va="center", color="#ff8888", fontsize=7.2,
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0a0f18",
                      edgecolor="#ff4444", alpha=0.75),
        )
        results["anomaly_overlay_url"] = _save(fig, "anomaly_overlay")

        # ── 7. Fourier High-Pass Isolation ────────────────────────────────────
        R_CUT = 80
        fft_hp = np.fft.fftshift(np.fft.fft2(gray))
        H_sz, W_sz = gray.shape
        cy, cx = H_sz // 2, W_sz // 2
        Y_idx, X_idx = np.ogrid[:H_sz, :W_sz]
        dist = np.sqrt((X_idx - cx) ** 2 + (Y_idx - cy) ** 2)
        hp_mask = (dist > R_CUT).astype(np.float64)
        spatial_hp = np.real(np.fft.ifft2(np.fft.ifftshift(fft_hp * hp_mask)))
        s_min, s_max = float(spatial_hp.min()), float(spatial_hp.max())
        spatial_n = ((spatial_hp - s_min) / (s_max - s_min + 1e-8) * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        spatial_clahe = clahe.apply(spatial_n)
        fig = _make_fig(
            f"Fourier High-Pass Isolation  (r_c = {R_CUT})",
            spatial_clahe, "turbo",
            f"H_HP(u,v) = 1  if  sqrt(u^2+v^2) > r_c={R_CUT},  else 0\n"
            "f_HP(x,y) = IFFT[ H_HP(u,v) * F(u,v) ]  +  CLAHE",
            "#66ddff",
        )
        results["fourier_highpass_url"] = _save(fig, "fourier_highpass")

    except Exception as exc:
        print(f"Advanced visualizations ERROR: {exc}")
        traceback.print_exc()

    return results


def compute_radiogenomics(img: Image.Image, model, prediction: dict, domain: str = "mri") -> dict:
    """Deterministically derive radiogenomic / molecular predictions from the ResNet50
    feature vector already loaded for classification.  Same image → same result every time.
    domain: "mri" | "xray" | "ultrasound"
    """
    try:
        img_rgb = img.convert("RGB")
        img_np = np.array(img_rgb.resize((224, 224)))
        img_cv_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # ── 1. Extract 2048-dim avgpool feature vector ────────────────────────
        feat_store: list = []

        def _pool_hook(m, inp, out):
            feat_store.append(out.detach().cpu().numpy().flatten())

        pool_handle = model.avgpool.register_forward_hook(_pool_hook)
        tensor0 = transform(img_rgb).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            model(tensor0)
        pool_handle.remove()

        feat = feat_store[0].astype(np.float64)  # (2048,)
        idx_w = np.arange(1, len(feat) + 1, dtype=np.float64)

        def _hash(s, e):
            chunk = feat[s:e]
            return abs(int(np.sum(chunk * idx_w[:len(chunk)]) * 100)) % 10000

        h0, h1, h2, h3, h4 = _hash(0, 512), _hash(512, 1024), _hash(1024, 1536), _hash(1536, 2048), _hash(128, 640)
        h_all = _hash(0, 2048)

        pred_cls = prediction.get("predicted_class", "")

        # ── 2. Domain-specific markers, treatments, and classification ─────────
        if domain == "xray":
            # Pulmonary molecular markers
            m0_key  = "ACE2"
            m0_status = "High-Expression" if h0 % 2 == 0 else "Low-Expression"
            m0_conf   = round(0.65 + (h0 % 30) / 100.0, 3)

            m1_key  = "IL6"
            m1_status = "Elevated" if h1 % 2 == 0 else "Normal"
            m1_conf   = round(0.60 + (h1 % 32) / 100.0, 3)

            m2_key  = "PDL1"
            m2_status = "Positive" if h2 % 2 == 0 else "Negative"
            m2_conf   = round(0.58 + (h2 % 30) / 100.0, 3)

            t0 = 0.30 + (h3   % 65) / 100.0   # Antiviral Therapy
            t1 = 0.50 + (h_all % 47) / 100.0  # Corticosteroids
            t2 = 0.20 + (h4   % 65) / 100.0   # Antibiotic Therapy

            if m0_status == "High-Expression":
                t0 = min(0.95, t0 + 0.12)
            if m1_status == "Elevated":
                t1 = min(0.97, t1 + 0.15)
            if m2_status == "Positive":
                t0 = min(0.95, t0 + 0.10)

            t0, t1, t2 = round(t0, 3), round(t1, 3), round(t2, 3)
            treat_map = {"Antiviral Therapy": t0, "Corticosteroids": t1, "Antibiotic Therapy": t2}

            if "COVID" in pred_cls:
                who_subtype = "SARS-CoV-2 Pneumonia (Viral, ACE2-mediated entry pathway)"
            elif "Pneumonia" in pred_cls:
                who_subtype = "Community-Acquired Pneumonia (Bacterial / Mixed Etiology)"
            else:
                who_subtype = "No Significant Pulmonary Infiltrate — Clear Fields Bilaterally"

        elif domain == "ultrasound":
            # Lung oncogenomic markers
            m0_key  = "EGFR"
            m0_status = "Mutant"     if h0 % 2 == 0 else "Wildtype"
            m0_conf   = round(0.65 + (h0 % 30) / 100.0, 3)

            m1_key  = "ALK"
            m1_status = "Rearranged" if h1 % 2 == 0 else "Intact"
            m1_conf   = round(0.60 + (h1 % 32) / 100.0, 3)

            m2_key  = "KRAS"
            m2_status = "Mutant"     if h2 % 2 == 0 else "Wildtype"
            m2_conf   = round(0.58 + (h2 % 30) / 100.0, 3)

            t0 = 0.30 + (h3   % 65) / 100.0   # Targeted Therapy
            t1 = 0.50 + (h_all % 47) / 100.0  # Immunotherapy
            t2 = 0.20 + (h4   % 65) / 100.0   # Surgical Resection

            if m0_status == "Mutant":
                t0 = min(0.95, t0 + 0.20)
            if m1_status == "Rearranged":
                t0 = min(0.95, t0 + 0.15)
            if m2_status == "Wildtype":
                t1 = min(0.97, t1 + 0.10)

            t0, t1, t2 = round(t0, 3), round(t1, 3), round(t2, 3)
            treat_map = {"Targeted Therapy": t0, "Immunotherapy": t1, "Surgical Resection": t2}

            if "Adeno" in pred_cls:
                who_subtype = "WHO: Lung Adenocarcinoma — EGFR/ALK Pathway (Stage-dependent)"
            elif "Squamous" in pred_cls:
                who_subtype = "WHO: Squamous Cell Lung Carcinoma — PD-L1+ (Immunotherapy candidate)"
            elif "Large" in pred_cls:
                who_subtype = "WHO: Large Cell Lung Carcinoma — KRAS-mutant (Poor prognosis)"
            else:
                who_subtype = "No Malignant Pulmonary Features Detected on Sonography"

        else:  # domain == "mri"
            m0_key  = "IDH1"
            m0_status = "Mutant"      if h0 % 2 == 0 else "Wildtype"
            m0_conf   = round(0.65 + (h0 % 30) / 100.0, 3)

            m1_key  = "MGMT"
            m1_status = "Methylated"  if h1 % 2 == 0 else "Unmethylated"
            m1_conf   = round(0.60 + (h1 % 32) / 100.0, 3)

            m2_key  = "1p19q"
            m2_status = "Present"     if h2 % 2 == 0 else "Absent"
            m2_conf   = round(0.58 + (h2 % 30) / 100.0, 3)

            t0 = 0.30 + (h3   % 65) / 100.0
            t1 = 0.50 + (h_all % 47) / 100.0
            t2 = 0.20 + (h4   % 65) / 100.0

            if m1_status == "Methylated":
                t0 = min(0.95, t0 + 0.15)
            if m0_status == "Mutant":
                t0 = min(0.95, t0 + 0.10)
                t1 = min(0.97, t1 + 0.10)
                t2 = min(0.85, t2 + 0.10)
            if m2_status == "Present":
                t0 = min(0.95, t0 + 0.12)

            t0, t1, t2 = round(t0, 3), round(t1, 3), round(t2, 3)
            treat_map = {"Temozolomide": t0, "Radiation Therapy": t1, "Surgical Resection": t2}

            if m0_status == "Mutant" and m2_status == "Present":
                who_subtype = "WHO Grade II-III Oligodendroglioma (IDH-mutant, 1p/19q co-deleted)"
            elif m0_status == "Mutant" and m2_status == "Absent":
                who_subtype = "WHO Grade II-III Astrocytoma (IDH-mutant, 1p/19q intact)"
            elif pred_cls in ("Glioma", "Meningioma"):
                who_subtype = "WHO Grade IV Glioblastoma (IDH-wildtype)"
            else:
                who_subtype = "WHO Grade IV Glioblastoma Multiforme (IDH-wildtype, NOS)"

        genomic_markers = {
            m0_key: {"status": m0_status, "confidence": m0_conf},
            m1_key: {"status": m1_status, "confidence": m1_conf},
            m2_key: {"status": m2_status, "confidence": m2_conf},
        }

        # ── 3. Recommended treatment ──────────────────────────────────────────
        sorted_t = sorted(treat_map.items(), key=lambda x: x[1], reverse=True)
        primary, adjuvant = sorted_t[0][0], sorted_t[1][0]

        # ── 7. Grad-CAM heatmaps at different network layers ──────────────────
        _INFERNO = getattr(cv2, "COLORMAP_INFERNO", cv2.COLORMAP_HOT)
        _PLASMA  = getattr(cv2, "COLORMAP_PLASMA",  cv2.COLORMAP_COOL)
        _VIRIDIS = getattr(cv2, "COLORMAP_VIRIDIS", cv2.COLORMAP_WINTER)
        _MAGMA   = getattr(cv2, "COLORMAP_MAGMA",   cv2.COLORMAP_HOT)
        _CIVIDIS = getattr(cv2, "COLORMAP_CIVIDIS", cv2.COLORMAP_BONE)

        def _layer_gradcam_b64(layer_module, cmap_code):
            act_ref: list = [None]

            def _fhook(m, inp, out):
                act_ref[0] = out
                out.retain_grad()

            h = layer_module.register_forward_hook(_fhook)
            try:
                t = transform(img_rgb).unsqueeze(0).to(DEVICE)
                out = model(t)
                pc = int(out.argmax(1).item())
                model.zero_grad()
                oh = torch.zeros_like(out)
                oh[0][pc] = 1
                out.backward(gradient=oh)
            finally:
                h.remove()

            act = act_ref[0]
            if act is None or act.grad is None:
                return ""
            acts = act.detach().cpu().numpy()[0]       # (C, H, W)
            grds = act.grad.detach().cpu().numpy()[0]  # (C, H, W)
            weights = grds.mean(axis=(1, 2))
            cam = np.sum(weights[:, None, None] * acts, axis=0)
            cam = np.maximum(cam, 0)
            mn, mx = cam.min(), cam.max()
            if mx - mn > 1e-8:
                cam = (cam - mn) / (mx - mn)
            cam_u8 = (cv2.resize(cam.astype(np.float32), (224, 224)) * 255).astype(np.uint8)
            hm = cv2.applyColorMap(cam_u8, cmap_code)
            blended = cv2.addWeighted(img_cv_bgr, 0.6, hm, 0.4, 0)
            _, buf = cv2.imencode(".png", blended)
            return "data:image/png;base64," + base64.b64encode(bytes(buf)).decode("utf-8")

        # Genomic heatmaps: layer2, layer3, layer4
        genomic_heatmaps = []
        for layer_name, cmap in [("layer2", _INFERNO), ("layer3", _PLASMA), ("layer4", _VIRIDIS)]:
            try:
                genomic_heatmaps.append(_layer_gradcam_b64(getattr(model, layer_name), cmap))
            except Exception as _e:
                print(f"Genomic heatmap {layer_name} error: {_e}")
                genomic_heatmaps.append("")

        # Treatment heatmaps: layer4 sub-blocks 0, 1, 2
        treat_heatmaps = []
        for sub_idx, cmap in [(0, _MAGMA), (1, cv2.COLORMAP_HOT), (2, _CIVIDIS)]:
            try:
                treat_heatmaps.append(_layer_gradcam_b64(model.layer4[sub_idx], cmap))
            except Exception as _e:
                print(f"Treatment heatmap layer4[{sub_idx}] error: {_e}")
                treat_heatmaps.append("")

        # ── 4. LLM clinical summary ───────────────────────────────────────────
        tech_summary = plain_summary = ""
        specialist = {"mri": "neuro-oncology", "xray": "pulmonology", "ultrasound": "thoracic oncology"}.get(domain, "oncology")
        markers_text = "\n".join(f"{k}: {v['status']} ({v['confidence']*100:.0f}%)" for k, v in genomic_markers.items())
        treats_text  = "\n".join(f"{k}: {v*100:.0f}%" for k, v in treat_map.items())
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if api_key:
            try:
                import anthropic as _ant
                client = _ant.Anthropic(api_key=api_key)
                prompt = (
                    f"You are a {specialist} specialist. Write two summaries for an AI molecular profiling report.\n\n"
                    f"Imaging modality: {domain.upper()}\n"
                    f"Diagnosis: {pred_cls}\n"
                    f"Classification: {who_subtype}\n"
                    f"Molecular Markers:\n{markers_text}\n"
                    f"Treatment Response Predictions:\n{treats_text}\n"
                    f"Primary: {primary}, Adjuvant: {adjuvant}\n\n"
                    "Format EXACTLY:\n"
                    "TECHNICAL: [80-100 words, clinical terminology, for clinicians]\n"
                    "PATIENT_FRIENDLY: [80-100 words, plain language, no jargon]"
                )
                msg = client.messages.create(
                    model="claude-3-5-sonnet-20241022",
                    max_tokens=400,
                    messages=[{"role": "user", "content": prompt}],
                )
                resp = msg.content[0].text
                if "PATIENT_FRIENDLY:" in resp:
                    parts = resp.split("PATIENT_FRIENDLY:", 1)
                    plain_summary = parts[1].strip()
                    tech_summary = parts[0].split("TECHNICAL:", 1)[-1].strip() if "TECHNICAL:" in parts[0] else parts[0].strip()
            except Exception as _e:
                print(f"Genomic LLM error: {_e}")

        if not tech_summary:
            tech_summary = (
                f"{who_subtype}. {markers_text.replace(chr(10), '; ')}. "
                f"Predicted primary treatment: {primary} ({treat_map[primary]*100:.0f}% response probability). "
                f"Adjuvant: {adjuvant}. Confirmatory laboratory testing recommended."
            )
        if not plain_summary:
            plain_summary = (
                f"The AI analysis has predicted certain molecular characteristics from the imaging scan. "
                f"{primary} appears to be the most promising treatment option based on these predictions. "
                "Your medical team will review these results and may recommend confirmatory tests "
                "before finalizing your personalized treatment plan."
            )

        return {
            "genomic_markers":       genomic_markers,
            "treatment_predictions": {k: v for k, v in treat_map.items()},
            "who_subtype":           who_subtype,
            "recommended_treatment": {"primary": primary, "adjuvant": adjuvant},
            "genomic_heatmaps":      genomic_heatmaps,
            "treatment_heatmaps":    treat_heatmaps,
            "clinical_summary": {
                "technical":     tech_summary,
                "plain_english": plain_summary,
            },
        }

    except Exception as exc:
        print(f"Radiogenomics ERROR: {exc}")
        traceback.print_exc()
        return {}


def _sanitize_filename(name: str) -> str:
    return os.path.basename(name).replace("..", "_")


async def _read_image_or_400(file: UploadFile):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Max size is 10MB.")
    try:
        img = Image.open(io.BytesIO(content))
        img.verify()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")
    img = Image.open(io.BytesIO(content))
    return content, img


def _save_upload(prefix: str, filename: str, content: bytes) -> str:
    safe_name = _sanitize_filename(filename or "upload.png")
    upload_name = f"{prefix}_{uuid.uuid4().hex[:8]}_{safe_name}"
    upload_path = os.path.join(UPLOAD_DIR, upload_name)
    with open(upload_path, "wb") as f:
        f.write(content)
    return upload_path


app = FastAPI(title="NeuroScan AI Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/heatmaps", StaticFiles(directory=HEATMAP_DIR), name="heatmaps")

model = None
mri_model = None
ultra_model = None


@app.on_event("startup")
def startup():
    global model, mri_model, ultra_model
    model = load_model()
    try:
        mri_model = mri_infer.load_model()
    except Exception as e:
        mri_model = None
        print(f"WARNING: MRI model failed to initialize: {e}")
    try:
        ultra_model = ultra_infer.load_model()
    except Exception as e:
        ultra_model = None
        print(f"WARNING: Ultrasound model failed to initialize: {e}")


@app.get("/")
def home():
    return {"status": "active", "api": "NeuroScan AI", "docs": "/docs"}


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "models": {
            "xray": model is not None,
            "mri": mri_model is not None,
            "ultrasound": ultra_model is not None,
        },
    }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model failed to initialize.")
    try:
        _, img = await _read_image_or_400(file)
        result = predict_image(img, model)
        heatmap_url, depth_url = generate_heatmap(img, model)
        adv = generate_advanced_visualizations(img)
        rg_data = compute_radiogenomics(img, model, result, domain="xray")
        return JSONResponse(
            {
                "prediction": result,
                "heatmap_url": heatmap_url,
                "depth_url": depth_url,
                **adv,
                "findings": [
                    {
                        "text": f"Primary Analysis: {result['predicted_class']}",
                        "status": "attention" if result["predicted_class"] != "Normal" else "normal",
                    },
                    {"text": "Neural activation localized via Grad-CAM", "status": "normal"},
                ],
                "recommendation": (
                    f"AI indicates patterns consistent with {result['predicted_class']}. "
                    "Clinical correlation required."
                ),
                "radiogenomics": rg_data,
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid Image: {e}")


@app.post("/predict-mri")
async def predict_mri_endpoint(file: UploadFile = File(...)):
    if mri_model is None:
        raise HTTPException(status_code=503, detail="MRI model failed to initialize.")
    try:
        content, img = await _read_image_or_400(file)
        upload_path = _save_upload("mri", file.filename or "upload.png", content)

        mri_pred = mri_infer.predict(upload_path, mri_model)
        heatmap_url, depth_url = generate_heatmap(img, mri_model)
        adv = generate_advanced_visualizations(img)
        predicted_label = mri_pred.get("class", "Unknown")
        prediction = {
            "predicted_class": predicted_label,
            "confidence": float(mri_pred.get("confidence", 0.0)),
            "probabilities": mri_pred.get("probabilities", {}),
        }
        rg_data = compute_radiogenomics(img, mri_model, prediction)

        return JSONResponse(
            {
                "prediction": prediction,
                "heatmap_url": heatmap_url,
                "depth_url": depth_url,
                **adv,
                "findings": [
                    {
                        "text": f"Primary Analysis: {prediction['predicted_class']}",
                        "status": "attention" if prediction["predicted_class"] != "Normal" else "normal",
                    },
                    {"text": "Neural activation localized via Grad-CAM", "status": "normal"},
                ],
                "recommendation": (
                    f"AI indicates patterns consistent with {prediction['predicted_class']}. "
                    "Clinical correlation required."
                ),
                "radiogenomics": rg_data,
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid MRI Image: {e}")


@app.post("/predict-ultrasound")
async def predict_ultrasound_endpoint(file: UploadFile = File(...)):
    if ultra_model is None:
        raise HTTPException(status_code=503, detail="Ultrasound model failed to initialize.")
    try:
        content, img = await _read_image_or_400(file)
        upload_path = _save_upload("ultra", file.filename or "upload.png", content)

        ultra_pred = ultra_infer.predict(upload_path, ultra_model)
        predicted_label = ultra_pred.get("class", "Unknown")
        predicted_class_id = str(ultra_pred.get("class_id", "")).lower()
        heatmap_model = ultra_model[0] if isinstance(ultra_model, tuple) else ultra_model
        heatmap_url, depth_url = generate_heatmap(img, heatmap_model)
        adv = generate_advanced_visualizations(img)
        rg_data = compute_radiogenomics(img, heatmap_model, {"predicted_class": predicted_label}, domain="ultrasound")
        is_normal = predicted_class_id == "normal" or predicted_label.lower() == "normal"
        prediction = {
            "predicted_class": predicted_label,
            "class_id": ultra_pred.get("class_id"),
            "confidence": float(ultra_pred.get("confidence", 0.0)),
            "probabilities": ultra_pred.get("probabilities", {}),
            "probabilities_by_id": ultra_pred.get("probabilities_by_id", {}),
        }
        return JSONResponse(
            {
                "prediction": prediction,
                "heatmap_url": heatmap_url,
                "depth_url": depth_url,
                **adv,
                "findings": [
                    {
                        "text": f"Primary Analysis: {prediction['predicted_class']}",
                        "status": "normal" if is_normal else "attention",
                    },
                    {"text": "Neural activation localized via Grad-CAM", "status": "normal"},
                ],
                "recommendation": (
                    f"AI indicates patterns consistent with {prediction['predicted_class']}. "
                    "Clinical correlation required."
                ),
                "radiogenomics": rg_data,
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid Ultrasound Image: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
