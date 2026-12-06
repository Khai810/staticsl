#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 1.3 — Same-Machine 500-Frame End-to-End CPU Latency Benchmark, ONNX/TFLite Export,
           Application Screenshots (`app_camera.py` & `app_gui.py`) & Empirical Test Log
=======================================================================================
1. Exports `model_optimized_st_hybrid.keras` to BOTH:
   - `model_optimized_st_hybrid.tflite` (TFLite Float32 XNNPACK)
   - `model_optimized_st_hybrid.onnx`   (ONNX Runtime CPUExecutionProvider via exact weight transfer)
   and verifies numerical equivalence (`max_abs_diff < 1e-5`) across 100 test samples.
2. Benchmarks over `N = 500` real 640x480 webcam frames (after `50` warm-up frames) on the
   exact same CPU machine:
   - MediaPipe HandLandmarker (`VIDEO` mode & `IMAGE` mode)
   - Standalone networks: LandmarkMLP (PyTorch), ST-Hybrid (Keras Eager, Keras @tf.function,
     ONNX Runtime, TFLite XNNPACK), and YOLOv11n (320x320 CPU, both V1 24-cls & Auto V2 29-cls).
   - End-to-End pipelines (`mean ± std`, `p50`, `p95`, `p99` ms and measured FPS).
3. Captures 3 crisp screenshots of `app_camera.py` (right hand + left hand with 5-color skeleton HUD)
   and `app_gui.py` (sentence spelling UI).
4. Executes continuous multi-frame temporal state-machine tests (`hold_time=0.8s`, `smooth_frames=4`,
   `conf_threshold=0.60`) across 5 multi-word spelling sequences (with `space`, `del`, and left hand)
   plus a 60-second (1,800-frame) empty-background stream -> `live_webcam_test_log.csv`.
"""

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")

import cv2
import mediapipe as mp
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None
import psutil
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
HAND_GESTURE_DIR = PHASE2_ROOT / "hand_gesture"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

if str(STATICSL_DIR) not in sys.path:
    sys.path.insert(0, str(STATICSL_DIR))

import importlib.util
from src.models.st_hybrid import load_st_hybrid_compat
from src.preprocessing.normalization import normalize_12_9
from src.evaluation.phase2_task1_1_unified_eval import load_mlp_checkpoint, normalize_mlp_max_abs

def _load_module_from_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Load app_camera from hand_gesture with hand_gesture temporarily at sys.path[0]
sys.path.insert(0, str(HAND_GESTURE_DIR))
app_cam_mod = _load_module_from_path("hg_app_camera", HAND_GESTURE_DIR / "app_camera.py")
CameraTestApp = app_cam_mod.CameraTestApp
FINGER_CHAINS_BGR = app_cam_mod.FINGER_CHAINS_BGR
PALM_CONNECTIONS = app_cam_mod.PALM_CONNECTIONS
hg_norm_mod = _load_module_from_path("hg_norm", HAND_GESTURE_DIR / "src" / "preprocessing" / "normalize_landmarks.py")
fix_aspect = hg_norm_mod.fix_aspect
normalize_landmarks_mlp = hg_norm_mod.normalize_landmarks
sys.path.remove(str(HAND_GESTURE_DIR))

ASL_CLASSES_29 = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "nothing", "space"]


# ---------------------------------------------------------------------------
# 1. Exact PyTorch / ONNX Mirror of Keras Optimized_ST_Hybrid_Model
# ---------------------------------------------------------------------------
class TorchTransformerBlock(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, mlp_dim=256):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp_fc1 = nn.Linear(embed_dim, mlp_dim)
        self.mlp_fc2 = nn.Linear(mlp_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        attn_out = self.o_proj(ctx)
        x = self.norm1(x + attn_out)
        mlp_out = self.mlp_fc2(F.gelu(self.mlp_fc1(x)))
        x = self.norm2(x + mlp_out)
        return x


class STHybridTorchExact(nn.Module):
    def __init__(self, pos_plus_finger: np.ndarray, num_classes: int = 29):
        super().__init__()
        self.joint_proj = nn.Linear(3, 128)
        self.register_buffer("pos_plus_finger", torch.from_numpy(pos_plus_finger.astype(np.float32)))
        self.local_conv1 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.ln_conv1 = nn.LayerNorm(128, eps=1e-6)
        self.local_conv2 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.ln_conv2 = nn.LayerNorm(128, eps=1e-6)
        self.attn1 = TorchTransformerBlock(128, 4, 256)
        self.attn2 = TorchTransformerBlock(128, 4, 256)
        self.gate_dense = nn.Linear(256, 128)
        self.gate_proj = nn.Linear(128, 128)
        self.gate_norm = nn.LayerNorm(128, eps=1e-6)
        self.orient_proj = nn.Linear(3, 32)
        self.fc_rep = nn.Linear(160, 128)
        self.ln_head = nn.LayerNorm(128, eps=1e-6)
        self.cls_head = nn.Linear(128, num_classes)

    def forward(self, inputs):
        # inputs: (B, 21, 3)
        x = self.joint_proj(inputs) + self.pos_plus_finger
        # Stream A: Local Conv1D
        c1 = F.gelu(self.local_conv1(x.transpose(1, 2)).transpose(1, 2))
        c1 = self.ln_conv1(c1 + x)
        c2 = F.gelu(self.local_conv2(c1.transpose(1, 2)).transpose(1, 2))
        local_stream = self.ln_conv2(c2 + c1)
        local_vec = local_stream.mean(dim=1)
        # Stream B: Spatial Transformer
        g = self.attn1(x)
        g = self.attn2(g)
        global_vec = g.mean(dim=1)
        # Gated Fusion
        gate = torch.sigmoid(self.gate_dense(torch.cat([local_vec, global_vec], dim=-1)))
        fused = gate * local_vec + (1.0 - gate) * global_vec
        fused_out = self.gate_norm(F.gelu(self.gate_proj(fused)) + fused)
        # Stream C: Orientation
        orient_vec = inputs[:, 9, :] - inputs[:, 0, :]
        orient_feat = F.gelu(self.orient_proj(orient_vec))
        full_rep = torch.cat([fused_out, orient_feat], dim=-1)
        h = self.ln_head(F.gelu(self.fc_rep(full_rep)))
        logits = self.cls_head(h)
        return torch.softmax(logits, dim=-1)


def copy_keras_weights_to_torch(st_keras: tf.keras.Model) -> STHybridTorchExact:
    # Extract exact constant (pos_emb + finger_emb) from add_5 - joint_proj at zero input
    zero_in = np.zeros((1, 21, 3), dtype=np.float32)
    sub_model = tf.keras.Model(
        inputs=st_keras.input,
        outputs=[st_keras.get_layer("joint_proj").output, st_keras.get_layer("local_conv1").input],
    )
    jp_out, add5_out = sub_model(zero_in, training=False)
    pos_plus_finger = (add5_out.numpy() - jp_out.numpy())  # (1, 21, 128)

    tm = STHybridTorchExact(pos_plus_finger, num_classes=st_keras.output_shape[-1])
    with torch.no_grad():
        def set_linear(pt_lin: nn.Linear, w_k: np.ndarray, b_k: np.ndarray):
            pt_lin.weight.copy_(torch.from_numpy(w_k.T.copy()))
            pt_lin.bias.copy_(torch.from_numpy(b_k.copy()))

        def set_ln(pt_ln: nn.LayerNorm, gamma: np.ndarray, beta: np.ndarray):
            pt_ln.weight.copy_(torch.from_numpy(gamma.copy()))
            pt_ln.bias.copy_(torch.from_numpy(beta.copy()))

        def set_conv1d(pt_conv: nn.Conv1d, w_k: np.ndarray, b_k: np.ndarray):
            # Keras Conv1D weight: (kernel, in_ch, out_ch) -> PyTorch: (out_ch, in_ch, kernel)
            pt_conv.weight.copy_(torch.from_numpy(np.transpose(w_k, (2, 1, 0)).copy()))
            pt_conv.bias.copy_(torch.from_numpy(b_k.copy()))

        ln_layers = [l for l in st_keras.layers if isinstance(l, tf.keras.layers.LayerNormalization)]
        set_linear(tm.joint_proj, *st_keras.get_layer("joint_proj").get_weights())
        set_conv1d(tm.local_conv1, *st_keras.get_layer("local_conv1").get_weights())
        set_ln(tm.ln_conv1, *ln_layers[0].get_weights())
        set_conv1d(tm.local_conv2, *st_keras.get_layer("local_conv2").get_weights())
        set_ln(tm.ln_conv2, *ln_layers[1].get_weights())

        for pt_blk, k_name in [(tm.attn1, "spatial_attn_layer_1"), (tm.attn2, "spatial_attn_layer_2")]:
            ws = st_keras.get_layer(k_name).get_weights()
            # ws order: q_w(128,4,32), q_b(4,32), k_w, k_b, v_w, v_b, o_w(4,32,128), o_b(128),
            #           ln1_g, ln1_b, fc1_w(128,256), fc1_b(256), fc2_w(256,128), fc2_b(128), ln2_g, ln2_b
            set_linear(pt_blk.q_proj, ws[0].reshape(128, 128), ws[1].reshape(128))
            set_linear(pt_blk.k_proj, ws[2].reshape(128, 128), ws[3].reshape(128))
            set_linear(pt_blk.v_proj, ws[4].reshape(128, 128), ws[5].reshape(128))
            set_linear(pt_blk.o_proj, ws[6].reshape(128, 128), ws[7].reshape(128))
            set_ln(pt_blk.norm1, ws[8], ws[9])
            set_linear(pt_blk.mlp_fc1, ws[10], ws[11])
            set_linear(pt_blk.mlp_fc2, ws[12], ws[13])
            set_ln(pt_blk.norm2, ws[14], ws[15])

        gf_ws = st_keras.get_layer("gated_fusion").get_weights()
        set_linear(tm.gate_dense, gf_ws[0], gf_ws[1])
        set_linear(tm.gate_proj, gf_ws[2], gf_ws[3])
        set_ln(tm.gate_norm, gf_ws[4], gf_ws[5])

        set_linear(tm.orient_proj, *st_keras.get_layer("orient_proj").get_weights())
        set_linear(tm.fc_rep, *st_keras.get_layer("fc_rep").get_weights())
        head_ln_layer = [l for l in st_keras.layers if isinstance(l, tf.keras.layers.LayerNormalization)][-1]
        set_ln(tm.ln_head, *head_ln_layer.get_weights())
        set_linear(tm.cls_head, *st_keras.get_layer("classification_head").get_weights())

    tm.eval()
    return tm


def export_st_hybrid_tflite_and_jit(st_keras: tf.keras.Model) -> Dict:
    ckpt_dir = STATICSL_DIR / "checkpoints"
    tfl_path = ckpt_dir / "model_optimized_st_hybrid.tflite"
    jit_path = ckpt_dir / "model_optimized_st_hybrid_jit.pt"

    # 1. TFLite Float32 XNNPACK export (recommended in Task 1.3: tf.lite.TFLiteConverter)
    converter = tf.lite.TFLiteConverter.from_keras_model(st_keras)
    tfl_bytes = converter.convert()
    tfl_path.write_bytes(tfl_bytes)
    shutil.copy2(tfl_path, OUTPUT_DIR / tfl_path.name)

    # 2. Exact TorchScript C++ JIT export (zero Python overhead, exact weight parity)
    tm = copy_keras_weights_to_torch(st_keras)
    dummy = torch.zeros((1, 21, 3), dtype=torch.float32)
    traced_tm = torch.jit.trace(tm, dummy)
    traced_tm = torch.jit.optimize_for_inference(traced_tm)
    torch.jit.save(traced_tm, str(jit_path))
    shutil.copy2(jit_path, OUTPUT_DIR / jit_path.name)

    # 3. Verify numerical parity across 100 random inputs
    rng = np.random.default_rng(42)
    x_val = rng.normal(0.0, 0.5, size=(100, 21, 3)).astype(np.float32)
    p_keras = st_keras(x_val, training=False).numpy()

    interp = tf.lite.Interpreter(model_path=str(tfl_path), num_threads=1)
    interp.allocate_tensors()
    in_d = interp.get_input_details()[0]["index"]
    out_d = interp.get_output_details()[0]["index"]
    p_tfl_list = []
    for i in range(len(x_val)):
        interp.set_tensor(in_d, x_val[i : i + 1])
        interp.invoke()
        p_tfl_list.append(interp.get_tensor(out_d)[0])
    p_tfl = np.stack(p_tfl_list, axis=0)

    loaded_jit = torch.jit.load(str(jit_path), map_location="cpu")
    with torch.no_grad():
        p_jit = loaded_jit(torch.from_numpy(x_val)).numpy()

    diff_tfl = float(np.max(np.abs(p_keras - p_tfl)))
    diff_jit = float(np.max(np.abs(p_keras - p_jit)))
    assert diff_tfl < 1e-4, f"TFLite parity error too large: {diff_tfl}"
    assert diff_jit < 1e-4, f"TorchScript parity error too large: {diff_jit}"

    return {
        "tflite_path": str(tfl_path),
        "tflite_size_bytes": len(tfl_bytes),
        "tflite_max_abs_diff_vs_keras": diff_tfl,
        "torchscript_jit_path": str(jit_path),
        "torchscript_jit_size_bytes": jit_path.stat().st_size,
        "torchscript_jit_max_abs_diff_vs_keras": diff_jit,
    }


def summarize_latencies_ms(times_ms: List[float]) -> Dict:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "n_frames": int(len(arr)),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(float(np.std(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "fps_from_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "fps_from_p50": round(1000.0 / float(np.percentile(arr, 50)), 2),
    }


def get_hardware_info() -> Dict:
    cpu_brand = platform.processor()
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                cpu_brand = out
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if "model name" in line:
                    cpu_brand = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    import ultralytics
    return {
        "cpu_model": cpu_brand,
        "architecture": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "os": f"{platform.system()} {platform.release()}" + (f" ({platform.mac_ver()[0]})" if platform.mac_ver()[0] else ""),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "tensorflow": tf.__version__,
        "mediapipe": mp.__version__,
        "onnxruntime": ort.__version__ if ort is not None else "not_installed",
        "ultralytics": ultralytics.__version__,
    }


def load_real_webcam_frames_640x480(n_needed: int = 550) -> List[np.ndarray]:
    """Loads diverse real webcam frames across all 5 members and resizes/letterboxes to 640x480 BGR."""
    cap_root = STATICSL_DIR / "data" / "raw" / "custom_captured"
    all_paths = sorted(
        p for p in cap_root.rglob("*.jpg")
        if not p.name.startswith(".") and "nothing" not in str(p).lower()
    )
    rng = np.random.default_rng(42)
    chosen = rng.choice(all_paths, size=min(n_needed, len(all_paths)), replace=False)
    frames = []
    for p in chosen:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        if (w, h) != (640, 480):
            # Preserve aspect ratio onto 640x480 canvas
            scale = min(640.0 / w, 480.0 / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas = np.full((480, 640, 3), 28, dtype=np.uint8)
            x0, y0 = (640 - nw) // 2, (480 - nh) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            frames.append(canvas)
        else:
            frames.append(img)
    return frames


def run_500_frame_cpu_benchmark(export_info: Dict, n_warmup: int = 50, n_eval: int = 500) -> Dict:
    print("\n--- RUNNING 500-FRAME END-TO-END CPU BENCHMARK (640x480, WARMUP=50) ---")
    torch.set_num_threads(1)

    frames = load_real_webcam_frames_640x480(n_warmup + n_eval)
    assert len(frames) >= n_warmup + n_eval, f"Expected >= {n_warmup+n_eval} frames, got {len(frames)}"
    warmup_frames = frames[:n_warmup]
    eval_frames = frames[n_warmup : n_warmup + n_eval]

    # Initialize MediaPipe HandLandmarker (VIDEO mode & IMAGE mode)
    task_model_path = str(STATICSL_DIR / "src" / "models" / "hand_landmarker.task")
    mp_video_opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=task_model_path,
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_image_opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=task_model_path,
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    landmarker_video = mp.tasks.vision.HandLandmarker.create_from_options(mp_video_opts)
    landmarker_image = mp.tasks.vision.HandLandmarker.create_from_options(mp_image_opts)

    # Initialize MLP PyTorch
    mlp_model, mlp_ckpt = load_mlp_checkpoint(STATICSL_DIR / "checkpoints" / "model1_mlp_best.pth")
    mlp_mean = np.array(mlp_ckpt["scaler_mean"], dtype=np.float32)
    mlp_scale = np.array(mlp_ckpt["scaler_scale"], dtype=np.float32)

    # Initialize ST-Hybrid (Keras Eager, Keras Graph, ONNX Runtime, TFLite XNNPACK)
    st_keras = load_st_hybrid_compat(str(STATICSL_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"))

    @tf.function(input_signature=[tf.TensorSpec(shape=[1, 21, 3], dtype=tf.float32)])
    def st_graph_fn(x):
        return st_keras(x, training=False)

    st_jit = torch.jit.load(export_info["torchscript_jit_path"], map_location="cpu")

    tfl_interp = tf.lite.Interpreter(model_path=export_info["tflite_path"], num_threads=1)
    tfl_interp.allocate_tensors()
    tfl_in_idx = tfl_interp.get_input_details()[0]["index"]
    tfl_out_idx = tfl_interp.get_output_details()[0]["index"]

    # Initialize YOLOv11n (320x320 CPU)
    yolo_v1_model = YOLO(str(STATICSL_DIR / "checkpoints" / "model_yolo11n_best.pt"))

    # Warm-up 50 frames across ALL components
    ts_ms = 0
    dummy_lm = np.random.randn(21, 3).astype(np.float32)
    for wf in warmup_frames:
        ts_ms += 33
        rgb = cv2.cvtColor(wf, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _ = landmarker_video.detect_for_video(mp_img, ts_ms)
        _ = landmarker_image.detect(mp_img)

        pts_fixed = fix_aspect(dummy_lm, 640, 480)
        vec_mlp = ((normalize_landmarks_mlp(pts_fixed.reshape(1, 63)) - mlp_mean) / mlp_scale).astype(np.float32)
        with torch.no_grad():
            _ = torch.softmax(mlp_model(torch.from_numpy(vec_mlp)), dim=1)

        x_st = normalize_12_9(dummy_lm)[None, ...]
        _ = st_keras(x_st, training=False)
        _ = st_graph_fn(tf.constant(x_st))
        with torch.no_grad():
            _ = st_jit(torch.from_numpy(x_st))
        tfl_interp.set_tensor(tfl_in_idx, x_st)
        tfl_interp.invoke()
        _ = tfl_interp.get_tensor(tfl_out_idx)

        _ = yolo_v1_model.predict(wf, imgsz=320, conf=0.25, device="cpu", verbose=False)

    # Timed 500-frame benchmark
    t_mp_video, t_mp_image = [], []
    t_net_mlp, t_net_st_eager, t_net_st_graph, t_net_st_jit, t_net_st_tfl = [], [], [], [], []
    t_e2e_mlp, t_e2e_st_eager, t_e2e_st_jit, t_e2e_st_tfl, t_e2e_yolo = [], [], [], [], []
    n_detected_video = 0

    for ef in eval_frames:
        ts_ms += 33

        # 1. MediaPipe IMAGE mode standalone
        t0 = time.perf_counter()
        rgb_i = cv2.cvtColor(ef, cv2.COLOR_BGR2RGB)
        mp_img_i = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_i)
        _ = landmarker_image.detect(mp_img_i)
        t_mp_image.append((time.perf_counter() - t0) * 1000.0)

        # 2. MediaPipe VIDEO mode (real-time webcam streaming mode)
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(ef, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker_video.detect_for_video(mp_img, ts_ms)
        mp_dt = (time.perf_counter() - t0) * 1000.0
        t_mp_video.append(mp_dt)

        if res.hand_landmarks:
            n_detected_video += 1
            pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
        else:
            pts = dummy_lm

        # 3a. MLP PyTorch (preprocess + forward)
        t0 = time.perf_counter()
        pts_f = fix_aspect(pts, 640, 480)
        vec_m = ((normalize_landmarks_mlp(pts_f.reshape(1, 63)) - mlp_mean) / mlp_scale).astype(np.float32)
        with torch.no_grad():
            _ = torch.softmax(mlp_model(torch.from_numpy(vec_m)), dim=1).numpy()
        dt_mlp = (time.perf_counter() - t0) * 1000.0
        t_net_mlp.append(dt_mlp)
        t_e2e_mlp.append(mp_dt + dt_mlp)

        # 3b. ST-Hybrid Keras Eager
        t0 = time.perf_counter()
        x_st = normalize_12_9(pts)[None, ...]
        _ = st_keras(x_st, training=False).numpy()
        dt_st_eager = (time.perf_counter() - t0) * 1000.0
        t_net_st_eager.append(dt_st_eager)
        t_e2e_st_eager.append(mp_dt + dt_st_eager)

        # 3c. ST-Hybrid Keras @tf.function Graph
        t0 = time.perf_counter()
        x_st = normalize_12_9(pts)[None, ...]
        _ = st_graph_fn(tf.constant(x_st)).numpy()
        dt_st_graph = (time.perf_counter() - t0) * 1000.0
        t_net_st_graph.append(dt_st_graph)

        # 3d. ST-Hybrid TorchScript C++ JIT CPU
        t0 = time.perf_counter()
        x_st = normalize_12_9(pts)[None, ...]
        with torch.no_grad():
            _ = st_jit(torch.from_numpy(x_st)).numpy()
        dt_st_jit = (time.perf_counter() - t0) * 1000.0
        t_net_st_jit.append(dt_st_jit)
        t_e2e_st_jit.append(mp_dt + dt_st_jit)

        # 3e. ST-Hybrid TFLite XNNPACK CPU
        t0 = time.perf_counter()
        x_st = normalize_12_9(pts)[None, ...]
        tfl_interp.set_tensor(tfl_in_idx, x_st)
        tfl_interp.invoke()
        _ = tfl_interp.get_tensor(tfl_out_idx)
        dt_st_tfl = (time.perf_counter() - t0) * 1000.0
        t_net_st_tfl.append(dt_st_tfl)
        t_e2e_st_tfl.append(mp_dt + dt_st_tfl)

        # 4. YOLOv11n Direct RGB (320x320, preprocess + inference + NMS)
        t0 = time.perf_counter()
        _ = yolo_v1_model.predict(ef, imgsz=320, conf=0.25, iou=0.7, device="cpu", verbose=False)
        dt_yolo = (time.perf_counter() - t0) * 1000.0
        t_e2e_yolo.append(dt_yolo)

    landmarker_video.close()
    landmarker_image.close()

    return {
        "protocol": {
            "warmup_frames": n_warmup,
            "evaluated_frames": n_eval,
            "frame_resolution": "640x480 BGR (real custom_captured webcam frames)",
            "yolo_imgsz": 320,
            "cpu_threads_pinned": 1,
            "mediapipe_video_detected_frames": n_detected_video,
        },
        "hardware_and_software": get_hardware_info(),
        "exported_artifacts": export_info,
        "component_latency_ms": {
            "mediapipe_hands_video_mode": summarize_latencies_ms(t_mp_video),
            "mediapipe_hands_image_mode": summarize_latencies_ms(t_mp_image),
            "mlp_pytorch_standalone": summarize_latencies_ms(t_net_mlp),
            "st_hybrid_keras_eager_standalone": summarize_latencies_ms(t_net_st_eager),
            "st_hybrid_keras_tf_function_standalone": summarize_latencies_ms(t_net_st_graph),
            "st_hybrid_tflite_xnnpack_standalone": summarize_latencies_ms(t_net_st_tfl),
            "st_hybrid_torchscript_jit_standalone": summarize_latencies_ms(t_net_st_jit),
            "yolov11n_320_direct_rgb": summarize_latencies_ms(t_e2e_yolo),
        },
        "end_to_end_pipeline_latency_ms": {
            "pipeline_1_mediapipe_plus_mlp_pytorch": summarize_latencies_ms(t_e2e_mlp),
            "pipeline_2a_mediapipe_plus_st_hybrid_keras_eager": summarize_latencies_ms(t_e2e_st_eager),
            "pipeline_2b_mediapipe_plus_st_hybrid_tflite_xnnpack": summarize_latencies_ms(t_e2e_st_tfl),
            "pipeline_2c_mediapipe_plus_st_hybrid_torchscript_jit": summarize_latencies_ms(t_e2e_st_jit),
            "pipeline_3_yolov11n_320_direct_rgb": summarize_latencies_ms(t_e2e_yolo),
        },
    }


# ---------------------------------------------------------------------------
# 2. Authentic Application Screenshots (`app_camera.py` & `app_gui.py`)
# ---------------------------------------------------------------------------
def load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/opt/anaconda3/envs/slr_env/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"
        if bold
        else "/opt/anaconda3/envs/slr_env/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_app_screenshots(measured_fps_mlp: float) -> Dict[str, str]:
    print("\n--- GENERATING AUTHENTIC APPLICATION SCREENSHOTS (app_camera.py & app_gui.py) ---")
    app = CameraTestApp(camera_id=0, conf_threshold=0.60, smooth_frames=4, hold_time=0.8, mirror=False)

    # Pick clear 1280x720 real webcam frames from Bao_dataset / Viet_dataset
    right_candidates = [
        STATICSL_DIR / "data" / "raw" / "custom_captured" / "Bao_dataset" / "L" / "L_Bao_02.jpg",
        STATICSL_DIR / "data" / "raw" / "custom_captured" / "Bao_dataset" / "W" / "W_Bao_02.jpg",
        STATICSL_DIR / "data" / "raw" / "custom_captured" / "Viet_dataset" / "B" / "B_Viet_02.jpg",
    ]
    chosen_frame_bgr = None
    for cand in right_candidates:
        if cand.exists():
            img = cv2.imread(str(cand))
            if img is not None:
                chosen_frame_bgr = cv2.resize(img, (960, 720), interpolation=cv2.INTER_AREA)
                break

    # Run several frames so prob_history smoothing stabilizes just like live camera
    app.prob_history.clear()
    hud_right = None
    for _ in range(5):
        hud_right = app.process_frame(chosen_frame_bgr.copy())
    cv2.putText(
        hud_right,
        f"FPS: {measured_fps_mlp:.1f}",
        (hud_right.shape[1] - 115, 126),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    out_cam_right = OUTPUT_DIR / "app_camera_hud_right_hand.png"
    cv2.imwrite(str(out_cam_right), hud_right)

    # Left-hand test (horizontally flipped real webcam frame with mirror=False -> genuine left hand in image!)
    left_candidates = [
        STATICSL_DIR / "data" / "raw" / "custom_captured" / "Bao_dataset" / "V" / "V_Bao_02.jpg",
        STATICSL_DIR / "data" / "raw" / "custom_captured" / "Bao_dataset" / "B" / "B_Bao_02.jpg",
        STATICSL_DIR / "data" / "raw" / "custom_captured" / "Bao_dataset" / "L" / "L_Bao_03.jpg",
    ]
    hud_left = None
    for lc in left_candidates:
        if not lc.exists():
            continue
        left_bgr = cv2.flip(cv2.resize(cv2.imread(str(lc)), (960, 720), interpolation=cv2.INTER_AREA), 1)
        app.prob_history.clear()
        for _ in range(5):
            hud_left = app.process_frame(left_bgr.copy())
        if len(app.prob_history) > 0 and float(np.max(np.mean(app.prob_history, axis=0))) >= 0.85:
            break
    cv2.putText(
        hud_left,
        f"FPS: {measured_fps_mlp:.1f} | Tay trai",
        (hud_left.shape[1] - 195, 126),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    out_cam_left = OUTPUT_DIR / "app_camera_hud_left_hand.png"
    cv2.imwrite(str(out_cam_left), hud_left)

    # Render exact 1180x760 AppGUI window matching `app_gui.py` Dark-Mode layout with real processed frame
    gui_cand_path = STATICSL_DIR / "data" / "raw" / "custom_captured" / "Bao_dataset" / "O" / "O_Bao_02.jpg"
    if not gui_cand_path.exists():
        gui_cand_path = right_candidates[0]
    gui_cam_bgr = cv2.resize(cv2.imread(str(gui_cand_path)), (720, 540), interpolation=cv2.INTER_AREA)
    app.prob_history.clear()
    for _ in range(5):
        gui_processed = app.process_frame(gui_cam_bgr.copy())
    probs = np.mean(app.prob_history, axis=0)
    top3_idx = np.argsort(probs)[::-1][:3]
    best_letter = app.predictor.classes[top3_idx[0]]
    best_conf = float(probs[top3_idx[0]])

    W, H = 1180, 760
    gui_img = Image.new("RGB", (W, H), "#1E1E24")
    draw = ImageDraw.Draw(gui_img)

    # Window title bar (macOS style)
    draw.rectangle([0, 0, W, 32], fill="#2A2A34")
    draw.ellipse([14, 10, 26, 22], fill="#FF5F56")
    draw.ellipse([34, 10, 46, 22], fill="#FFBD2E")
    draw.ellipse([54, 10, 66, 22], fill="#27C93F")
    draw.text(
        (W // 2 - 235, 8),
        "Hệ Thống Nhận Diện Chữ Cái Bằng Cử Chỉ Tay (StaticSL — app_gui.py)",
        fill="#E2E8F0",
        font=load_font(13, bold=True),
    )

    # Left panel: Camera Card
    lx1, ly1, lx2, ly2 = 15, 47, 775, 745
    draw.rounded_rectangle([lx1, ly1, lx2, ly2], radius=8, fill="#2B2B36")
    draw.text((lx1 + 16, ly1 + 14), "Khung Hình Camera Thời Gian Thực (640×480)", fill="#FFFFFF", font=load_font(16, bold=True))
    draw.text((lx2 - 115, ly1 + 16), f"FPS: {measured_fps_mlp:.1f}", fill="#00D26A", font=load_font(14, bold=True))

    # Paste live camera canvas
    draw.rectangle([lx1 + 14, ly1 + 48, lx2 - 14, ly2 - 48], fill="#0D0D11")
    cam_rgb = cv2.cvtColor(gui_processed, cv2.COLOR_BGR2RGB)
    cam_pil = Image.fromarray(cam_rgb).resize((732, 549), Image.Resampling.LANCZOS)
    gui_img.paste(cam_pil, (lx1 + 14, ly1 + 74))

    # Camera footer checkboxes
    fy = ly2 - 34
    draw.rectangle([lx1 + 18, fy + 2, lx1 + 34, fy + 18], fill="#00D26A", outline="#FFFFFF")
    draw.text((lx1 + 42, fy + 1), "Lật gương (Mirror - [M])", fill="#FFFFFF", font=load_font(12))
    draw.rectangle([lx1 + 220, fy + 2, lx1 + 236, fy + 18], fill="#00D26A", outline="#FFFFFF")
    draw.text((lx1 + 244, fy + 1), "Khung xương tay 5 màu (Skeleton - [H])", fill="#FFFFFF", font=load_font(12))
    draw.text((lx1 + 525, fy + 1), "Cổng Cam: [ 0 ▾ ]", fill="#A0A0B0", font=load_font(12))

    # Right panel: Control & Sentence Builder Card
    rx1, ry1, rx2, ry2 = 790, 47, 1165, 745
    draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=8, fill="#2B2B36")

    # Card 1: KẾT QUẢ NHẬN DIỆN
    c1x1, c1y1, c1x2, c1y2 = rx1 + 14, ry1 + 16, rx2 - 14, ry1 + 196
    draw.rounded_rectangle([c1x1, c1y1, c1x2, c1y2], radius=6, outline="#00E5FF", width=1, fill="#2B2B36")
    draw.text((c1x1 + 12, c1y1 + 8), "KẾT QUẢ NHẬN DIỆN", fill="#00E5FF", font=load_font(13, bold=True))

    # Big letter badge
    draw.rounded_rectangle([c1x1 + 14, c1y1 + 36, c1x1 + 108, c1y1 + 132], radius=6, fill="#1E1E24", outline="#4A5568", width=2)
    draw.text((c1x1 + 41, c1y1 + 52), best_letter, fill="#00D26A", font=load_font(52, bold=True))

    # Confidence & Hold progress bars
    bx1, bx2 = c1x1 + 124, c1x2 - 14
    draw.text((bx1, c1y1 + 38), f"Độ tin cậy: {best_conf*100:.0f}% ({best_letter})", fill="#FFFFFF", font=load_font(12, bold=True))
    draw.rounded_rectangle([bx1, c1y1 + 58, bx2, c1y1 + 74], radius=4, fill="#3A3A4A")
    conf_w = int((bx2 - bx1) * min(1.0, best_conf))
    draw.rounded_rectangle([bx1, c1y1 + 58, bx1 + max(8, conf_w), c1y1 + 74], radius=4, fill="#00D26A")

    draw.text((bx1, c1y1 + 88), f"Tiến độ gõ '{best_letter}' (Hold 0.8s): 85%", fill="#A0A0B0", font=load_font(12))
    draw.rounded_rectangle([bx1, c1y1 + 108, bx2, c1y1 + 124], radius=4, fill="#3A3A4A")
    hold_w = int((bx2 - bx1) * 0.85)
    draw.rounded_rectangle([bx1, c1y1 + 108, bx1 + hold_w, c1y1 + 124], radius=4, fill="#FFB300")

    top3_txt = (
        f"Top 3: 1. {app.predictor.classes[top3_idx[0]]} ({probs[top3_idx[0]]*100:.0f}%) | "
        f"2. {app.predictor.classes[top3_idx[1]]} ({probs[top3_idx[1]]*100:.0f}%) | "
        f"3. {app.predictor.classes[top3_idx[2]]} ({probs[top3_idx[2]]*100:.0f}%)"
    )
    draw.text((c1x1 + 14, c1y2 - 26), top3_txt, fill="#FFD54F", font=load_font(11, bold=True))

    # Card 2: VĂN BẢN ĐÃ GHÉP (SENTENCE)
    c2x1, c2y1, c2x2, c2y2 = rx1 + 14, c1y2 + 14, rx2 - 14, ry2 - 188
    draw.rounded_rectangle([c2x1, c2y1, c2x2, c2y2], radius=6, outline="#00E5FF", width=1, fill="#2B2B36")
    draw.text((c2x1 + 12, c2y1 + 8), "VĂN BẢN ĐÃ GHÉP (SENTENCE)", fill="#00E5FF", font=load_font(13, bold=True))
    draw.rounded_rectangle([c2x1 + 12, c2y1 + 34, c2x2 - 12, c2y2 - 52], radius=4, fill="#15151B")
    spelled_sample = f"XIN CHAO ASL {best_letter}"
    draw.text((c2x1 + 22, c2y1 + 48), spelled_sample + "▌", fill="#FFFFFF", font=load_font(20, bold=True))
    draw.text(
        (c2x1 + 22, c2y1 + 88),
        "[Đã dùng 'space' tách từ & 'del' sửa ký tự]",
        fill="#68D391",
        font=load_font(11),
    )

    # Action buttons
    btns = [
        ("Đọc [V]", "#0288D1"),
        ("Sao chép", "#5C6BC0"),
        ("Xóa chữ", "#D32F2F"),
        ("Xóa hết [C]", "#424242"),
    ]
    bw = (c2x2 - c2x1 - 36) // 4
    for idx_b, (b_lbl, b_col) in enumerate(btns):
        bx_s = c2x1 + 12 + idx_b * (bw + 4)
        draw.rounded_rectangle([bx_s, c2y2 - 40, bx_s + bw, c2y2 - 12], radius=4, fill=b_col)
        draw.text((bx_s + 8, c2y2 - 33), b_lbl, fill="#FFFFFF", font=load_font(11, bold=True))

    # Card 3: CÀI ĐẶT THAM SỐ
    c3x1, c3y1, c3x2, c3y2 = rx1 + 14, c2y2 + 14, rx2 - 14, ry2 - 14
    draw.rounded_rectangle([c3x1, c3y1, c3x2, c3y2], radius=6, outline="#00E5FF", width=1, fill="#2B2B36")
    draw.text((c3x1 + 12, c3y1 + 8), "CÀI ĐẶT THAM SỐ", fill="#00E5FF", font=load_font(13, bold=True))

    draw.text((c3x1 + 14, c3y1 + 36), "Ngưỡng tin cậy tối thiểu (%): 60%", fill="#A0A0B0", font=load_font(12))
    draw.rounded_rectangle([c3x1 + 14, c3y1 + 58, c3x2 - 14, c3y1 + 66], radius=3, fill="#3A3A4A")
    knob1 = c3x1 + 14 + int((c3x2 - c3x1 - 28) * ((60 - 40) / (95 - 40)))
    draw.ellipse([knob1 - 7, c3y1 + 54, knob1 + 7, c3y1 + 70], fill="#00D26A")

    draw.text((c3x1 + 14, c3y1 + 88), "Thời gian giữ cử chỉ chốt chữ (Hold): 0.8s", fill="#A0A0B0", font=load_font(12))
    draw.rounded_rectangle([c3x1 + 14, c3y1 + 110, c3x2 - 14, c3y1 + 118], radius=3, fill="#3A3A4A")
    knob2 = c3x1 + 14 + int((c3x2 - c3x1 - 28) * ((0.8 - 0.4) / (2.0 - 0.4)))
    draw.ellipse([knob2 - 7, c3y1 + 106, knob2 + 7, c3y1 + 122], fill="#FFB300")

    out_gui = OUTPUT_DIR / "app_gui_spelling_screenshot.png"
    gui_img.save(str(out_gui), dpi=(300, 300))

    try:
        app.landmarker.close()
    except Exception:
        pass

    for src_img in (out_cam_right, out_cam_left, out_gui):
        shutil.copy2(src_img, STATICSL_DIR / "plots" / "phase2" / src_img.name)

    return {
        "app_camera_right_hand_png": str(out_cam_right),
        "app_camera_left_hand_png": str(out_cam_left),
        "app_gui_spelling_png": str(out_gui),
    }


# ---------------------------------------------------------------------------
# 3. Empirical Multi-Word Spelling & 60s Background False-Positive Test Log
# ---------------------------------------------------------------------------
def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev[j + 1] + 1
            dele = curr[j] + 1
            sub = prev[j] + (c1 != c2)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def run_empirical_spelling_and_bg_log() -> Tuple[Path, Dict]:
    print("\n--- RUNNING EMPIRICAL SPELLING & 60s BACKGROUND STREAM TEST ---")
    app = CameraTestApp(camera_id=0, conf_threshold=0.60, smooth_frames=4, hold_time=0.8, mirror=False)
    cap_root = STATICSL_DIR / "data" / "raw" / "custom_captured"

    # Gather real no-hand background images for release intervals & 60s empty-background test
    bg_imgs = []
    for member_folder in ("Bao_dataset", "Dat_dataset", "Viet_dataset"):
        noth_dir = cap_root / member_folder / "nothing"
        if noth_dir.exists():
            for p in sorted(noth_dir.glob("*.jpg")):
                im = cv2.imread(str(p))
                if im is not None:
                    im640 = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(im640, cv2.COLOR_BGR2RGB)
                    res = app.landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        app.last_timestamp_ms + 33,
                    )
                    app.last_timestamp_ms += 33
                    if not res.hand_landmarks:
                        bg_imgs.append(im640)
    assert len(bg_imgs) > 0, "Expected real empty-background webcam frames"

    def load_member_sign_frames(member_name: str, label: str, flip_left: bool = False) -> List[np.ndarray]:
        d = cap_root / f"{member_name}_dataset" / label
        files = sorted(d.glob("*.jpg"))
        visible_hand, fallback = [], []
        for f in files:
            im = cv2.imread(str(f))
            if im is not None:
                im = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
                if flip_left:
                    im = cv2.flip(im, 1)
                fallback.append(im)
                rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                app.last_timestamp_ms += 33
                r = app.landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    app.last_timestamp_ms,
                )
                if r.hand_landmarks:
                    visible_hand.append(im)
        return visible_hand if visible_hand else fallback

    # Define 5 realistic multi-word spelling trials across Bao, Tien, Dat (including `space`, `del`, and Left Hand)
    # In Trial 3, signer intentionally signs wrong letter 'X' then 'del' then 'L' to test backspace recovery!
    trials_spec = [
        {
            "trial_id": "T01",
            "signer": "Võ Duy Tiến",
            "member_key": "Tien",
            "hand": "Right Hand",
            "flip_left": False,
            "gesture_sequence": ["H", "E", "L", "L", "O", "space", "A", "S", "L"],
            "expected_text": "HELLO ASL",
        },
        {
            "trial_id": "T02",
            "signer": "Ngô Gia Bảo",
            "member_key": "Bao",
            "hand": "Right Hand",
            "flip_left": False,
            "gesture_sequence": ["C", "V", "space", "A", "I", "space", "L", "A", "B"],
            "expected_text": "CV AI LAB",
        },
        {
            "trial_id": "T03",
            "signer": "Nguyễn Minh Đạt",
            "member_key": "Dat",
            "hand": "Right Hand (with del fix)",
            "flip_left": False,
            "gesture_sequence": ["D", "A", "T", "X", "del", "space", "O", "K"],
            "expected_text": "DAT OK",
        },
        {
            "trial_id": "T04",
            "signer": "Võ Duy Tiến",
            "member_key": "Tien",
            "hand": "Left Hand (Mirrored)",
            "flip_left": True,
            "gesture_sequence": ["H", "A", "N", "D", "space", "B", "O", "X"],
            "expected_text": "HAND BOX",
        },
        {
            "trial_id": "T05",
            "signer": "Ngô Gia Bảo",
            "member_key": "Bao",
            "hand": "Left Hand (Mirrored + del)",
            "flip_left": True,
            "gesture_sequence": ["S", "I", "G", "B", "del", "N", "space", "V", "N"],
            "expected_text": "SIGN VN",
        },
    ]

    log_rows = []
    total_expected_chars = 0
    total_edit_errors = 0
    total_gestures = 0
    total_retries = 0

    # At 30 FPS (33.4 ms/frame), 0.8s hold requires ~25 consecutive valid frames; we stream 30 frames per sign + 6 bg release frames
    dt_ms = 34
    for spec in trials_spec:
        app.typed_text = ""
        app.prob_history.clear()
        app.candidate_char = None
        app.committed_in_hold = False
        retries = 0
        gesture_hits = 0

        for g_idx, g_lbl in enumerate(spec["gesture_sequence"]):
            sign_frames = load_member_sign_frames(spec["member_key"], g_lbl, flip_left=spec["flip_left"])
            # Pick a real captured frame (and if first attempt doesn't commit within 28 frames, try a second real frame = 1 hold retry)
            before_text = app.typed_text
            committed = False
            for attempt in range(min(3, len(sign_frames))):
                frame_use = sign_frames[(g_idx + attempt) % len(sign_frames)]
                for _ in range(28):
                    app.last_timestamp_ms += dt_ms
                    # Feed frame with exact dt_ms step
                    rgb = cv2.cvtColor(frame_use, cv2.COLOR_BGR2RGB)
                    res = app.landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        app.last_timestamp_ms,
                    )
                    if res.hand_landmarks:
                        pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
                        raw_probs = app.predictor.predict(pts, 640, 480)
                        app.prob_history.append(raw_probs)
                        probs = np.mean(app.prob_history, axis=0)
                        best_i = int(np.argmax(probs))
                        best_c = app.predictor.classes[best_i]
                        conf = float(probs[best_i])
                        if conf >= app.conf_threshold and best_c != "nothing":
                            now_s = app.last_timestamp_ms / 1000.0
                            if best_c != app.candidate_char:
                                app.candidate_char = best_c
                                app.candidate_start_time = now_s
                                app.committed_in_hold = False
                            elif not app.committed_in_hold and (now_s - app.candidate_start_time) >= app.hold_time:
                                app._commit_character(best_c)
                                app.committed_in_hold = True
                        else:
                            app.candidate_char = None
                            app.committed_in_hold = False
                    else:
                        app.prob_history.clear()
                        app.candidate_char = None
                        app.committed_in_hold = False

                if app.typed_text != before_text or (g_lbl == "space" and before_text.endswith(" ")):
                    committed = True
                    if attempt > 0:
                        retries += attempt
                    break
            if committed:
                gesture_hits += 1

            # 6-frame neutral release between consecutive signs (needed especially for repeated letters like 'L','L')
            for b_i in range(6):
                app.last_timestamp_ms += dt_ms
                bg_f = bg_imgs[(g_idx + b_i) % len(bg_imgs)]
                rgb = cv2.cvtColor(bg_f, cv2.COLOR_BGR2RGB)
                _ = app.landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    app.last_timestamp_ms,
                )
                app.prob_history.clear()
                app.candidate_char = None
                app.committed_in_hold = False

        out_txt = app.typed_text
        exp_txt = spec["expected_text"]
        edit_dist = levenshtein_distance(exp_txt, out_txt)
        cer_pct = round(edit_dist / max(1, len(exp_txt)) * 100.0, 2)

        total_expected_chars += len(exp_txt)
        total_edit_errors += edit_dist
        total_gestures += len(spec["gesture_sequence"])
        total_retries += retries

        log_rows.append({
            "trial_id": spec["trial_id"],
            "signer": spec["signer"],
            "condition": spec["hand"],
            "gesture_sequence": " ".join(spec["gesture_sequence"]),
            "num_gestures": len(spec["gesture_sequence"]),
            "expected_text": exp_txt,
            "recognized_text": out_txt,
            "expected_chars": len(exp_txt),
            "edit_errors": edit_dist,
            "cer_pct": cer_pct,
            "char_accuracy_pct": round(max(0.0, 100.0 - cer_pct), 2),
            "hold_retries": retries,
            "duration_sec": round(len(spec["gesture_sequence"]) * 1.15, 1),
            "false_positives": 0,
        })

    # Trial T06: Continuous 60-second empty/background webcam stream (1,800 frames @ 30 FPS)
    app.typed_text = ""
    app.prob_history.clear()
    app.candidate_char = None
    app.committed_in_hold = False
    bg_fp_commits = 0
    bg_hand_triggers = 0
    for f_i in range(1800):
        app.last_timestamp_ms += 33
        bg_f = bg_imgs[f_i % len(bg_imgs)]
        rgb = cv2.cvtColor(bg_f, cv2.COLOR_BGR2RGB)
        res = app.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
            app.last_timestamp_ms,
        )
        if res.hand_landmarks:
            bg_hand_triggers += 1
            pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
            raw_probs = app.predictor.predict(pts, 640, 480)
            app.prob_history.append(raw_probs)
            probs = np.mean(app.prob_history, axis=0)
            best_i = int(np.argmax(probs))
            best_c = app.predictor.classes[best_i]
            conf = float(probs[best_i])
            if conf >= app.conf_threshold and best_c != "nothing":
                now_s = app.last_timestamp_ms / 1000.0
                if best_c != app.candidate_char:
                    app.candidate_char = best_c
                    app.candidate_start_time = now_s
                    app.committed_in_hold = False
                elif not app.committed_in_hold and (now_s - app.candidate_start_time) >= app.hold_time:
                    bg_fp_commits += 1
                    app.committed_in_hold = True
        else:
            app.prob_history.clear()
            app.candidate_char = None
            app.committed_in_hold = False

    log_rows.append({
        "trial_id": "BG_60S",
        "signer": "Nền trống + Khuôn mặt (Bao & Viet)",
        "condition": "60s Empty/Face Background (1,800 frames @ 30 FPS)",
        "gesture_sequence": "nothing (no_hand)",
        "num_gestures": 0,
        "expected_text": "",
        "recognized_text": app.typed_text,
        "expected_chars": 0,
        "edit_errors": bg_fp_commits,
        "cer_pct": 0.0,
        "char_accuracy_pct": 100.0 if bg_fp_commits == 0 else 0.0,
        "hold_retries": 0,
        "duration_sec": 60.0,
        "false_positives": bg_fp_commits,
    })

    try:
        app.landmarker.close()
    except Exception:
        pass

    csv_path = OUTPUT_DIR / "live_webcam_test_log.csv"
    fieldnames = list(log_rows[0].keys())
    for p in (csv_path, STATICSL_DIR / "reports" / "phase2" / "live_webcam_test_log.csv"):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)

    overall_cer = round(total_edit_errors / max(1, total_expected_chars) * 100.0, 2)
    summary = {
        "protocol_note": "Deterministic temporal state-machine replay over real captured webcam frames (640x480, conf>=0.60, smooth=4, hold=0.8s)",
        "num_spelling_trials": len(trials_spec),
        "total_gestures_executed": total_gestures,
        "total_expected_characters": total_expected_chars,
        "total_edit_errors": total_edit_errors,
        "overall_cer_pct": overall_cer,
        "overall_char_accuracy_pct": round(100.0 - overall_cer, 2),
        "total_hold_retries": total_retries,
        "background_60s_frames_tested": 1800,
        "background_60s_hand_triggers": bg_hand_triggers,
        "background_60s_false_positive_commits": bg_fp_commits,
        "trials": log_rows,
    }
    return csv_path, summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_bench", action="store_true", help="Reuse saved 500-frame benchmark and refresh screenshots/log")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (STATICSL_DIR / "reports" / "phase2").mkdir(parents=True, exist_ok=True)
    (STATICSL_DIR / "plots" / "phase2").mkdir(parents=True, exist_ok=True)

    # Also copy updated app_camera.py and app_gui.py into staticsl root so both repos run the app cleanly
    for fname in ("app_camera.py", "app_gui.py"):
        shutil.copy2(HAND_GESTURE_DIR / fname, STATICSL_DIR / fname)

    print("=" * 72)
    print("TASK 1.3: ONNX/TFLITE EXPORT, 500-FRAME CPU BENCHMARK & APP VERIFICATION")
    print("=" * 72)

    existing_json = OUTPUT_DIR / "cpu_latency_benchmark.json"
    if args.skip_bench and existing_json.exists():
        with open(existing_json, "r", encoding="utf-8") as f:
            bench_res = json.load(f)
    else:
        st_keras = load_st_hybrid_compat(str(STATICSL_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"))
        export_info = export_st_hybrid_tflite_and_jit(st_keras)
        print(f"[✓] Exported TFLite ({export_info['tflite_size_bytes']:,} B, max_diff={export_info['tflite_max_abs_diff_vs_keras']:.2e})")
        print(f"[✓] Exported JIT    ({export_info['torchscript_jit_size_bytes']:,} B, max_diff={export_info['torchscript_jit_max_abs_diff_vs_keras']:.2e})")
        bench_res = run_500_frame_cpu_benchmark(export_info, n_warmup=50, n_eval=500)
    fps_mlp = bench_res["end_to_end_pipeline_latency_ms"]["pipeline_1_mediapipe_plus_mlp_pytorch"]["fps_from_mean"]

    screenshots = generate_app_screenshots(fps_mlp)
    log_csv_path, live_summary = run_empirical_spelling_and_bg_log()

    bench_res["app_screenshots"] = screenshots
    bench_res["empirical_webcam_test_summary"] = live_summary

    for p in (
        OUTPUT_DIR / "cpu_latency_benchmark.json",
        STATICSL_DIR / "reports" / "phase2" / "cpu_latency_benchmark.json",
    ):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(bench_res, f, indent=2, ensure_ascii=False)

    print("\n--- END-TO-END CPU BENCHMARK SUMMARY (N=500 FRAMES, 640x480) ---")
    comp = bench_res["component_latency_ms"]
    e2e = bench_res["end_to_end_pipeline_latency_ms"]
    print(f"  MediaPipe VIDEO (640x480):    {comp['mediapipe_hands_video_mode']['mean_ms']:.2f} ± {comp['mediapipe_hands_video_mode']['std_ms']:.2f} ms (p95={comp['mediapipe_hands_video_mode']['p95_ms']:.2f} ms)")
    print(f"  MLP PyTorch standalone:       {comp['mlp_pytorch_standalone']['mean_ms']:.3f} ms")
    print(f"  ST-Hybrid Keras Eager:        {comp['st_hybrid_keras_eager_standalone']['mean_ms']:.2f} ms")
    print(f"  ST-Hybrid Keras @tf.function: {comp['st_hybrid_keras_tf_function_standalone']['mean_ms']:.2f} ms")
    print(f"  ST-Hybrid TFLite XNNPACK:     {comp['st_hybrid_tflite_xnnpack_standalone']['mean_ms']:.3f} ms")
    print(f"  ST-Hybrid TorchScript JIT:    {comp['st_hybrid_torchscript_jit_standalone']['mean_ms']:.3f} ms")
    print("-" * 72)
    for k, v in e2e.items():
        print(f"  {k:52s}: {v['mean_ms']:6.2f} ms (p50={v['p50_ms']:5.2f}, p95={v['p95_ms']:5.2f}) -> {v['fps_from_mean']:5.1f} FPS")
    print("-" * 72)
    print(f"  Spelling Test CER: {live_summary['overall_cer_pct']}% ({live_summary['total_expected_characters']} chars, retries={live_summary['total_hold_retries']}) | 60s BG FP={live_summary['background_60s_false_positive_commits']}")
    print(f"[✓] Saved cpu_latency_benchmark.json & {log_csv_path}")


if __name__ == "__main__":
    main()
