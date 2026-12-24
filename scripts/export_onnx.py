#!/usr/bin/env python3
"""Export the official Real-ESRGAN PyTorch weights to ONNX for the Rust enhancer.

Self-contained: the network definitions below are derived from the standard
Real-ESRGAN / BasicSR code (BSD-3-Clause / Apache-2.0), so neither ``basicsr``
nor ``realesrgan`` needs to be installed.  Only ``torch``, ``onnx``,
``onnxruntime`` and ``numpy`` are required.

Usage (from anywhere):
    python scripts/export_onnx.py

Outputs written to ``<repo>/models``:
    realesrgan_x2plus.onnx          RRDBNet, 23 blocks, scale 2 (pixel-unshuffle)
    realesrgan_x4plus.onnx          RRDBNet, 23 blocks, scale 4
    realesrgan_x4plus_anime_6b.onnx RRDBNet,  6 blocks, scale 4
    realesr-animevideov3-x<S>.onnx  SRVGGNetCompact, scale S inferred from weights
    manifest.json                   name/file/scale/sha256/size/kind for every model

All models take a float32 NCHW RGB tensor in [0, 1] named ``input`` with shape
[1, 3, H, W] (H, W dynamic) and return ``output`` of shape [1, 3, S*H, S*W].
Note: the x2 model uses pixel-unshuffle, so H and W must be even for it.

The script is idempotent: re-running it re-exports, re-verifies, and rewrites
``manifest.json`` from the files on disk.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
WEIGHTS_DIR = REPO_ROOT / "tools" / "model_export" / "weights"

INPUT_NAME = "input"
OUTPUT_NAME = "output"
OPSET = 17

# Official Real-ESRGAN release assets (url, known sha256 of the official file).
WEIGHTS: Dict[str, Tuple[str, str]] = {
    "RealESRGAN_x2plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    ),
    "RealESRGAN_x4plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
    ),
    "RealESRGAN_x4plus_anime_6B.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
    ),
    "realesr-animevideov3.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
    ),
}

VERIFY_SHAPES: List[Tuple[int, int, int, int]] = [
    (1, 3, 48, 48),    # primary comparison shape
    (1, 3, 64, 64),    # square
    (1, 3, 96, 128),   # non-square, non-power-of-two friendly
]


# --------------------------------------------------------------------------- #
# Architectures (Real-ESRGAN / BasicSR, standard MIT/BSD/Apache code)
# --------------------------------------------------------------------------- #
class ResidualDenseBlock(nn.Module):
    """Residual Dense Block used in RRDB (ESRGAN / Real-ESRGAN)."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        # Empirically, 0.2 residual scaling for better performance.
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


def pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Inverse of pixel shuffle (same channel ordering as BasicSR)."""
    b, c, hh, hw = x.size()
    out_channel = c * (scale ** 2)
    # Guard is a pure runtime check; skip it while tracing so the exporter does
    # not bake a Python bool derived from a symbolic shape into the graph.
    if not torch.jit.is_tracing() and (hh % scale != 0 or hw % scale != 0):
        raise ValueError(f"pixel_unshuffle: H={hh}, W={hw} must be divisible by {scale}")
    h = hh // scale
    w = hw // scale
    x_view = x.view(b, c, h, scale, w, scale)
    return x_view.permute(0, 1, 3, 5, 2, 4).reshape(b, out_channel, h, w)


class RRDBNet(nn.Module):
    """RRDBNet from Real-ESRGAN (x2 uses pixel-unshuffle, x4 plain input)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # Upsample
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(x, scale=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        # Upsample
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


class SRVGGNetCompact(nn.Module):
    """Compact VGG-style SR network from Real-ESRGAN (realesr-animevideov3).

    Matches the official Real-ESRGAN implementation: the ``body`` ModuleList
    holds [conv, PReLU] * (num_conv + 1) followed by the final conv (whose
    output has ``num_out_ch * upscale**2`` channels); ``upsampler`` is a
    PixelShuffle; the nearest-upsampled input is added afterwards (global
    residual connection on the HR output).
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 16,
        upscale: int = 4,
        act_type: str = "prelu",
    ):
        super().__init__()
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_conv = num_conv
        self.upscale = upscale
        self.act_type = act_type

        def make_act() -> nn.Module:
            if act_type == "relu":
                return nn.ReLU(inplace=True)
            if act_type == "prelu":
                return nn.PReLU(num_parameters=num_feat)
            if act_type == "leakyrelu":
                return nn.LeakyReLU(negative_slope=0.1, inplace=True)
            raise ValueError(f"Unsupported act_type: {act_type}")

        self.body = nn.ModuleList()
        # First conv + activation
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(make_act())
        # Body convs + activations
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(make_act())
        # Last conv (produces upscale**2 * num_out_ch channels) -- still in body
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        # Pixel-shuffle upsampler
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        # Add the nearest-upsampled input; the network learns the residual.
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


# --------------------------------------------------------------------------- #
# Model specifications
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    name: str                 # manifest name (for SRVGG, derived after scale inference)
    file: str                 # output .onnx file name (may contain {scale})
    kind: str                 # "photo" | "anime_video"
    arch: str                 # "rrdb" | "srvgg"
    weight_file: str
    scale: Optional[int] = None       # None -> infer from checkpoint
    num_block: Optional[int] = None   # RRDB only
    num_feat: int = 64
    num_grow_ch: int = 32


MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        name="realesrgan_x4plus",
        file="realesrgan_x4plus.onnx",
        kind="photo",
        arch="rrdb",
        weight_file="RealESRGAN_x4plus.pth",
        scale=4,
        num_block=23,
    ),
    ModelSpec(
        name="realesrgan_x2plus",
        file="realesrgan_x2plus.onnx",
        kind="photo",
        arch="rrdb",
        weight_file="RealESRGAN_x2plus.pth",
        scale=2,
        num_block=23,
    ),
    ModelSpec(
        name="realesrgan_x4plus_anime_6b",
        file="realesrgan_x4plus_anime_6b.onnx",
        kind="photo",
        arch="rrdb",
        weight_file="RealESRGAN_x4plus_anime_6B.pth",
        scale=4,
        num_block=6,
    ),
    ModelSpec(
        name="realesr-animevideov3-x{scale}",
        file="realesr-animevideov3-x{scale}.onnx",
        kind="anime_video",
        arch="srvgg",
        weight_file="realesr-animevideov3.pth",
        scale=None,  # inferred from the checkpoint (official weights are x4)
    ),
]

_MANIFEST_ORDER = [
    "realesrgan_x2plus",
    "realesrgan_x4plus",
    "realesrgan_x4plus_anime_6b",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human_mb(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MB"


def ensure_weight(filename: str, weights_dir: Path) -> Path:
    """Return path to a verified official checkpoint, downloading it if needed."""
    url, expected_sha = WEIGHTS[filename]
    path = weights_dir / filename
    if path.exists():
        actual = sha256_file(path)
        if actual != expected_sha:
            raise RuntimeError(
                f"{path} sha256 mismatch: got {actual}, expected {expected_sha}. "
                "Delete the file and re-run to re-download."
            )
        return path

    weights_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"[download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "export_onnx.py"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    actual = sha256_file(tmp)
    if actual != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded {filename} has sha256 {actual}, expected {expected_sha} "
            "(HTML error page or corrupted download?)"
        )
    tmp.replace(path)
    return path


def load_checkpoint_state(path: Path) -> Tuple[Dict[str, torch.Tensor], str]:
    """Load a Real-ESRGAN checkpoint and return (state_dict, source_description).

    Handles plain state dicts as well as {'params_ema': ...} / {'params': ...}
    wrappers; strips a leading 'module.' if present and casts to float32.
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pragma: no cover - only for exotic pickle layouts
        print(f"  [warn] weights_only=True load failed ({exc}); retrying with weights_only=False")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Unexpected checkpoint object type: {type(ckpt)}")

    source = "plain state_dict"
    state = ckpt
    for key in ("params_ema", "params", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            state = ckpt[key]
            source = f"'{key}'"
            break

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not torch.is_tensor(v):
            continue
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v.detach().to("cpu", dtype=torch.float32)
    if not cleaned:
        raise RuntimeError(f"No tensors found in checkpoint {path}")
    return cleaned, source


def infer_rrdb_config(state: Dict[str, torch.Tensor]) -> Tuple[int, int, int, int]:
    """Infer (scale, num_block, num_feat, conv_first_in_ch) from RRDB state dict."""
    conv_first_w = state["conv_first.weight"]
    in_ch = int(conv_first_w.shape[1])
    num_feat = int(conv_first_w.shape[0])
    if in_ch == 3:
        scale = 4
    elif in_ch == 12:
        scale = 2
    elif in_ch == 48:
        scale = 1
    else:
        raise RuntimeError(f"Cannot infer RRDB scale from conv_first in_channels={in_ch}")
    block_ids = set()
    for k in state:
        m = re.fullmatch(r"body\.(\d+)\.rdb1\.conv1\.weight", k)
        if m:
            block_ids.add(int(m.group(1)))
    num_block = len(block_ids)
    if sorted(block_ids) != list(range(num_block)):
        raise RuntimeError(f"Non-contiguous RRDB block indices: {sorted(block_ids)}")
    return scale, num_block, num_feat, in_ch


def infer_srvgg_config(state: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """Infer SRVGGNetCompact config from the checkpoint tensor shapes.

    Layout: body.0 = first conv, body.1 = PReLU(64), body.2..body.(2N) =
    conv+act pairs, body.(2N+2) = final conv with out_channels = 3 * scale^2.
    """
    conv_indices = sorted(
        int(m.group(1))
        for k in state
        for m in [re.fullmatch(r"body\.(\d+)\.weight", k)]
        if m and state[k].ndim == 4
    )
    if len(conv_indices) < 3 or conv_indices[0] != 0:
        raise RuntimeError(f"Unexpected SRVGG conv indices: {conv_indices}")
    if conv_indices != list(range(0, conv_indices[-1] + 1, 2)):
        raise RuntimeError(f"SRVGG conv indices are not every other module: {conv_indices}")
    last_idx = conv_indices[-1]
    num_feat = int(state["body.0.weight"].shape[0])
    num_in_ch = int(state["body.0.weight"].shape[1])
    out_ch_last = int(state[f"body.{last_idx}.weight"].shape[0])
    if out_ch_last % 3 != 0:
        raise RuntimeError(f"SRVGG final conv out_channels={out_ch_last} not divisible by 3")
    up_area = out_ch_last // 3
    scale = math.isqrt(up_area)
    if scale * scale != up_area or scale < 1:
        raise RuntimeError(f"SRVGG final conv out_channels={out_ch_last} is not 3*scale^2")
    num_conv = (last_idx - 2) // 2  # number of intermediate convs (official: 16)
    # PReLU parameter present for the first activation and every intermediate one.
    for act_idx in range(1, last_idx, 2):
        key = f"body.{act_idx}.weight"
        if key not in state or state[key].ndim != 1:
            raise RuntimeError(f"Expected PReLU parameter at '{key}' (act_type='prelu')")
    return {
        "num_in_ch": num_in_ch,
        "num_out_ch": 3,
        "num_feat": num_feat,
        "num_conv": num_conv,
        "upscale": scale,
        "num_parameters_total": len(state),
    }


def build_model(spec: ModelSpec, state: Dict[str, torch.Tensor]) -> Tuple[nn.Module, int, str]:
    """Instantiate the architecture for ``spec``, load weights strictly, return (model, scale, info)."""
    if spec.arch == "rrdb":
        scale, num_block, num_feat, _ = infer_rrdb_config(state)
        if spec.scale is not None and scale != spec.scale:
            raise RuntimeError(f"{spec.weight_file}: inferred scale {scale} != configured {spec.scale}")
        if spec.num_block is not None and num_block != spec.num_block:
            raise RuntimeError(f"{spec.weight_file}: inferred num_block {num_block} != configured {spec.num_block}")
        if num_feat != spec.num_feat:
            raise RuntimeError(f"{spec.weight_file}: inferred num_feat {num_feat} != configured {spec.num_feat}")
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=scale,
            num_feat=num_feat,
            num_block=num_block,
            num_grow_ch=spec.num_grow_ch,
        )
        info = f"RRDBNet num_block={num_block} num_feat={num_feat} num_grow_ch={spec.num_grow_ch} scale={scale}"
    elif spec.arch == "srvgg":
        cfg = infer_srvgg_config(state)
        scale = cfg["upscale"]
        if spec.scale is not None and scale != spec.scale:
            raise RuntimeError(f"{spec.weight_file}: inferred scale {scale} != configured {spec.scale}")
        model = SRVGGNetCompact(
            num_in_ch=cfg["num_in_ch"],
            num_out_ch=cfg["num_out_ch"],
            num_feat=cfg["num_feat"],
            num_conv=cfg["num_conv"],
            upscale=scale,
            act_type="prelu",
        )
        info = (
            f"SRVGGNetCompact num_conv={cfg['num_conv']} num_feat={cfg['num_feat']} "
            f"upscale={scale} act_type=prelu"
        )
    else:
        raise ValueError(f"Unknown arch: {spec.arch}")

    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:  # strict=True raises already; defensive
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    model.float()
    return model, scale, info


def export_onnx(model: nn.Module, out_path: Path) -> None:
    """Trace-export the model with dynamic H/W (batch fixed at 1)."""
    model.eval()
    # 64x64 is valid for every architecture (even, so x2 pixel-unshuffle works).
    dummy = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    export_kwargs = dict(
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={
            INPUT_NAME: {2: "height", 3: "width"},
            OUTPUT_NAME: {2: "height", 3: "width"},
        },
        opset_version=OPSET,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
        export_params=True,
        keep_initializers_as_inputs=False,
        dynamo=False,  # legacy TorchScript-based exporter: honours dynamic_axes/opset
        external_data=False,  # single self-contained .onnx file
    )
    with warnings.catch_warnings():
        # torch >= 2.9 prints a deprecation notice for the legacy exporter; we
        # intentionally use it because it supports dynamic_axes/opset_version.
        warnings.filterwarnings(
            "ignore",
            message=r"You are using the legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        with torch.no_grad():
            torch.onnx.export(model, dummy, str(tmp_path), **export_kwargs)
    tmp_path.replace(out_path)


def verify_model(model: nn.Module, onnx_path: Path, scale: int) -> List[Dict[str, object]]:
    """Compare ONNX Runtime CPU output against PyTorch on several input shapes."""
    onnx.checker.check_model(str(onnx_path))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if len(inputs) != 1 or inputs[0].name != INPUT_NAME:
        raise RuntimeError(f"Unexpected ONNX inputs: {[(i.name, i.shape, i.type) for i in inputs]}")
    if len(outputs) != 1 or outputs[0].name != OUTPUT_NAME:
        raise RuntimeError(f"Unexpected ONNX outputs: {[(o.name, o.shape, o.type) for o in outputs]}")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise RuntimeError(f"Unexpected ONNX dtypes: {inputs[0].type} -> {outputs[0].type}")

    model.eval()
    gen = torch.Generator().manual_seed(20240607)
    results: List[Dict[str, object]] = []
    for shape in VERIFY_SHAPES:
        torch.manual_seed(1234)
        x = torch.rand(shape, generator=gen, dtype=torch.float32)  # RGB [0,1], NCHW
        with torch.no_grad():
            ref = model(x).cpu().numpy()
        got = sess.run([OUTPUT_NAME], {INPUT_NAME: x.numpy()})[0]
        expected_shape = (shape[0], shape[1], shape[2] * scale, shape[3] * scale)
        if tuple(got.shape) != expected_shape or tuple(ref.shape) != expected_shape:
            raise RuntimeError(
                f"Shape mismatch for input {shape}: torch={tuple(ref.shape)} onnx={tuple(got.shape)} "
                f"expected={expected_shape}"
            )
        if not np.all(np.isfinite(got)):
            raise RuntimeError(f"Non-finite values in ONNX output for input {shape}")
        max_abs = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
        mean_abs = float(np.mean(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
        results.append(
            {
                "input_shape": list(shape),
                "output_shape": list(got.shape),
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
            }
        )
    return results


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    torch.set_grad_enabled(False)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"torch={torch.__version__} onnx={onnx.__version__} onnxruntime={ort.__version__} numpy={np.__version__}")
    print(f"weights dir: {WEIGHTS_DIR}")
    print(f"models  dir: {MODELS_DIR}")

    manifest_entries: List[Dict[str, object]] = []
    exit_code = 0

    for spec in MODEL_SPECS:
        t0 = time.time()
        print("\n" + "=" * 78)
        weight_path = ensure_weight(spec.weight_file, WEIGHTS_DIR)
        state, source = load_checkpoint_state(weight_path)
        model, scale, info = build_model(spec, state)
        resolved_name = spec.name.format(scale=scale)
        resolved_file = spec.file.format(scale=scale)
        print(f"[{resolved_name}]")
        print(f"  weight file : {weight_path.name} (sha256 {sha256_file(weight_path)})")
        print(f"  state source: {source}, {len(state)} tensors, strict load OK")
        print(f"  arch        : {info}")

        out_path = MODELS_DIR / resolved_file
        export_onnx(model, out_path)
        print(f"  exported    : {out_path} ({human_mb(out_path.stat().st_size)})")

        try:
            checks = verify_model(model, out_path, scale)
        except Exception as exc:
            print(f"  VERIFY FAILED: {type(exc).__name__}: {exc}")
            exit_code = 1
            continue

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        print(f"  onnx io     : input {sess.get_inputs()[0].name} {sess.get_inputs()[0].shape} {sess.get_inputs()[0].type} "
              f"-> output {sess.get_outputs()[0].name} {sess.get_outputs()[0].shape} {sess.get_outputs()[0].type}")
        max_diff_overall = 0.0
        for c in checks:
            max_diff_overall = max(max_diff_overall, float(c["max_abs_diff"]))
            print(
                f"  verify      : input {c['input_shape']} -> output {c['output_shape']}  "
                f"max_abs_diff={c['max_abs_diff']:.3e}  mean_abs_diff={c['mean_abs_diff']:.3e}"
            )
        if max_diff_overall > 1e-4:
            print(f"  VERIFY FAILED: max abs diff {max_diff_overall:.3e} exceeds 1e-4")
            exit_code = 1
            continue

        digest = sha256_file(out_path)
        size = out_path.stat().st_size
        print(f"  sha256      : {digest}")
        print(f"  size        : {size} bytes ({human_mb(size)})  [{time.time() - t0:.1f}s]")
        manifest_entries.append(
            {
                "name": resolved_name,
                "file": resolved_file,
                "scale": scale,
                "sha256": digest,
                "size": size,
                "kind": spec.kind,
            }
        )

    if exit_code != 0:
        print("\nOne or more models failed verification; manifest.json NOT written.")
        return exit_code

    # Stable manifest order: x2plus, x4plus, anime_6b, then anime video.
    order = {name: i for i, name in enumerate(_MANIFEST_ORDER)}
    manifest_entries.sort(key=lambda e: (order.get(str(e["name"]), len(order)), str(e["name"])))

    manifest_path = MODELS_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest_entries, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("\n" + "=" * 78)
    print(f"Manifest written: {manifest_path}")
    for e in manifest_entries:
        print(
            f"  {e['file']:<32} scale={e['scale']} kind={e['kind']:<11} "
            f"size={e['size']} ({human_mb(int(e['size']))}) sha256={e['sha256']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
