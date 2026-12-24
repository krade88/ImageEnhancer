Real-ESRGAN ONNX models for ImageEnhancer
=========================================

All files in this directory were exported from the official Real-ESRGAN
PyTorch weights with scripts/export_onnx.py (torch 2.14.1+cpu, onnx 1.23.2,
opset 17, legacy TorchScript exporter, do_constant_folding=True, eval mode,
float32, single self-contained .onnx file, no external data).

Common ONNX interface
---------------------
  All Real-ESRGAN models in this directory are stored in float16 (as well as MangaJaNai):
  input : name "input",  float16, NCHW, RGB, values in [0, 1]
          shape [1, 3, H, W]  (batch fixed 1, H/W dynamic: dim names height/width)
  output: name "output", float16, NCHW, RGB (roughly [0, 1])
          shape [1, 3, scale*H, scale*W]  (dim names out_height/out_width)
  (The ONNX files were converted from the fp32 exports with onnxconverter-common 1.16,
  scripts/convert_models_fp16.py; Resize nodes are kept in fp32 with Cast at their borders.
  On DirectML fp16 is 1.5-2x faster than fp32 per tile and file size is halved;
  PSNR(fp16 vs fp32) on a real 320x320 photo tile: x2plus 60.1 dB, x4plus 59.0 dB,
  anime_6B 62.9 dB, animevideov3 68.6 dB.)
  Note: output symbolic dims were renamed from height/width to out_height/out_width
  (scripts/patch_onnx_dims.py) so that ONNX Runtime's free-dimension override can pin
  the input tile (height/width = tile size) without conflicting with the output shape.
  DirectML then avoids rebuilding kernels per call: ~5-22% faster per tile and a much
  shorter first inference. Output values are bit-identical to the dynamic-shape models.

Files
-----
  realesrgan_x2plus.onnx           RRDBNet, 23 RRDB blocks, scale 2, "photo"
  realesrgan_x4plus.onnx           RRDBNet, 23 RRDB blocks, scale 4, "photo"
  realesrgan_x4plus_anime_6b.onnx  RRDBNet,  6 RRDB blocks, scale 4, "photo" (illustration/graphics)
  realesr-animevideov3-x4.onnx     SRVGGNetCompact, num_conv=16, scale 4, "anime_video"
  manifest.json                    name/file/scale/sha256/size/kind for each model

Notes:
  * realesrgan_x2plus uses pixel-unshuffle (inverse pixel-shuffle) before the
    first conv, so H and W must be even (otherwise 2xH, 2xW output).
  * realesrgan_x2plus/x4plus/anime_6b are exported from 'params_ema'.
  * realesr-animevideov3.pth is the only asset in release v0.2.5.0 (no -x2/-x3
    variants exist). From the checkpoint shapes: 53 tensors under 'params',
    16 intermediate body convs (last conv is body.34) and final conv
    out_channels = 48 = 3 * 4^2, so native scale is 4 (x4). This matches the
    official Real-ESRGAN inference code: SRVGGNetCompact(num_in_ch=3,
    num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu').
  * SRVGGNetCompact forward follows the official Real-ESRGAN implementation:
    sequential conv/PReLU body ending in the upsampling conv -> PixelShuffle ->
    add nearest-upsampled input (global residual on the HR output).

Verification
------------
Each model was checked with onnxruntime CPU against the PyTorch output on
random RGB [0,1] tensors of shapes [1,3,48,48], [1,3,64,64], [1,3,96,128]
(max absolute difference for all shapes is <= 4.5e-6). See tools/model_export/
export_log.txt for the full log.

Weights sources (official Real-ESRGAN GitHub releases)
------------------------------------------------------
  RealESRGAN_x2plus.pth
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
    sha256 49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb
  RealESRGAN_x4plus.pth
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
    sha256 4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1
  RealESRGAN_x4plus_anime_6B.pth
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
    sha256 f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da
  realesr-animevideov3.pth
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth
    sha256 b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d

Licenses / attribution
----------------------
  * Real-ESRGAN (weights, RRDBNet, SRVGGNetCompact): BSD-3-Clause
    Copyright (c) 2021, Tencent ARC Lab. https://github.com/xinntao/Real-ESRGAN
  * BasicSR (RRDBNet / ResidualDenseBlock / pixel_unshuffle reference code):
    Apache-2.0. https://github.com/XPixelGroup/BasicSR
  * The architecture definitions in scripts/export_onnx.py are self-contained
    re-implementations of that standard code; no basicsr/realesrgan package is
    required.

Re-export
---------
  cd D:\Projects\ImageEnhancer
  tools\model_export\.venv\Scripts\python.exe scripts\export_onnx.py
  (re-downloads missing weights into tools/model_export/weights, re-exports
  all four models, re-verifies them, and rewrites manifest.json)

Optional / not integrated: GFPGAN v1.4 face restoration ONNX
-------------------------------------------------------------
  URL (FaceFusion mirror on HuggingFace):
    https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx
    (also https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx)
  Size: 340,299,087 bytes
  SHA-256: accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385
  ONNX: opset 15, ir_version 6, producer pytorch 2.0.0, 846 nodes, standard ops only
  Input : "input"  float32 NCHW [1, 3, 512, 512] (static 512x512), RGB in [-1, 1]
          i.e. (pixel/255 - 0.5) / 0.5 on an FFHQ 512x512 aligned face crop
  Output: "output" float32 NCHW [1, 3, 512, 512], RGB in [-1, 1]
          convert back with (y + 1) / 2 clipped to [0, 1]
  Verified: appears as 340299087 bytes, matches HF LFS sha256, ran on ORT CPU
  (~2 s) and rejects 256x256 input. A copy is in
  tools/model_export/gfpgan_probe/gfpgan_1.4.onnx (not wired into the app).
  Upstream GFPGAN v1.4 (TencentARC/GFPGAN) is Apache-2.0; the FaceFusion model
  repo carries no explicit license metadata on HuggingFace.

MangaJaNai ONNX models (B/W manga; profile "Манга")
---------------------------------------------------
Seven 4x models, each trained for a page-height bucket (1200, 1300, 1400,
1500, 1600, 1920, 2048 px). The app picks the bucket nearest to the input
height and downloads it lazily on first use (not stored in this repository).
Interface: input "input" float16 NCHW RGB [0,1] [1,3,H,W] (grayscale pages),
output "output" float16 NCHW RGB [1,3,4H,4W]; opset 17; 33,859,540 bytes each.

  Original weights / project: MangaJaNai, by the-database
    https://github.com/the-database/MangaJaNai
  ONNX (fp16) conversion: Lolle2000la, release v3.0.0-onnx
    https://github.com/Lolle2000la/MangaJaNai/releases/tag/v3.0.0-onnx
  Re-hosted files (manifest "url"): komi-kun/komi-kun-upscale-models,
    release upscale-models-v1
    https://github.com/komi-kun/komi-kun-upscale-models/releases/tag/upscale-models-v1

  Licence: CC BY-NC 4.0 (Attribution-NonCommercial 4.0 International).
    Non-commercial use only. Attribution to the-database (weights) and
    Lolle2000la (ONNX conversion) is required. The model files are separate
    works and are NOT covered by the MIT licence of ImageEnhancer. The app
    never bundles them; they are downloaded at the user's request.
