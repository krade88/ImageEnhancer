"""Переименовывает выходные символьные измерения height/width -> out_height/out_width,
чтобы в ORT можно было задать free-dimension override для входа (тайл) без конфликта с выходом.
Проверяет, что результат с override совпадает с исходной динамической моделью."""
import hashlib
import json
import os
import shutil
import time

import numpy as np
import onnx
import onnxruntime as ort

proj = r"D:\Projects\ImageEnhancer"
models_dir = os.path.join(proj, "models")
cache_dir = os.path.expandvars(r"%LOCALAPPDATA%\ImageEnhancer\models")
manifest_path = os.path.join(models_dir, "manifest.json")
tmpdir = os.path.join(os.environ["TEMP"], "ie_patch_dims")
os.makedirs(tmpdir, exist_ok=True)

manifest = json.load(open(manifest_path, encoding="utf-8"))
core = [e for e in manifest if e["kind"] in ("photo", "anime_video")]

T = 320


def dims(v):
    return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]


def session(path, overrides=None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if overrides:
        for k, v in overrides.items():
            so.add_free_dimension_override_by_name(k, v)
    return ort.InferenceSession(path, so, providers=["DmlExecutionProvider"])


for e in core:
    src = os.path.join(models_dir, e["file"])
    if not os.path.exists(src):
        print("MISSING", src)
        continue
    m = onnx.load(src)
    print(f"\n[{e['file']}] IN {dims(m.graph.input[0])} OUT {dims(m.graph.output[0])}")
    # Исходная динамическая сессия (baseline)
    x = (np.random.rand(1, 3, T, T) * 0.5 + 0.25).astype(np.float32)
    s_orig = session(src)
    y_orig = s_orig.run(None, {"input": x})[0]

    renamed = 0
    for v in list(m.graph.output) + list(m.graph.value_info) + list(m.graph.input):
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param == "height":
                d.dim_param = "out_height"
                renamed += 1
            elif d.dim_param == "width":
                d.dim_param = "out_width"
                renamed += 1
    print("  renamed dims:", renamed)
    # Входные размеры должны остаться height/width
    for v in m.graph.input:
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param == "out_height":
                d.dim_param = "height"
            elif d.dim_param == "out_width":
                d.dim_param = "width"
    print("  IN after:", dims(m.graph.input[0]), "OUT after:", dims(m.graph.output[0]))
    tmp = os.path.join(tmpdir, e["file"])
    onnx.save(m, tmp)

    s_new = session(tmp, {"height": T, "width": T})
    t0 = time.time()
    y_new = s_new.run(None, {"input": x})[0]
    dt_first = time.time() - t0
    ts = []
    for _ in range(5):
        t0 = time.time()
        y_new = s_new.run(None, {"input": x})[0]
        ts.append(time.time() - t0)
    diff = float(np.max(np.abs(y_orig - y_new)))
    print(f"  out shape {y_new.shape} maxdiff vs dynamic={diff:.2e} avg={np.mean(ts)*1000:.1f} ms")
    if y_new.shape != y_orig.shape or diff > 1e-4:
        print("  !! MISMATCH — не заменяю")
        continue

    shutil.copyfile(tmp, src)
    data = open(src, "rb").read()
    e["sha256"] = hashlib.sha256(data).hexdigest()
    e["size"] = len(data)
    # обновляем локальный кэш и маркер
    dst = os.path.join(cache_dir, e["file"])
    shutil.copyfile(src, dst)
    with open(dst + ".sha256", "w") as fh:
        fh.write(e["sha256"])
    print("  patched, sha256:", e["sha256"][:16], "size:", e["size"])

with open(manifest_path, "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
print("\nmanifest updated")
