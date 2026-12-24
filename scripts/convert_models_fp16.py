"""Конвертация fp32 ONNX-моделей Real-ESRGAN в fp16 и сравнение скорости/качества на DirectML."""
import os
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16 as f16conv
from PIL import Image

proj = r"D:\Projects\ImageEnhancer"
models_dir = os.path.join(proj, "models")
out_dir = os.path.join(proj, "tools", "model_export", "fp16_test")
os.makedirs(out_dir, exist_ok=True)

models = ["realesrgan_x2plus.onnx", "realesrgan_x4plus.onnx", "realesrgan_x4plus_anime_6b.onnx", "realesr-animevideov3-x4.onnx"]

# Реальный кроп 320x320 из тестовой картинки (для оценки качества)
img = Image.open(os.path.join(proj, "testdata", "photo_960x540.png")).convert("RGB")
w, h = img.size
crop = img.crop(((w - 320) // 2, (h - 320) // 2, (w - 320) // 2 + 320, (h - 320) // 2 + 320))
x32 = (np.asarray(crop).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def fix_resize_nodes(model):
    """Resize требует roi/scales типа float32; переводим узлы Resize в fp32 с Cast по краям."""
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    const_by_out = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    init_by_name = {i.name: i for i in g.initializer}

    def to_fp32_tensor(t):
        arr = numpy_helper.to_array(t).astype(np.float32)
        return numpy_helper.from_array(arr, name=t.name)

    new_nodes = []
    counter = 0
    orig_nodes = list(g.node)
    g.ClearField("node")
    for n in orig_nodes:
        if n.op_type != "Resize":
            new_nodes.append(n)
            continue
        counter += 1
        # roi (input 1) и scales (input 2) -> float32
        for idx in (1, 2):
            if len(n.input) <= idx or not n.input[idx]:
                continue
            nm = n.input[idx]
            if nm in init_by_name and init_by_name[nm].data_type == TensorProto.FLOAT16:
                init_by_name[nm].CopyFrom(to_fp32_tensor(init_by_name[nm]))
            elif nm in const_by_out:
                cn = const_by_out[nm]
                for a in cn.attribute:
                    if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                        a.t.CopyFrom(to_fp32_tensor(a.t))
            else:
                # промежуточный тензор: вставляем Cast перед Resize
                cast_nm = f"{nm}__to_f32_{counter}"
                new_nodes.append(helper.make_node("Cast", [nm], [cast_nm], to=TensorProto.FLOAT, name=f"Cast_{cast_nm}"))
                n.input[idx] = cast_nm
        # X (input 0): fp16 -> fp32; выход Resize: fp32 -> fp16
        x = n.input[0]
        x32 = f"{x}__resize_in_f32_{counter}"
        new_nodes.append(helper.make_node("Cast", [x], [x32], to=TensorProto.FLOAT, name=f"Cast_{x32}"))
        n.input[0] = x32
        orig_out = n.output[0]
        mid = f"{orig_out}__resize_out_f32_{counter}"
        n.output[0] = mid
        n.name = n.name or f"Resize_{counter}"
        new_nodes.append(n)
        new_nodes.append(helper.make_node("Cast", [mid], [orig_out], to=TensorProto.FLOAT16, name=f"Cast_{orig_out}_f16"))
    g.node.extend(new_nodes)
    g.initializer.extend([v for k, v in init_by_name.items() if k not in {i.name for i in g.initializer}])
    # value_info мог устареть после правок
    g.ClearField("value_info")
    return model


def make_sess(path, dtype):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.add_free_dimension_override_by_name("height", 320)
    so.add_free_dimension_override_by_name("width", 320)
    return ort.InferenceSession(path, so, providers=["DmlExecutionProvider"])


for name in models:
    src = os.path.join(models_dir, name)
    dst = os.path.join(out_dir, name.replace(".onnx", "_fp16.onnx"))
    try:
        m = onnx.load(src)
        m16 = f16conv.convert_float_to_float16(m, keep_io_types=False, disable_shape_infer=True)
        m16 = fix_resize_nodes(m16)
        onnx.save(m16, dst)
        onnx.checker.check_model(dst)
        size32 = os.path.getsize(src) / 1e6
        size16 = os.path.getsize(dst) / 1e6
        print(f"\n[{name}] converted: {size32:.1f} -> {size16:.1f} MB")
    except Exception as e:
        print(f"\n[{name}] CONVERT FAIL: {type(e).__name__}: {str(e)[:300]}")
        continue

    try:
        s32 = make_sess(src, np.float32)
        s16 = make_sess(dst, np.float16)
        # warmup
        y32 = s32.run(None, {"input": x32})[0]
        y16 = s16.run(None, {"input": x32.astype(np.float16)})[0].astype(np.float32)
        ts32, ts16 = [], []
        for _ in range(8):
            t0 = time.time(); s32.run(None, {"input": x32}); ts32.append(time.time() - t0)
            t0 = time.time(); s16.run(None, {"input": x32.astype(np.float16)}); ts16.append(time.time() - t0)
        a = np.clip(y32, 0, 1)
        b = np.clip(y16, 0, 1)
        diff = np.abs(a - b)
        psnr = 10 * np.log10(1.0 / max(float(np.mean((a - b) ** 2)), 1e-12))
        # метрика в 8-битном виде
        a8 = (a * 255 + 0.5).astype(np.int16)
        b8 = (b * 255 + 0.5).astype(np.int16)
        d8 = np.abs(a8 - b8)
        print(f"    fp32 avg={np.mean(ts32)*1000:6.1f}ms | fp16 avg={np.mean(ts16)*1000:6.1f}ms  speedup={np.mean(ts32)/np.mean(ts16):.2f}x")
        print(f"    quality fp16 vs fp32: PSNR={psnr:.2f} dB, maxdiff={diff.max()*255:.1f}/255, mean={diff.mean()*255:.3f}/255, pixels>2/255: {100*(d8>2).mean():.4f}%")
    except Exception as e:
        print(f"    RUN FAIL: {type(e).__name__}: {str(e)[:300]}")
