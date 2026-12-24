//! Инференс ONNX-моделей через ONNX Runtime (`ort`): DirectML (GPU) с откатом на CPU.
//! Реализует тайловый апскейл RGB-изображений моделями Real-ESRGAN и MangaJaNai.
//!
//! onnxruntime.dll (DirectML-сборка) загружается динамически (`load-dynamic`) и ищется
//! рядом с exe; сюда же кладётся DirectML.dll.
//!
//! Важно: DirectML перекомпилирует граф под каждую новую форму входа, поэтому все тайлы
//! имеют фиксированный размер T×T (края добираются повтором крайних пикселей) — это
//! заметно быстрее варианта с тайлами переменного размера.

use crate::config::manifest_entry;
use crate::models::ensure_model;
use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use ort::ep;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    DirectMl,
    Cpu,
}

impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Self::DirectMl => "GPU (DirectML)",
            Self::Cpu => "CPU",
        }
    }
}

static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Ищет onnxruntime.dll: переменная IE_ORT_DLL, папка exe (и уровень выше — для cargo test),
/// затем кэш приложения.
fn find_runtime_dll() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("IE_ORT_DLL") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("onnxruntime.dll");
            if p.exists() {
                return Some(p);
            }
            if let Some(up) = dir.parent() {
                let p = up.join("onnxruntime.dll");
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    let p = crate::config::cache_dir().join("runtime").join("onnxruntime.dll");
    if p.exists() {
        return Some(p);
    }
    None
}

fn env() -> Result<&'static Environment> {
    match ENV.get_or_init(|| {
        let Some(dll) = find_runtime_dll() else {
            return Err(
                "не найден onnxruntime.dll (он должен лежать рядом с exe или в папке runtime/)"
                    .to_string(),
            );
        };
        let builder = ort::init_from(&dll)
            .map_err(|e| format!("не удалось загрузить {}: {e}", dll.display()))?;
        builder
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(e) => Ok(e),
        Err(e) => Err(anyhow!("не удалось инициализировать ONNX Runtime: {e}")),
    }
}

/// Один загруженный апскейлер (модель + сессия ONNX Runtime).
pub struct Upscaler {
    session: Session,
    pub scale: u32,
    pub tile: u32,
    pub overlap: u32,
    pub device: Device,
    pub model_file: String,
    /// Модель принимает/возвращает float16 (например, MangaJaNai).
    pub fp16: bool,
}

impl Upscaler {
    pub fn load(model_file: &str, scale: u32, tile: u32, use_gpu: bool) -> Result<Self> {
        let path = crate::models::model_path(model_file);
        if !path.exists() {
            bail!(
                "модель не найдена: {}\nОна скачается автоматически при первом запуске обработки.",
                path.display()
            );
        }
        let env = env()?;
        let tile = tile.clamp(64, 1024);
        let overlap = 16u32.min(tile / 4);
        if tile <= 2 * overlap {
            bail!("слишком маленький тайл: {tile}");
        }
        let fp16 = manifest_entry(model_file)
            .and_then(|e| e.dtype.as_deref())
            .map(|d| d.eq_ignore_ascii_case("f16"))
            .unwrap_or(false);

        let mut device = Device::Cpu;
        let mut session: Option<Session> = None;

        if use_gpu {
            let attempt: ort::Result<Session> = (|| {
                let builder = Session::builder(env)?;
                let mut builder = builder
                    .with_execution_providers([ep::DirectML::default().build().error_on_failure()])?;
                builder.commit_from_file(&path)
            })();
            match attempt {
                Ok(s) => {
                    device = Device::DirectMl;
                    session = Some(s);
                }
                Err(e) => {
                    log::warn!(
                        "Не удалось создать GPU-сессию DirectML для {model_file}: {e}. Откат на CPU."
                    );
                }
            }
        }

        let session = match session {
            Some(s) => s,
            None => {
                let mut builder = Session::builder(env)?;
                builder
                    .commit_from_file(&path)
                    .with_context(|| format!("загрузка модели {}", path.display()))?
            }
        };

        Ok(Self {
            session,
            scale,
            tile,
            overlap,
            device,
            model_file: model_file.to_string(),
            fp16,
        })
    }

    /// Апскейлит RGB8-изображение (w×h) и возвращает RGB8 размера out_w×out_h.
    /// out_w/out_h должны быть не больше w·scale / h·scale (например, с округлением до чётного).
    pub fn upscale_rgb(
        &mut self,
        rgb: &[u8],
        w: usize,
        h: usize,
        out_w: usize,
        out_h: usize,
    ) -> Result<Vec<u8>> {
        if rgb.len() < w * h * 3 {
            bail!(
                "буфер изображения меньше ожидаемого ({}, нужно {})",
                rgb.len(),
                w * h * 3
            );
        }
        if out_w == 0 || out_h == 0 || w == 0 || h == 0 {
            bail!("нулевой размер изображения");
        }
        let scale = self.scale as usize;
        let t = self.tile as usize;
        let o = self.overlap as usize;
        let s = t - 2 * o;
        let nx = w.div_ceil(s);
        let ny = h.div_ceil(s);
        let th = t * scale;
        let tw = th;
        let plane_tile = t * t;
        let plane_out = th * tw;

        let mut out = vec![0u8; out_w * out_h * 3];
        let mut input = vec![0f32; 3 * plane_tile];

        for ky in 0..ny {
            for kx in 0..nx {
                let px0 = kx * s;
                let py0 = ky * s;

                // Заполняем тайл T×T (RGB → NCHW f32 [0,1]) с повтором крайних пикселей.
                for ty in 0..t {
                    let yy = (py0 + ty) as isize - o as isize;
                    let yy = yy.clamp(0, h as isize - 1) as usize;
                    let src_row = &rgb[yy * w * 3..(yy + 1) * w * 3];
                    let row_off = ty * t;
                    for tx in 0..t {
                        let xx = (px0 + tx) as isize - o as isize;
                        let xx = xx.clamp(0, w as isize - 1) as usize;
                        let p = &src_row[xx * 3..xx * 3 + 3];
                        let idx = row_off + tx;
                        input[idx] = p[0] as f32 * (1.0 / 255.0);
                        input[plane_tile + idx] = p[1] as f32 * (1.0 / 255.0);
                        input[2 * plane_tile + idx] = p[2] as f32 * (1.0 / 255.0);
                    }
                }

                let shape = vec![1i64, 3, t as i64, t as i64];
                let outputs = if self.fp16 {
                    let input_f16: Vec<f16> = input.iter().map(|&v| f16::from_f32(v)).collect();
                    let tensor = Tensor::from_array((shape, input_f16))
                        .context("создание входного тензора (f16)")?;
                    self.session
                        .run(ort::inputs!["input" => tensor])
                        .with_context(|| format!("инференс модели {}", self.model_file))?
                } else {
                    let tensor = Tensor::from_array((shape, input.clone()))
                        .context("создание входного тензора")?;
                    self.session
                        .run(ort::inputs!["input" => tensor])
                        .with_context(|| format!("инференс модели {}", self.model_file))?
                };

                let converted: Vec<f32>;
                let data: &[f32] = if self.fp16 {
                    let (_shape, d) = outputs[0]
                        .try_extract_tensor::<f16>()
                        .context("чтение выходного тензора (f16)")?;
                    converted = d.iter().map(|v| v.to_f32()).collect();
                    &converted
                } else {
                    let (_shape, d) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .context("чтение выходного тензора")?;
                    d
                };
                if data.len() != 3 * plane_out {
                    bail!(
                        "неожиданный размер выхода модели: {} (ожидалось 3×{}×{}={})",
                        data.len(),
                        th,
                        tw,
                        3 * plane_out
                    );
                }

                // Переносим валидное «ядро» тайла (без перекрытия) в итоговое изображение.
                let core = s * scale;
                let src_off = o * scale;
                let dst_x = kx * s * scale;
                let dst_y = ky * s * scale;
                if dst_x >= out_w || dst_y >= out_h {
                    continue;
                }
                let copy_w = core.min(out_w - dst_x);
                let copy_h = core.min(out_h - dst_y);
                copy_core(
                    &mut out,
                    out_w,
                    dst_x,
                    dst_y,
                    copy_w,
                    copy_h,
                    src_off,
                    src_off,
                    tw,
                    plane_out,
                    data,
                );
            }
        }

        Ok(out)
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[allow(clippy::too_many_arguments)]
fn copy_core(
    out: &mut [u8],
    out_w: usize,
    dst_x: usize,
    dst_y: usize,
    copy_w: usize,
    copy_h: usize,
    src_x0: usize,
    src_y0: usize,
    tile_w: usize,
    plane_out: usize,
    data: &[f32],
) {
    for oy in 0..copy_h {
        let sy = src_y0 + oy;
        let dst_start = ((dst_y + oy) * out_w + dst_x) * 3;
        let dst_row = &mut out[dst_start..dst_start + copy_w * 3];
        for ox in 0..copy_w {
            let sx = src_x0 + ox;
            let idx = sy * tile_w + sx;
            dst_row[ox * 3] = to_u8(data[idx]);
            dst_row[ox * 3 + 1] = to_u8(data[plane_out + idx]);
            dst_row[ox * 3 + 2] = to_u8(data[2 * plane_out + idx]);
        }
    }
}

/// Кэш загруженных моделей в рамках одного запуска обработки.
pub struct ModelCache {
    pub use_gpu: bool,
    pub tile: u32,
    loaded: HashMap<String, Upscaler>,
}

impl ModelCache {
    pub fn new(use_gpu: bool, tile: u32) -> Self {
        Self {
            use_gpu,
            tile,
            loaded: HashMap::new(),
        }
    }

    /// Возвращает загруженный апскейлер, при необходимости скачивает и грузит модель.
    pub fn get(
        &mut self,
        model_file: &str,
        on_download: &mut dyn FnMut(&str, u64, Option<u64>),
    ) -> Result<&mut Upscaler> {
        if !self.loaded.contains_key(model_file) {
            let entry = manifest_entry(model_file)
                .ok_or_else(|| anyhow!("модель {model_file} не описана в манифесте"))?;
            let scale = entry.scale.max(1);
            ensure_model(model_file, &mut |done, total| {
                on_download(model_file, done, total)
            })?;
            let up = Upscaler::load(model_file, scale, self.tile, self.use_gpu)?;
            log::info!(
                "Модель {} загружена: устройство {}, масштаб ×{}, тайл {}, {}",
                model_file,
                up.device.label(),
                up.scale,
                up.tile,
                if up.fp16 { "fp16" } else { "fp32" }
            );
            self.loaded.insert(model_file.to_string(), up);
        }
        Ok(self
            .loaded
            .get_mut(model_file)
            .expect("модель только что загружена"))
    }
}
