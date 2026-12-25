//! Инференс ONNX-моделей через ONNX Runtime (`ort`): DirectML (GPU) с откатом на CPU.
//! Реализует тайловый апскейл RGB-изображений моделями Real-ESRGAN и MangaJaNai.
//!
//! onnxruntime.dll (DirectML-сборка) загружается динамически (`load-dynamic`) и ищется
//! рядом с exe; сюда же кладётся DirectML.dll.
//!
//! Важно: DirectML перекомпилирует граф под каждую новую форму входа, поэтому все тайлы
//! имеют фиксированный размер T×T (края добираются повтором крайних пикселей) — это
//! заметно быстрее варианта с тайлами переменного размера.

use crate::config::{MODEL_X2PLUS, manifest_entry};
use crate::models::ensure_model;
use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::TensorRef;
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
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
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
        // Cargo также размещает тесты в <профиль>/build/image_enhancer/<hash>/out.
        if dir.ends_with("out")
            && let Some(package) = dir.ancestors().nth(2)
            && package.ends_with("build/image_enhancer")
            && let Some(profile) = package.ancestors().nth(2)
        {
            let dll = profile.join("onnxruntime.dll");
            if dll.is_file() {
                return Some(dll);
            }
        }
    }
    let p = crate::config::cache_dir()
        .join("runtime")
        .join("onnxruntime.dll");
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

/// Подбирает размер тайла из фиксированного набора так, чтобы минимизировать
/// суммарную площадь обрабатываемых квадратов T×T (с перекрытием 16 px).
/// Даёт 10–25% меньше лишних вычислений на краях для типовых размеров кадра.
pub fn optimal_tile(w: u32, h: u32) -> u32 {
    const CANDIDATES: [u32; 12] = [160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512];
    const OVERLAP: u32 = 16;
    let mut best = (320u32, u64::MAX);
    for t in CANDIDATES {
        let s = (t - 2 * OVERLAP) as u64;
        let nx = (w as u64).div_ceil(s);
        let ny = (h as u64).div_ceil(s);
        let area = nx * ny * (t as u64) * (t as u64);
        if area < best.1 {
            best = (t, area);
        }
    }
    best.0
}

/// Создаёт сессию ONNX Runtime. При `with_override` фиксирует входные размеры
/// `height`/`width` значением `tile` (для DirectML это ускоряет исполнение и
/// компиляцию графа; модели с другими именами измерений создаются без override).
fn try_build_session(
    env: &Environment,
    path: &std::path::Path,
    tile: u32,
    use_dml: bool,
    with_override: bool,
) -> ort::Result<Session> {
    let builder = Session::builder(env)?;
    let builder = if use_dml {
        builder.with_execution_providers([ep::DirectML::default().build().error_on_failure()])?
    } else {
        builder
    };
    let mut builder = if with_override {
        builder
            .with_dimension_override("height", tile as i64)?
            .with_dimension_override("width", tile as i64)?
    } else {
        builder
    };
    builder.commit_from_file(path)
}

/// Один загруженный апскейлер (модель + сессия ONNX Runtime).
pub struct Upscaler {
    session: Option<Session>,
    input16: Vec<f16>,
    input32: Vec<f32>,
    core_rgb: Vec<u8>,
    pub scale: u32,
    pub tile: u32,
    pub overlap: u32,
    pub device: Device,
    pub model_file: String,
    /// Модель принимает/возвращает float16 (например, MangaJaNai).
    pub fp16: bool,
}

fn model_tile(model: &str, tile: u32) -> u32 {
    let tile = tile.clamp(64, 1024);
    // PixelUnshuffle в x2plus требует чётных высоты и ширины.
    if model == MODEL_X2PLUS {
        tile.next_multiple_of(2)
    } else {
        tile
    }
}

fn retry_tile(tile: u32, message: &str) -> Option<u32> {
    let message = message.to_ascii_lowercase();
    let oom = [
        "out of memory",
        "outofmemory",
        "out_of_memory",
        "0x8007000e",
        "8007000e",
        "failed to allocate",
        "not enough memory",
        "bad_alloc",
        "недостаточно памяти",
    ]
    .iter()
    .any(|needle| message.contains(needle));
    (oom && tile > 64).then(|| (tile / 2 / 16 * 16).max(64))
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
        let tile = model_tile(model_file, tile);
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
            let attempt = try_build_session(env, &path, tile, true, true)
                .or_else(|_| try_build_session(env, &path, tile, true, false));
            match attempt {
                Ok(s) => {
                    device = Device::DirectMl;
                    session = Some(s);
                }
                Err(e) => {
                    if let Some(smaller) = retry_tile(tile, &e.to_string()) {
                        log::warn!("Мало памяти DirectML, тайл {tile} -> {smaller}");
                        return Self::load(model_file, scale, smaller, true);
                    }
                    log::warn!(
                        "Не удалось создать GPU-сессию DirectML для {model_file}: {e}. Откат на CPU."
                    );
                }
            }
        }

        let session = match session {
            Some(s) => s,
            None => try_build_session(env, &path, tile, false, true)
                .or_else(|_| try_build_session(env, &path, tile, false, false))
                .with_context(|| format!("загрузка модели {}", path.display()))?,
        };

        Ok(Self {
            session: Some(session),
            input16: Vec::new(),
            input32: Vec::new(),
            core_rgb: Vec::new(),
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
        let mut out = Vec::new();
        self.upscale_into(rgb, (w, h), (out_w, out_h), false, &mut out, &mut |_, _| {
            Ok(())
        })?;
        Ok(out)
    }

    pub(crate) fn upscale_into(
        &mut self,
        rgb: &[u8],
        (w, h): (usize, usize),
        (out_w, out_h): (usize, usize),
        half: bool,
        out: &mut Vec<u8>,
        before_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        loop {
            let Err(error) = self.try_frame(rgb, (w, h), (out_w, out_h), half, out, before_tile)
            else {
                return Ok(());
            };
            let Some(smaller) = retry_tile(self.tile, &format!("{error:#}"))
                .filter(|_| self.device == Device::DirectMl)
            else {
                return Err(error);
            };
            log::warn!(
                "Мало памяти DirectML, повтор кадра с тайлом {} вместо {}",
                smaller,
                self.tile
            );
            self.session.take();
            *self = Self::load(&self.model_file, self.scale, smaller, true)?;
        }
    }

    fn try_frame(
        &mut self,
        rgb: &[u8],
        (w, h): (usize, usize),
        (out_w, out_h): (usize, usize),
        half: bool,
        out: &mut Vec<u8>,
        before_tile: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let session = self.session.as_mut().context("сессия модели выгружена")?;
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

        anyhow::ensure!(
            out_w <= w * scale && out_h <= h * scale,
            "размер превышает выход модели"
        );
        // Границы ядер кратны масштабу модели. Блоки 2×2 не пересекают швы.
        if half {
            anyhow::ensure!(
                (out_w | out_h | scale) & 1 == 0,
                "нечётный размер при уменьшении"
            );
        }
        let divisor = if half { 2 } else { 1 };
        out.resize((out_w / divisor) * (out_h / divisor) * 3, 0);
        let input32 = &mut self.input32;
        let input16 = &mut self.input16;
        if self.fp16 {
            input16.resize(3 * plane_tile, f16::ZERO);
        } else {
            input32.resize(3 * plane_tile, 0.0);
        }

        for ky in 0..ny {
            for kx in 0..nx {
                before_tile(ky * nx + kx, nx * ny)?;
                let px0 = kx * s;
                let py0 = ky * s;

                // Заполняем тайл T×T (RGB → NCHW) с повтором крайних пикселей.
                // Для fp16 — сразу через таблицу u8→f16, без промежуточного fp32.
                if self.fp16 {
                    let lut = u8_to_f16_lut();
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
                            input16[idx] = lut[p[0] as usize];
                            input16[plane_tile + idx] = lut[p[1] as usize];
                            input16[2 * plane_tile + idx] = lut[p[2] as usize];
                        }
                    }
                } else {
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
                            input32[idx] = p[0] as f32 * (1.0 / 255.0);
                            input32[plane_tile + idx] = p[1] as f32 * (1.0 / 255.0);
                            input32[2 * plane_tile + idx] = p[2] as f32 * (1.0 / 255.0);
                        }
                    }
                }

                let shape = [1, 3, t, t];
                let outputs = if self.fp16 {
                    let tensor = TensorRef::from_array_view((shape, input16.as_slice()))
                        .context("создание входного тензора (f16)")?;
                    session
                        .run(ort::inputs!["input" => tensor])
                        .with_context(|| format!("инференс модели {}", self.model_file))?
                } else {
                    let tensor = TensorRef::from_array_view((shape, input32.as_slice()))
                        .context("создание входного тензора")?;
                    session
                        .run(ort::inputs!["input" => tensor])
                        .with_context(|| format!("инференс модели {}", self.model_file))?
                };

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
                let (buffer, stride, x, y) = if half {
                    self.core_rgb.resize(copy_w * copy_h * 3, 0);
                    (&mut self.core_rgb, copy_w, 0, 0)
                } else {
                    (&mut *out, out_w, dst_x, dst_y)
                };
                // Пишем напрямую из fp16/fp32, без промежуточного Vec<f32> на весь тайл.
                if self.fp16 {
                    let (_shape, d) = outputs[0]
                        .try_extract_tensor::<f16>()
                        .context("чтение выходного тензора (f16)")?;
                    if d.len() != 3 * plane_out {
                        bail!(
                            "неожиданный размер выхода модели: {} (ожидалось 3×{}×{}={})",
                            d.len(),
                            th,
                            tw,
                            3 * plane_out
                        );
                    }
                    copy_core_f16(
                        buffer, stride, x, y, copy_w, copy_h, src_off, src_off, tw, plane_out, d,
                    );
                } else {
                    let (_shape, d) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .context("чтение выходного тензора")?;
                    if d.len() != 3 * plane_out {
                        bail!(
                            "неожиданный размер выхода модели: {} (ожидалось 3×{}×{}={})",
                            d.len(),
                            th,
                            tw,
                            3 * plane_out
                        );
                    }
                    copy_core_f32(
                        buffer, stride, x, y, copy_w, copy_h, src_off, src_off, tw, plane_out, d,
                    );
                }
                if half {
                    let start = (dst_y / 2 * (out_w / 2) + dst_x / 2) * 3;
                    crate::resize::downscale_region(
                        &self.core_rgb,
                        copy_w,
                        copy_h,
                        &mut out[start..],
                        out_w / 2,
                    );
                }
            }
        }

        Ok(())
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Таблица всех 65536 значений f16 → u8 (0..255) для быстрой записи выходных тайлов.
fn f16_to_u8_lut() -> &'static [u8; 65536] {
    static LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = Box::new([0u8; 65536]);
        for (i, v) in t.iter_mut().enumerate() {
            *v = to_u8(f16::from_bits(i as u16).to_f32());
        }
        t
    })
    .as_ref()
}

/// Таблица u8 → f16(v/255) для заполнения входного тайла без промежуточного fp32.
fn u8_to_f16_lut() -> &'static [f16; 256] {
    static LUT: OnceLock<[f16; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [f16::ZERO; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = f16::from_f32(i as f32 / 255.0);
        }
        t
    })
}

#[allow(clippy::too_many_arguments)]
fn copy_core_f32(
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

#[allow(clippy::too_many_arguments)]
fn copy_core_f16(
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
    data: &[f16],
) {
    let lut = f16_to_u8_lut();
    for oy in 0..copy_h {
        let sy = src_y0 + oy;
        let dst_start = ((dst_y + oy) * out_w + dst_x) * 3;
        let dst_row = &mut out[dst_start..dst_start + copy_w * 3];
        for ox in 0..copy_w {
            let sx = src_x0 + ox;
            let idx = sy * tile_w + sx;
            dst_row[ox * 3] = lut[data[idx].to_bits() as usize];
            dst_row[ox * 3 + 1] = lut[data[plane_out + idx].to_bits() as usize];
            dst_row[ox * 3 + 2] = lut[data[2 * plane_out + idx].to_bits() as usize];
        }
    }
}

/// Сколько сессий (модель+тайл) держать в памяти одновременно.
/// Ограничение защищает VRAM при пакетной обработке разноразмерных файлов.
const MAX_CACHED_SESSIONS: usize = 2;

/// Кэш загруженных сессий (ключ — модель + размер тайла) в рамках одного запуска.
pub struct ModelCache {
    pub use_gpu: bool,
    loaded: HashMap<(String, u32), Upscaler>,
    order: Vec<(String, u32)>,
}

impl ModelCache {
    pub fn new(use_gpu: bool) -> Self {
        Self {
            use_gpu,
            loaded: HashMap::new(),
            order: Vec::new(),
        }
    }

    /// Возвращает загруженный апскейлер для (модель, тайл), при необходимости
    /// скачивает и грузит модель. Старые сессии вытесняются по LRU.
    pub fn get(
        &mut self,
        model_file: &str,
        tile: u32,
        on_download: &mut dyn FnMut(&str, u64, Option<u64>),
    ) -> Result<&mut Upscaler> {
        let tile = model_tile(model_file, tile);
        let key = (model_file.to_string(), tile);
        if self.loaded.get(&key).is_some_and(|up| up.session.is_none()) {
            self.loaded.remove(&key);
            self.order.retain(|k| k != &key);
        }
        if let Some(pos) = self.order.iter().position(|k| k == &key) {
            let k = self.order.remove(pos);
            self.order.push(k);
        } else {
            let entry = manifest_entry(model_file)
                .ok_or_else(|| anyhow!("модель {model_file} не описана в манифесте"))?;
            let scale = entry.scale.max(1);
            ensure_model(model_file, &mut |done, total| {
                on_download(model_file, done, total)
            })?;
            // Освобождаем VRAM до создания новой сессии.
            while self.order.len() >= MAX_CACHED_SESSIONS {
                let old = self.order.remove(0);
                self.loaded.remove(&old);
            }
            let up = Upscaler::load(model_file, scale, tile, self.use_gpu)?;
            log::info!(
                "Модель {} загружена: устройство {}, масштаб ×{}, тайл {}, {}",
                model_file,
                up.device.label(),
                up.scale,
                up.tile,
                if up.fp16 { "fp16" } else { "fp32" }
            );
            self.loaded.insert(key.clone(), up);
            self.order.push(key.clone());
        }
        Ok(self
            .loaded
            .get_mut(&key)
            .expect("модель только что загружена"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_alignment_depends_on_model() {
        assert_eq!(model_tile(MODEL_X2PLUS, 127), 128);
        assert_eq!(model_tile(MODEL_X2PLUS, 1023), 1024);
        assert_eq!(model_tile(MODEL_X2PLUS, 1025), 1024);
        assert_eq!(model_tile(MODEL_X2PLUS, 1), 64);
        assert_eq!(model_tile(crate::config::MODEL_X4PLUS, 127), 127);
    }

    #[test]
    fn gpu_oom_reduces_tile_but_not_unrelated_errors() {
        assert_eq!(retry_tile(512, "DML: 0x8007000E"), Some(256));
        assert_eq!(retry_tile(96, "Failed to allocate memory"), Some(64));
        assert_eq!(retry_tile(64, "out of memory"), None);
        assert_eq!(retry_tile(256, "invalid dimensions"), None);
    }

    fn area(w: u32, h: u32, t: u32) -> u64 {
        let s = (t - 32) as u64;
        (w as u64).div_ceil(s) * (h as u64).div_ceil(s) * (t as u64) * (t as u64)
    }

    #[test]
    fn optimal_tile_minimizes_padded_area() {
        for (w, h) in [
            (836, 1200),
            (764, 1200),
            (1920, 1080),
            (640, 480),
            (1280, 720),
            (320, 240),
        ] {
            let t = optimal_tile(w, h);
            assert!((160..=512).contains(&t) && t.is_multiple_of(32), "tile {t}");
            let a = area(w, h, t);
            let a320 = area(w, h, 320);
            assert!(a <= a320, "{w}x{h}: tile {t} area {a} > 320 area {a320}");
        }
        assert_eq!(optimal_tile(836, 1200), 480);
        assert_eq!(optimal_tile(764, 1200), 448);
        assert_eq!(optimal_tile(1920, 1080), 416);
        assert_eq!(optimal_tile(640, 480), 192);
        assert_eq!(optimal_tile(320, 240), 352);
    }

    #[test]
    fn f16_luts_are_consistent() {
        let l = f16_to_u8_lut();
        assert_eq!(l[f16::from_f32(1.0).to_bits() as usize], 255);
        assert_eq!(l[f16::from_f32(0.0).to_bits() as usize], 0);
        assert_eq!(l[f16::from_f32(0.5).to_bits() as usize], 128);
        let li = u8_to_f16_lut();
        for v in [0u8, 1, 64, 128, 254, 255] {
            let diff = (li[v as usize].to_f32() - v as f32 / 255.0).abs();
            assert!(diff < 1e-3, "v={v} diff={diff}");
        }
    }
}
