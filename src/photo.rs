//! Обработка фотографий: апскейл/реставрация, сохранение формата и метаданных.

use crate::config::{
    manga_entry_for_height, PhotoProfile, MODEL_ANIME6B, MODEL_X2PLUS, MODEL_X4PLUS,
};
use crate::inference::ModelCache;
use anyhow::{anyhow, bail, Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ColorType, DynamicImage, ExtendedColorType, ImageEncoder, ImageFormat, RgbImage};
use std::fs;
use std::io::Cursor;
use std::path::Path;

/// Максимум пикселей у результата (защита от нехватки памяти).
const MAX_OUTPUT_PIXELS: u64 = 260_000_000;

pub struct PhotoOptions {
    pub profile: PhotoProfile,
    pub scale: u32,
    pub tile: u32,
    pub use_gpu: bool,
}

impl PhotoOptions {
    pub fn from_settings(s: &crate::config::Settings) -> Self {
        Self {
            profile: s.photo_profile,
            scale: s.photo_scale.max(2),
            tile: s.tile,
            use_gpu: !s.force_cpu,
        }
    }
}

pub struct PhotoOutcome {
    pub output: std::path::PathBuf,
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub model: String,
    pub device: String,
}

/// Профиль → (файл модели, коэффициент модели, нужен ли даунскейл до requested_scale).
fn select_model(
    profile: PhotoProfile,
    requested_scale: u32,
    height: u32,
) -> Result<(String, u32, bool)> {
    match profile {
        PhotoProfile::Photo => {
            if requested_scale >= 4 {
                Ok((MODEL_X4PLUS.to_string(), 4, false))
            } else {
                Ok((MODEL_X2PLUS.to_string(), 2, false))
            }
        }
        PhotoProfile::Graphics => {
            // anime_6B умеет только ×4; для ×2 делаем ×4 и уменьшаем в 2 раза Lanczos.
            Ok((MODEL_ANIME6B.to_string(), 4, requested_scale < 4))
        }
        PhotoProfile::Manga => {
            // MangaJaNai: модель выбирается по высоте страницы (1200…2048 px),
            // чтобы частота растровых точек соответствовала оригиналу.
            let entry = manga_entry_for_height(height)
                .ok_or_else(|| anyhow!("в манифесте нет моделей MangaJaNai"))?;
            let model_scale = entry.scale.max(1);
            Ok((
                entry.file.clone(),
                model_scale,
                requested_scale < model_scale,
            ))
        }
    }
}

pub fn process_photo(
    input: &Path,
    out_file: &Path,
    opts: &PhotoOptions,
    cache: &mut ModelCache,
    on_download: &mut dyn FnMut(&str, u64, Option<u64>),
    progress: &mut dyn FnMut(f32, &str),
) -> Result<PhotoOutcome> {
    progress(0.01, "Чтение файла");
    let src_bytes = fs::read(input).with_context(|| format!("чтение {}", input.display()))?;
    let format = image::guess_format(&src_bytes)
        .with_context(|| format!("не удалось определить формат {}", input.display()))?;
    ensure_supported_format(format)?;

    progress(0.04, "Декодирование");
    let decoded = image::load_from_memory_with_format(&src_bytes, format)
        .with_context(|| format!("декодирование {}", input.display()))?;
    let mut rgb: RgbImage = decoded.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    if w == 0 || h == 0 {
        bail!("пустое изображение");
    }

    // MangaJaNai работает с чёрно-белыми страницами: переводим в градации серого (R=G=B).
    if opts.profile == PhotoProfile::Manga {
        let gray = image::imageops::grayscale(&rgb);
        rgb = RgbImage::from_fn(w, h, |x, y| {
            let g = gray.get_pixel(x, y).0[0];
            image::Rgb([g, g, g])
        });
    }

    let requested = opts.scale.clamp(2, 4);
    let (model_file, model_scale, downscale) = select_model(opts.profile, requested, h)?;
    let dst_w = w * requested;
    let dst_h = h * requested;
    let pixels = dst_w as u64 * dst_h as u64;
    if pixels > MAX_OUTPUT_PIXELS {
        bail!(
            "результат {}×{} ({} Мп) слишком большой; выберите масштаб ×2",
            dst_w,
            dst_h,
            pixels / 1_000_000
        );
    }

    // Тайл: 0 — автоподбор под размер кадра (минимум лишних вычислений на краях).
    let tile = if opts.tile == 0 {
        crate::inference::optimal_tile(w, h)
    } else {
        opts.tile.clamp(64, 1024)
    };

    progress(0.08, "Подготовка модели");
    let download_detail = |done: u64, total: Option<u64>| -> String {
        match total {
            Some(t) if t > 0 => format!(
                "Загрузка модели {:.0}% ({} из {} МБ)",
                done as f64 * 100.0 / t as f64,
                done / 1_048_576,
                t / 1_048_576
            ),
            _ => format!("Загрузка модели ({:.1} МБ)", done as f64 / 1_048_576.0),
        }
    };
    let mut dl_detail = String::new();
    {
        let up = cache.get(&model_file, tile, &mut |file, done, total| {
            dl_detail = download_detail(done, total);
            on_download(file, done, total);
        })?;
        // Если модель грузилась долго, сообщим об этом.
        if !dl_detail.is_empty() {
            progress(0.10, &dl_detail);
        }
        progress(0.12, "Апскейл: обработка тайлов");
        let up_w = w * model_scale;
        let up_h = h * model_scale;
        let upscaled = up
            .upscale_rgb(rgb.as_raw(), w as usize, h as usize, up_w as usize, up_h as usize)
            .context("апскейл изображения")?;
        let device = up.device.label().to_string();

        progress(0.92, "Сохранение");
        let final_rgb: Vec<u8> = if downscale {
            if up_w == dst_w * 2 && up_h == dst_h * 2 {
                // Турбо-путь ×4→×2: усреднение 2×2 в линейном свете (скринтон без муара).
                crate::resize::downscale2x_linear(&upscaled, up_w, up_h)
            } else {
                let big = RgbImage::from_raw(up_w, up_h, upscaled)
                    .ok_or_else(|| anyhow!("ошибка сборки изображения после апскейла"))?;
                let small =
                    image::imageops::resize(&big, dst_w, dst_h, image::imageops::FilterType::Lanczos3);
                small.into_raw()
            }
        } else {
            upscaled
        };

        let encoded = encode_image(&final_rgb, dst_w, dst_h, format)?;
        let encoded = if format == ImageFormat::Jpeg {
            preserve_jpeg_metadata(&src_bytes, encoded)
        } else {
            encoded
        };

        if let Some(parent) = out_file.parent() {
            fs::create_dir_all(parent).with_context(|| format!("создание {}", parent.display()))?;
        }
        let tmp = out_file.with_extension(format!(
            "{}.part",
            out_file.extension().and_then(|e| e.to_str()).unwrap_or("img")
        ));
        fs::write(&tmp, &encoded).with_context(|| format!("запись {}", tmp.display()))?;
        fs::rename(&tmp, out_file).with_context(|| format!("переименование в {}", out_file.display()))?;

        progress(1.0, "Готово");
        Ok(PhotoOutcome {
            output: out_file.to_path_buf(),
            src_w: w,
            src_h: h,
            dst_w,
            dst_h,
            model: model_file,
            device,
        })
    }
}

fn ensure_supported_format(format: ImageFormat) -> Result<()> {
    match format {
        ImageFormat::Jpeg
        | ImageFormat::Png
        | ImageFormat::WebP
        | ImageFormat::Bmp
        | ImageFormat::Tiff => Ok(()),
        other => bail!("формат {other:?} не поддерживается для фото"),
    }
}

fn encode_image(rgb: &[u8], w: u32, h: u32, format: ImageFormat) -> Result<Vec<u8>> {
    let mut buf: Vec<u8> = Vec::new();
    let color = ExtendedColorType::Rgb8;
    match format {
        ImageFormat::Jpeg => {
            let enc = JpegEncoder::new_with_quality(&mut buf, 93);
            enc.write_image(rgb, w, h, color)
                .context("кодирование JPEG")?;
        }
        ImageFormat::Png => {
            let enc = PngEncoder::new(&mut buf);
            enc.write_image(rgb, w, h, color).context("кодирование PNG")?;
        }
        ImageFormat::WebP => {
            // В `image` 0.25 WebP-энкодер только lossless — зато без потерь качества.
            let enc = WebPEncoder::new_lossless(&mut buf);
            enc.write_image(rgb, w, h, color).context("кодирование WebP")?;
        }
        ImageFormat::Bmp => {
            let img = RgbImage::from_raw(w, h, rgb.to_vec())
                .ok_or_else(|| anyhow!("ошибка сборки BMP"))?;
            DynamicImage::ImageRgb8(img)
                .write_to(&mut Cursor::new(&mut buf), ImageFormat::Bmp)
                .context("кодирование BMP")?;
        }
        ImageFormat::Tiff => {
            let mut cur = Cursor::new(Vec::new());
            let enc = TiffEncoder::new(&mut cur);
            enc.write_image(rgb, w, h, color).context("кодирование TIFF")?;
            buf = cur.into_inner();
        }
        other => bail!("формат {other:?} не поддерживается для сохранения"),
    }
    Ok(buf)
}

/// Переносит EXIF и ICC-профиль из исходного JPEG в обработанный.
fn preserve_jpeg_metadata(src: &[u8], out: Vec<u8>) -> Vec<u8> {
    use img_parts::jpeg::Jpeg;
    use img_parts::{ImageEXIF, ImageICC};

    let Ok(src_jpeg) = Jpeg::from_bytes(src.to_vec().into()) else {
        return out;
    };
    let exif = src_jpeg.exif();
    let icc = src_jpeg.icc_profile();
    if exif.is_none() && icc.is_none() {
        return out;
    }
    let Ok(mut dst_jpeg) = Jpeg::from_bytes(out.clone().into()) else {
        return out;
    };
    if let Some(exif) = exif {
        dst_jpeg.set_exif(Some(exif));
    }
    if let Some(icc) = icc {
        dst_jpeg.set_icc_profile(Some(icc));
    }
    let mut buf = Vec::new();
    if dst_jpeg.encoder().write_to(&mut buf).is_ok() {
        buf
    } else {
        out
    }
}

// Подавляем предупреждение о неиспользуемом импорте при сборке под Windows.
#[allow(dead_code)]
fn _color_type_marker(_: ColorType) {}
