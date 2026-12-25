//! Обработка фотографий: апскейл/реставрация, сохранение формата и метаданных.

use crate::config::{
    MODEL_ANIME6B, MODEL_X2PLUS, MODEL_X4PLUS, PhotoProfile, manga_entry_for_height,
};
use crate::inference::ModelCache;
use crate::pipeline::RunControl;
use anyhow::{Context, Result, anyhow, bail};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{DynamicImage, ExtendedColorType, GrayImage, ImageEncoder, ImageFormat, RgbImage};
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
            // anime_6B умеет только ×4; для ×2 уменьшаем в линейном свете.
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
    process_photo_controlled(
        input,
        out_file,
        opts,
        cache,
        &RunControl::new(),
        on_download,
        progress,
    )
}

pub(crate) fn process_photo_controlled(
    input: &Path,
    out_file: &Path,
    opts: &PhotoOptions,
    cache: &mut ModelCache,
    ctrl: &RunControl,
    on_download: &mut dyn FnMut(&str, u64, Option<u64>),
    progress: &mut dyn FnMut(f32, &str),
) -> Result<PhotoOutcome> {
    progress(0.01, "Чтение файла");
    ctrl.checkpoint()?;
    let src_bytes = fs::read(input).with_context(|| format!("чтение {}", input.display()))?;
    let format = image::guess_format(&src_bytes)
        .with_context(|| format!("не удалось определить формат {}", input.display()))?;
    ensure_supported_format(format)?;

    progress(0.04, "Декодирование");
    ctrl.checkpoint()?;
    let decoded = image::load_from_memory_with_format(&src_bytes, format)
        .with_context(|| format!("декодирование {}", input.display()))?;
    let (mut rgb, alpha) = split_alpha(decoded);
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

    let requested = opts.scale;
    if !matches!(requested, 2 | 4) {
        bail!("масштаб фото должен быть ×2 или ×4");
    }
    let (model_file, model_scale, downscale) = select_model(opts.profile, requested, h)?;
    let dst_w = w.checked_mul(requested).context("слишком большая ширина")?;
    let dst_h = h.checked_mul(requested).context("слишком большая высота")?;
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
    ctrl.checkpoint()?;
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
        let half = downscale && up_w == dst_w * 2 && up_h == dst_h * 2;
        let mut upscaled = Vec::new();
        let mut last_percent = 0;
        up.upscale_into(
            rgb.as_raw(),
            (w as usize, h as usize),
            (up_w as usize, up_h as usize),
            half,
            &mut upscaled,
            &mut |done, total| {
                let percent = done * 100 / total;
                if percent > last_percent {
                    last_percent = percent;
                    progress(
                        0.12 + 0.8 * done as f32 / total as f32,
                        &format!("Обработано тайлов: {done} из {total}"),
                    );
                }
                ctrl.checkpoint()?;
                Ok(())
            },
        )
        .context("апскейл изображения")?;
        drop(rgb);
        let device = up.device.label().to_string();

        progress(0.92, "Сохранение");
        ctrl.checkpoint()?;
        let final_rgb: Vec<u8> = if downscale && !half {
            let big = RgbImage::from_raw(up_w, up_h, upscaled)
                .ok_or_else(|| anyhow!("ошибка сборки изображения после апскейла"))?;
            let small =
                image::imageops::resize(&big, dst_w, dst_h, image::imageops::FilterType::Lanczos3);
            small.into_raw()
        } else {
            upscaled
        };

        let encoded = encode_image(final_rgb, alpha, dst_w, dst_h, format)?;
        let encoded = if format == ImageFormat::Jpeg {
            preserve_jpeg_metadata(&src_bytes, encoded)
        } else {
            encoded
        };

        ctrl.checkpoint()?;
        if let Some(parent) = out_file.parent() {
            fs::create_dir_all(parent).with_context(|| format!("создание {}", parent.display()))?;
        }
        let tmp = out_file.with_extension(format!(
            "{}.part",
            out_file
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("img")
        ));
        crate::resources::check_space(out_file, encoded.len() as u64)?;
        let result = (|| -> Result<()> {
            fs::write(&tmp, &encoded).with_context(|| format!("запись {}", tmp.display()))?;
            ctrl.checkpoint()?;
            fs::rename(&tmp, out_file)
                .with_context(|| format!("переименование в {}", out_file.display()))
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result?;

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

fn split_alpha(decoded: DynamicImage) -> (RgbImage, Option<GrayImage>) {
    if !decoded.color().has_alpha() {
        return (decoded.into_rgb8(), None);
    }
    let rgba = decoded.into_rgba8();
    let alpha = GrayImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        image::Luma([rgba.get_pixel(x, y)[3]])
    });
    (DynamicImage::ImageRgba8(rgba).into_rgb8(), Some(alpha))
}

fn encode_image(
    mut pixels: Vec<u8>,
    alpha: Option<GrayImage>,
    w: u32,
    h: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    let mut buf: Vec<u8> = Vec::new();
    let color = if let Some(alpha) = alpha {
        // Маска не проходит через нейросеть. Линейная интерполяция без ореолов.
        let mask = image::imageops::resize(&alpha, w, h, image::imageops::FilterType::Triangle);
        let mask = mask.into_raw();
        anyhow::ensure!(
            pixels.len() == mask.len() * 3,
            "размер маски не совпадает с RGB"
        );
        pixels.resize(mask.len() * 4, 0);
        // Идём с конца, чтобы переиспользовать буфер RGB.
        for (i, a) in mask.into_iter().enumerate().rev() {
            pixels.copy_within(i * 3..i * 3 + 3, i * 4);
            pixels[i * 4 + 3] = a;
        }
        ExtendedColorType::Rgba8
    } else {
        ExtendedColorType::Rgb8
    };
    let rgb = pixels.as_slice();
    match format {
        ImageFormat::Jpeg => {
            let enc = JpegEncoder::new_with_quality(&mut buf, 93);
            enc.write_image(rgb, w, h, color)
                .context("кодирование JPEG")?;
        }
        ImageFormat::Png => {
            let enc = PngEncoder::new(&mut buf);
            enc.write_image(rgb, w, h, color)
                .context("кодирование PNG")?;
        }
        ImageFormat::WebP => {
            // В `image` 0.25 WebP-энкодер только lossless — зато без потерь качества.
            let enc = WebPEncoder::new_lossless(&mut buf);
            enc.write_image(rgb, w, h, color)
                .context("кодирование WebP")?;
        }
        ImageFormat::Bmp => {
            image::codecs::bmp::BmpEncoder::new(&mut buf)
                .write_image(rgb, w, h, color)
                .context("кодирование BMP")?;
        }
        ImageFormat::Tiff => {
            let mut cur = Cursor::new(Vec::new());
            let enc = TiffEncoder::new(&mut cur);
            enc.write_image(rgb, w, h, color)
                .context("кодирование TIFF")?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_survives_resize_and_encoding() {
        let mut src = image::RgbaImage::new(3, 1);
        src.put_pixel(1, 0, image::Rgba([1, 2, 3, 128]));
        src.put_pixel(2, 0, image::Rgba([4, 5, 6, 255]));
        let (rgb, alpha) = split_alpha(DynamicImage::ImageRgba8(src));
        assert_eq!(rgb.get_pixel(1, 0).0, [1, 2, 3]);
        for format in [
            ImageFormat::Png,
            ImageFormat::WebP,
            ImageFormat::Tiff,
            ImageFormat::Bmp,
        ] {
            let data = encode_image([5, 6, 7].repeat(12), alpha.clone(), 6, 2, format).unwrap();
            let out = image::load_from_memory(&data).unwrap().into_rgba8();
            assert_eq!(out.get_pixel(0, 0)[3], 0, "{format:?}");
            assert_eq!(out.get_pixel(5, 1).0, [5, 6, 7, 255]);
            assert!((1..128).contains(&out.get_pixel(2, 0)[3]));
        }
    }

    #[test]
    fn rgb_stays_rgb() {
        let (rgb, alpha) = split_alpha(DynamicImage::new_rgb8(2, 1));
        assert!(alpha.is_none());
        let data = encode_image(rgb.into_raw(), alpha, 2, 1, ImageFormat::Png).unwrap();
        assert!(!image::load_from_memory(&data).unwrap().color().has_alpha());
    }
}
