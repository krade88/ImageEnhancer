//! Уменьшение изображения в линейном свете.
//!
//! При даунскейле результата ×4 до ×2 (профили «Графика»/«Манга» и аниме-видео)
//! усреднение в sRGB (как делает обычный Lanczos/box) искажает тон и подчёркивает
//! муар на растровых точках скринтона. Пересчёт sRGB → линейный свет → усреднение
//! 2×2 → sRGB даёт физически корректную среднюю яркость и более чистый растр.

use std::sync::OnceLock;

fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *v = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    })
}

fn linear_to_srgb_lut() -> &'static [u8; 65536] {
    static LUT: OnceLock<[u8; 65536]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u8; 65536];
        for (i, v) in t.iter_mut().enumerate() {
            let l = i as f32 / 65535.0;
            let c = if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            *v = (c * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        t
    })
}

#[inline]
fn to_srgb8(linear: f32, lut: &[u8; 65536]) -> u8 {
    let idx = (linear.clamp(0.0, 1.0) * 65535.0 + 0.5) as usize;
    lut[idx.min(65535)]
}

/// Уменьшает RGB8-изображение ровно в 2 раза по каждой оси, усредняя 2×2 пикселя
/// в линейном свете. `w` и `h` должны быть чётными.
pub fn downscale2x_linear(rgb: &[u8], w: u32, h: u32) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let mut out = vec![0; (w / 2) * (h / 2) * 3];
    downscale_region(rgb, w, h, &mut out, w / 2);
    out
}

pub(crate) fn downscale_region(rgb: &[u8], w: usize, h: usize, out: &mut [u8], stride: usize) {
    debug_assert!(w.is_multiple_of(2) && h.is_multiple_of(2));
    let ow = w / 2;
    let oh = h / 2;
    let s = srgb_to_linear_lut();
    let l = linear_to_srgb_lut();

    for y in 0..oh {
        let row0 = &rgb[(2 * y) * w * 3..(2 * y + 1) * w * 3];
        let row1 = &rgb[(2 * y + 1) * w * 3..(2 * y + 2) * w * 3];
        let out_row = &mut out[y * stride * 3..(y * stride + ow) * 3];
        for x in 0..ow {
            let a = 2 * x * 3;
            let b = a + 3;
            for c in 0..3 {
                let v = (s[row0[a + c] as usize]
                    + s[row0[b + c] as usize]
                    + s[row1[a + c] as usize]
                    + s[row1[b + c] as usize])
                    * 0.25;
                out_row[x * 3 + c] = to_srgb8(v, l);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_tiles_match_full_resize() {
        let rgb: Vec<u8> = (0..10 * 6 * 3).map(|i| (i * 37) as u8).collect();
        let mut out = vec![0; 5 * 3 * 3];
        for (x, width) in [(0, 6), (6, 4)] {
            let tile: Vec<u8> = rgb
                .as_chunks::<30>()
                .0
                .iter()
                .flat_map(|row| row[x * 3..(x + width) * 3].iter().copied())
                .collect();
            downscale_region(&tile, width, 6, &mut out[x / 2 * 3..], 5);
        }
        assert_eq!(out, downscale2x_linear(&rgb, 10, 6));
    }

    #[test]
    fn checkerboard_averages_in_linear_light() {
        // 2×2: два белых и два чёрных пикселя. В sRGB среднее было бы 128,
        // в линейном свете — 0.5 → sRGB ≈ 188.
        let img = [255u8, 255, 255, 0, 0, 0, 0, 0, 0, 255, 255, 255];
        let out = downscale2x_linear(&img, 2, 2);
        assert_eq!(out.len(), 3);
        assert!((186..=190).contains(&out[0]), "got {}", out[0]);
        assert_eq!(out[0], out[1]);
        assert_eq!(out[1], out[2]);
    }

    #[test]
    fn flat_colors_are_preserved() {
        for v in [0u8, 1, 64, 128, 200, 254, 255] {
            let img = [v; 4 * 3 * 4]; // 4×4 одного цвета
            let out = downscale2x_linear(&img, 4, 4);
            assert!(
                (out[0] as i32 - v as i32).abs() <= 1,
                "v={v} got {}",
                out[0]
            );
        }
    }

    #[test]
    fn output_dimensions_and_edges() {
        // 4×2: левая половина белая, правая чёрная → 2×1: белый, чёрный
        let row = [255u8, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0];
        let img: Vec<u8> = row.iter().chain(row.iter()).copied().collect();
        let out = downscale2x_linear(&img, 4, 2);
        assert_eq!(out.len(), 2 * 3);
        assert_eq!(&out[0..3], &[255, 255, 255]);
        assert_eq!(&out[3..6], &[0, 0, 0]);
    }
}
