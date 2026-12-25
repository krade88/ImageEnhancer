//! Настройки приложения, пути и описание моделей.

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::OnceLock;

pub const APP_NAME: &str = "ImageEnhancer";
/// Базовый URL моделей в GitHub Releases (проект krade88/ImageEnhancer).
pub const MODEL_RELEASE_BASE: &str =
    "https://github.com/krade88/ImageEnhancer/releases/download/models-v1";

pub const MODEL_X2PLUS: &str = "realesrgan_x2plus.onnx";
pub const MODEL_X4PLUS: &str = "realesrgan_x4plus.onnx";
pub const MODEL_ANIME6B: &str = "realesrgan_x4plus_anime_6b.onnx";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PhotoProfile {
    /// Обычные фотографии: Real-ESRGAN x2plus / x4plus.
    Photo,
    /// Скриншоты, текст, графика, иллюстрации: Real-ESRGAN anime_6B (×4).
    Graphics,
    /// Чёрно-белая манга: MangaJaNai 4x (восстанавливает скринтон, чистит линии/текст).
    Manga,
}

impl PhotoProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Photo => "Фото (реалистичные снимки)",
            Self::Graphics => "Графика, текст, скриншоты",
            Self::Manga => "Манга (ч/б, скринтон)",
        }
    }
    pub fn all() -> [Self; 3] {
        [Self::Photo, Self::Graphics, Self::Manga]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum VideoProfile {
    /// DVD-рипы 480p и т.п.: IVTC/деинтерлейс + лёгкий denoise + animevideov3.
    AnimeOld,
    /// Аниме 720–1080p: апскейл ×2 моделью animevideov3.
    AnimeHd,
    /// Живое кино 720–1080p: апскейл ×2 моделью x2plus.
    LiveAction,
}

impl VideoProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::AnimeOld => "Старое аниме (480p, DVD/рипы)",
            Self::AnimeHd => "Аниме HD (720–1080p)",
            Self::LiveAction => "Сериал (live-action, 720–1080p)",
        }
    }
    pub fn all() -> [Self; 3] {
        [Self::AnimeOld, Self::AnimeHd, Self::LiveAction]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum VideoQuality {
    Fast,
    Balanced,
    Max,
}

impl VideoQuality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "Быстро",
            Self::Balanced => "Баланс",
            Self::Max => "Максимум",
        }
    }
    pub fn preset(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "medium",
            Self::Max => "slow",
        }
    }
    pub fn crf(self) -> u8 {
        match self {
            Self::Fast => 20,
            Self::Balanced => 19,
            Self::Max => 18,
        }
    }
    pub fn all() -> [Self; 3] {
        [Self::Fast, Self::Balanced, Self::Max]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum VideoTarget {
    /// ×2 от исходного разрешения (по умолчанию).
    #[value(name = "x2")]
    X2,
    /// Высота 1080p с сохранением пропорций.
    #[value(name = "1080p")]
    P1080,
    /// Высота 1440p с сохранением пропорций.
    #[value(name = "1440p")]
    P1440,
    /// 4K: высота 2160p с сохранением пропорций (для 480p 4:3 → 2880×2160, 16:9 → 3840×2160).
    #[value(name = "4k")]
    Uhd2160,
}

impl VideoTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::X2 => "×2 от исходника",
            Self::P1080 => "1080p",
            Self::P1440 => "1440p",
            Self::Uhd2160 => "4K (2160p)",
        }
    }
    pub fn all() -> [Self; 4] {
        [Self::X2, Self::P1080, Self::P1440, Self::Uhd2160]
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum AnimeModel {
    #[default]
    Video,
    Detail,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Cleanup {
    #[default]
    Auto,
    Off,
    Light,
    Compressed,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnimeOptions {
    pub model: AnimeModel,
    pub cleanup: Cleanup,
    pub deflicker: u8,
    pub sharpness: u8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub photo_profile: PhotoProfile,
    /// Желаемый масштаб для фото: 2 или 4.
    pub photo_scale: u32,
    pub video_profile: VideoProfile,
    pub anime: AnimeOptions,
    pub video_quality: VideoQuality,
    pub encoder: crate::encoder::Encoder,
    /// Целевое разрешение видео: ×2 или фиксированная высота (1080/1440/2160).
    pub video_target: VideoTarget,
    /// Опциональное восстановление лиц (GFPGAN) — задел на будущее.
    pub face_restore: bool,
    /// Перезаписывать уже существующие результаты (иначе — пропускать).
    pub overwrite: bool,
    /// Принудительно считать на CPU, без GPU.
    pub force_cpu: bool,
    /// Размер тайла для апскейлера (входные пиксели). 0 — автоподбор под размер кадра.
    pub tile: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            photo_profile: PhotoProfile::Photo,
            photo_scale: 2,
            video_profile: VideoProfile::AnimeOld,
            anime: AnimeOptions::default(),
            video_quality: VideoQuality::Balanced,
            encoder: crate::encoder::Encoder::Auto,
            video_target: VideoTarget::X2,
            face_restore: false,
            overwrite: false,
            force_cpu: false,
            tile: 0,
        }
    }
}

impl Settings {
    pub fn path() -> PathBuf {
        cache_dir().join("settings.toml")
    }

    pub fn load() -> Self {
        match std::fs::read_to_string(Self::path()) {
            Ok(text) => match toml::from_str::<Settings>(&text) {
                Ok(mut s) => {
                    // Миграция: 320 — старое значение по умолчанию, теперь это авто-подбор (0).
                    if s.tile == 320 {
                        s.tile = 0;
                    }
                    s
                }
                Err(e) => {
                    log::warn!(
                        "Не удалось разобрать настройки: {e}. Использую значения по умолчанию."
                    );
                    Self::default()
                }
            },
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, text)
    }
}

/// Куда складывать кэш (настройки, модели, временные файлы).
pub fn cache_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(APP_NAME)
}

pub fn models_dir() -> PathBuf {
    cache_dir().join("models")
}

pub fn work_dir() -> PathBuf {
    std::env::var_os("IE_WORK_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .and_then(|path| std::path::absolute(path).ok())
        .unwrap_or_else(|| cache_dir().join("work"))
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ManifestEntry {
    pub name: String,
    pub file: String,
    pub scale: u32,
    pub sha256: String,
    pub size: u64,
    /// "photo" | "anime_video" | "manga"
    pub kind: String,
    /// Для MangaJaNai: высота страницы (px), под которую обучена модель (1200…2048).
    #[serde(default)]
    pub bucket: Option<u32>,
    /// Тип входных/выходных данных модели: "f16" или отсутствует (f32).
    #[serde(default)]
    pub dtype: Option<String>,
    /// Прямая ссылка на скачивание (если не задана — используется MODEL_RELEASE_BASE).
    #[serde(default)]
    pub url: Option<String>,
}

/// Манифест моделей вшит в бинарник (файл models/manifest.json).
pub fn manifest() -> &'static [ManifestEntry] {
    static M: OnceLock<Vec<ManifestEntry>> = OnceLock::new();
    M.get_or_init(|| {
        serde_json::from_str::<Vec<ManifestEntry>>(include_str!("../models/manifest.json"))
            .unwrap_or_else(|e| {
                log::error!("Манифест моделей повреждён: {e}");
                Vec::new()
            })
    })
}

pub fn manifest_entry(file: &str) -> Option<&'static ManifestEntry> {
    manifest().iter().find(|e| e.file == file)
}

pub fn anime_video_entry() -> Option<&'static ManifestEntry> {
    manifest().iter().find(|e| e.kind == "anime_video")
}

/// Модели, которые скачиваются по требованию (не входят в «базовый» набор).
pub fn is_lazy_model(e: &ManifestEntry) -> bool {
    e.kind == "manga"
}

/// MangaJaNai: выбираем модель с ближайшей к высоте страницы «корзиной» (bucket).
/// При равной разнице предпочтение — большей корзине.
pub fn manga_entry_for_height(h: u32) -> Option<&'static ManifestEntry> {
    manifest()
        .iter()
        .filter(|e| e.kind == "manga" && e.bucket.is_some())
        .min_by_key(|e| {
            let b = e.bucket.unwrap_or(1200) as i64;
            ((b - h as i64).abs(), std::cmp::Reverse(b))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_entries_are_complete() {
        let m = manifest();
        assert!(!m.is_empty());
        for e in m {
            assert!(!e.file.is_empty());
            assert!(e.size > 0, "{}: size", e.file);
            assert_eq!(e.sha256.len(), 64, "{}: sha256", e.file);
            assert!(e.scale >= 2);
        }
        assert!(m.iter().filter(|e| e.kind == "manga").count() >= 7);
        assert!(m.iter().any(|e| e.kind == "photo"));
        assert!(m.iter().any(|e| e.kind == "anime_video"));
        assert!(m.iter().any(|e| e.dtype.as_deref() == Some("f16")));
    }

    #[test]
    fn manga_bucket_is_nearest_to_height() {
        assert_eq!(manga_entry_for_height(1200).unwrap().bucket, Some(1200));
        assert_eq!(manga_entry_for_height(900).unwrap().bucket, Some(1200));
        assert_eq!(manga_entry_for_height(1700).unwrap().bucket, Some(1600));
        // 1550 одинаково близко к 1500 и 1600 — предпочитаем большую корзину.
        assert_eq!(manga_entry_for_height(1550).unwrap().bucket, Some(1600));
        assert_eq!(manga_entry_for_height(3000).unwrap().bucket, Some(2048));
        let e = manga_entry_for_height(1200).unwrap();
        assert_eq!(e.dtype.as_deref(), Some("f16"));
        assert!(e.url.as_deref().unwrap().starts_with("https://"));
    }

    #[test]
    fn settings_roundtrip_toml() {
        let s = Settings {
            photo_profile: PhotoProfile::Manga,
            photo_scale: 4,
            video_profile: VideoProfile::LiveAction,
            video_quality: VideoQuality::Max,
            anime: AnimeOptions {
                model: AnimeModel::Detail,
                deflicker: 70,
                sharpness: 15,
                cleanup: Cleanup::Compressed,
            },
            encoder: crate::encoder::Encoder::Nvenc,
            ..Settings::default()
        };
        let text = toml::to_string(&s).unwrap();
        let back: Settings = toml::from_str(&text).unwrap();
        assert_eq!(back.photo_profile, PhotoProfile::Manga);
        assert_eq!(back.photo_scale, 4);
        assert_eq!(back.video_profile, VideoProfile::LiveAction);
        assert_eq!(back.video_quality, VideoQuality::Max);
        assert_eq!(back.anime, s.anime);
        assert_eq!(
            crate::video::VideoOptions::from(&back).anime,
            AnimeOptions::default()
        );
        assert_eq!(back.encoder, crate::encoder::Encoder::Nvenc);
    }

    #[test]
    fn existing_settings_default_to_auto_encoder() {
        let old: Settings = toml::from_str("photo_scale = 4\nforce_cpu = true").unwrap();
        assert_eq!(old.encoder, crate::encoder::Encoder::Auto);
        assert_eq!(old.anime, AnimeOptions::default());
        assert_eq!(old.photo_scale, 4);
        assert_eq!(
            crate::video::VideoOptions::from(&old).encoder,
            crate::encoder::Encoder::X265
        );
    }
}
