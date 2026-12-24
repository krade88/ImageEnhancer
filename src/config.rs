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
}

impl PhotoProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Photo => "Фото (реалистичные снимки)",
            Self::Graphics => "Графика, текст, скриншоты",
        }
    }
    pub fn all() -> [Self; 2] {
        [Self::Photo, Self::Graphics]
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
            Self::Fast => "Быстро (x265 fast, CRF 20)",
            Self::Balanced => "Баланс (x265 medium, CRF 19)",
            Self::Max => "Максимум (x265 slow, CRF 18)",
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

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub photo_profile: PhotoProfile,
    /// Желаемый масштаб для фото: 2 или 4.
    pub photo_scale: u32,
    pub video_profile: VideoProfile,
    pub video_quality: VideoQuality,
    /// Опциональное восстановление лиц (GFPGAN) — задел на будущее.
    pub face_restore: bool,
    /// Перезаписывать уже существующие результаты (иначе — пропускать).
    pub overwrite: bool,
    /// Принудительно считать на CPU, без GPU.
    pub force_cpu: bool,
    /// Размер тайла для апскейлера (входные пиксели).
    pub tile: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            photo_profile: PhotoProfile::Photo,
            photo_scale: 2,
            video_profile: VideoProfile::AnimeOld,
            video_quality: VideoQuality::Balanced,
            face_restore: false,
            overwrite: false,
            force_cpu: false,
            tile: 320,
        }
    }
}

impl Settings {
    pub fn path() -> PathBuf {
        cache_dir().join("settings.toml")
    }

    pub fn load() -> Self {
        match std::fs::read_to_string(Self::path()) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                log::warn!("Не удалось разобрать настройки: {e}. Использую значения по умолчанию.");
                Self::default()
            }),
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
    cache_dir().join("work")
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ManifestEntry {
    pub name: String,
    pub file: String,
    pub scale: u32,
    pub sha256: String,
    pub size: u64,
    /// "photo" | "anime_video"
    pub kind: String,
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
