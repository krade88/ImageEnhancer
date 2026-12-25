//! ImageEnhancer — локальное улучшение качества фото и видео (Real-ESRGAN + ONNX Runtime).

pub mod config;
pub mod encoder;
pub mod inference;
pub mod models;
pub mod photo;
pub mod pipeline;
pub mod resize;
pub mod resources;
pub mod video;

/// Ошибка отмены пользователем (используется для мягкого завершения пайплайна).
#[derive(Debug, thiserror::Error)]
#[error("Отменено пользователем")]
pub struct Cancelled;
