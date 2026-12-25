//! Скачивание и проверка моделей (ONNX-веса в GitHub Releases).

use crate::config::{MODEL_RELEASE_BASE, manifest, manifest_entry, models_dir};
use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub fn model_path(file: &str) -> PathBuf {
    models_dir().join(file)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("открытие {}", path.display()))?;
    let mut hasher = Sha256::new();
    // Буфер в куче: стек главного потока на Windows меньше 1 МБ.
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(hasher.finalize().as_slice()))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn entry_ready(entry: &crate::config::ManifestEntry) -> bool {
    entry.size > 0 && !entry.sha256.is_empty()
}

/// Быстрая проверка (без хэширования): файл есть и размер совпадает.
pub fn is_model_ready(file: &str) -> bool {
    let Some(entry) = manifest_entry(file) else {
        return false;
    };
    if !entry_ready(entry) {
        return false;
    }
    fs::metadata(model_path(file))
        .map(|m| m.len() == entry.size)
        .unwrap_or(false)
}

/// Готовы ли базовые модели (без ленивых вроде MangaJaNai-корзин).
pub fn all_models_ready() -> bool {
    !manifest().is_empty()
        && manifest()
            .iter()
            .filter(|e| !crate::config::is_lazy_model(e))
            .all(|e| is_model_ready(&e.file))
}

/// Гарантирует наличие модели в кэше: скачивает с прогрессом, проверяет sha256.
/// `on_progress(downloaded_bytes, total_bytes)`.
pub fn ensure_model(file: &str, on_progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<PathBuf> {
    let entry =
        manifest_entry(file).ok_or_else(|| anyhow!("модель {file} не описана в манифесте"))?;
    if !entry_ready(entry) {
        bail!(
            "манифест моделей не заполнен для {file}: пересоберите приложение после публикации моделей"
        );
    }
    let dst = model_path(file);
    let marker = marker_path(&dst);

    if dst.exists() {
        let size_ok = fs::metadata(&dst)
            .map(|m| m.len() == entry.size)
            .unwrap_or(false);
        if size_ok {
            // Быстрый путь: файл уже проверялся, ожидаемый sha256 записан рядом.
            let marker_ok = fs::read_to_string(&marker)
                .map(|s| s.trim() == entry.sha256)
                .unwrap_or(false);
            if marker_ok {
                return Ok(dst);
            }
            if sha256_file(&dst)
                .map(|h| h == entry.sha256)
                .unwrap_or(false)
            {
                let _ = fs::write(&marker, &entry.sha256);
                return Ok(dst);
            }
        }
        log::warn!("Файл модели {file} повреждён или устарел — перекачиваю");
        let _ = fs::remove_file(&dst);
        let _ = fs::remove_file(&marker);
    }

    fs::create_dir_all(models_dir())?;
    let url = entry
        .url
        .clone()
        .unwrap_or_else(|| format!("{MODEL_RELEASE_BASE}/{}", entry.file));
    log::info!("Скачивание модели: {url}");
    let mut resp = ureq::get(&url)
        .call()
        .map_err(|e| anyhow!("не удалось скачать {url}: {e}"))?;
    let total = resp.body().content_length().or(Some(entry.size));

    let part = dst.with_extension("onnx.part");
    let mut out = File::create(&part).with_context(|| format!("создание {}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_report: u64 = 0;
    {
        let mut reader = resp.body_mut().as_reader();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| anyhow!("ошибка загрузки {file}: {e}"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            downloaded += n as u64;
            if downloaded - last_report >= 512 * 1024 {
                last_report = downloaded;
                on_progress(downloaded, total);
            }
        }
    }
    out.flush()?;
    drop(out);
    on_progress(downloaded, total);

    let hash = hex(hasher.finalize().as_slice());
    if downloaded != entry.size || hash != entry.sha256 {
        let _ = fs::remove_file(&part);
        bail!(
            "проверка целостности модели {file} не пройдена (размер {downloaded} вместо {}, sha256 {hash} вместо {})",
            entry.size,
            entry.sha256
        );
    }
    fs::rename(&part, &dst)?;
    let _ = fs::write(&marker, &entry.sha256);
    Ok(dst)
}

/// Путь к маркеру проверки: `<модель>.onnx.sha256`.
fn marker_path(dst: &Path) -> PathBuf {
    let mut s = dst.as_os_str().to_os_string();
    s.push(".sha256");
    PathBuf::from(s)
}

/// Скачивает/проверяет модели из манифеста. `include_lazy` — включить и MangaJaNai-корзины
/// (по умолчанию они качаются лениво при первой обработке манги).
pub fn ensure_all_models(
    include_lazy: bool,
    on_progress: &mut dyn FnMut(&str, u64, Option<u64>),
) -> Result<()> {
    for entry in manifest() {
        if crate::config::is_lazy_model(entry) && !include_lazy {
            continue;
        }
        ensure_model(&entry.file, &mut |done, total| {
            on_progress(&entry.file, done, total)
        })?;
    }
    Ok(())
}
