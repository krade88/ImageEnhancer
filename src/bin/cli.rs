//! Консольный интерфейс ImageEnhancer: обработка файлов/папок, диагностика, загрузка моделей.

use clap::{Parser, Subcommand};
use image_enhancer::config::{
    AnimeModel, Cleanup, PhotoProfile, Settings, VideoProfile, VideoQuality, VideoTarget,
};
use image_enhancer::encoder::Encoder;
use image_enhancer::models;
use image_enhancer::pipeline::{EngineEvent, RunControl, TaskKind, collect_tasks_to, run_tasks};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "ImageEnhancerCLI",
    version,
    about = "Локальное улучшение фото и видео (Real-ESRGAN через ONNX Runtime, DirectML/CPU, ffmpeg)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Обработать файлы и/или папки (результаты — в enhanced/ рядом с исходниками)
    Enhance {
        /// Файлы и/или папки для обработки
        #[arg(required = true, value_name = "PATH")]
        paths: Vec<PathBuf>,
        /// Профиль для фото
        #[arg(long, value_enum)]
        photo_profile: Option<PhotoProfile>,
        /// Масштаб фото: 2 или 4
        #[arg(long)]
        photo_scale: Option<u32>,
        /// Профиль для видео
        #[arg(long, value_enum)]
        video_profile: Option<VideoProfile>,
        /// Качество видео
        #[arg(long, value_enum)]
        video_quality: Option<VideoQuality>,
        /// Целевое разрешение видео: x2, 1080p, 1440p, 4k (высота 2160 с сохранением пропорций)
        #[arg(long, value_enum)]
        video_target: Option<VideoTarget>,
        /// Кодер HEVC. Авто проверяет NVENC, AMF, QSV и при необходимости выбирает x265.
        #[arg(long, value_enum)]
        encoder: Option<Encoder>,
        #[command(flatten)]
        sample: SampleArgs,
        /// Размер тайла апскейлера (входные пиксели; 0 — автоподбор под размер кадра)
        #[arg(long)]
        tile: Option<u32>,
        /// Перезаписывать существующие результаты
        #[arg(long)]
        overwrite: bool,
        /// Принудительно считать на CPU (без GPU)
        #[arg(long)]
        cpu: bool,
        /// Только показать список задач, ничего не обрабатывать
        #[arg(long)]
        dry_run: bool,
    },
    /// Проверить окружение: ffmpeg/ffprobe, модели, GPU (DirectML)
    Doctor,
    /// Скачать и проверить модели из манифеста (по умолчанию — базовые; --all — включая MangaJaNai)
    Models {
        /// Включить все корзины MangaJaNai (7 моделей × ~33 МБ, качаются лениво по мере надобности)
        #[arg(long)]
        all: bool,
    },
}

#[derive(clap::Args)]
struct SampleArgs {
    /// Модель аниме, video — AnimeVideoV3, detail — Anime 6B
    #[arg(long, value_enum)]
    anime_model: Option<AnimeModel>,
    /// Очистка перед апскейлом аниме, compressed смягчает блоки сжатия
    #[arg(long, value_enum)]
    cleanup: Option<Cleanup>,
    /// Сила подавления мерцания аниме от 0 до 100
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    deflicker: Option<u8>,
    /// Резкость контуров аниме от 0 до 100
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    sharpness: Option<u8>,
    /// Папка результатов с сохранением вложенных папок
    #[arg(long, conflicts_with_all = ["preview", "benchmark"])]
    output_dir: Option<PathBuf>,
    /// Сохранить один обработанный кадр в новый PNG
    #[arg(long, conflicts_with_all = ["benchmark", "dry_run"])]
    preview: Option<PathBuf>,
    /// Измерить скорость на 2–600 кадрах без сохранения видео
    #[arg(long, conflicts_with = "dry_run", value_parser = clap::value_parser!(u32).range(2..=600))]
    benchmark: Option<u32>,
    /// Начальная позиция пробы в секундах
    #[arg(long, value_name = "SECONDS")]
    at: Option<f64>,
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let cli = Cli::parse();
    let code = match cli.cmd {
        Cmd::Enhance {
            paths,
            photo_profile,
            photo_scale,
            video_profile,
            video_quality,
            video_target,
            encoder,
            sample,
            tile,
            overwrite,
            cpu,
            dry_run,
        } => cmd_enhance(
            paths,
            photo_profile,
            photo_scale,
            video_profile,
            video_quality,
            video_target,
            encoder,
            sample,
            tile,
            overwrite,
            cpu,
            dry_run,
        ),
        Cmd::Doctor => cmd_doctor(),
        Cmd::Models { all } => cmd_models(all),
    };
    std::process::exit(code);
}

#[allow(clippy::too_many_arguments)]
fn cmd_enhance(
    paths: Vec<PathBuf>,
    photo_profile: Option<PhotoProfile>,
    photo_scale: Option<u32>,
    video_profile: Option<VideoProfile>,
    video_quality: Option<VideoQuality>,
    video_target: Option<VideoTarget>,
    encoder: Option<Encoder>,
    sample: SampleArgs,
    tile: Option<u32>,
    overwrite: bool,
    cpu: bool,
    dry_run: bool,
) -> i32 {
    let mut settings = Settings::load();
    if let Some(model) = sample.anime_model {
        settings.anime.model = model;
    }
    if let Some(cleanup) = sample.cleanup {
        settings.anime.cleanup = cleanup;
    }
    if let Some(strength) = sample.deflicker {
        settings.anime.deflicker = strength;
    }
    if let Some(strength) = sample.sharpness {
        settings.anime.sharpness = strength;
    }
    if let Some(v) = photo_profile {
        settings.photo_profile = v;
    }
    if let Some(v) = photo_scale {
        if v != 2 && v != 4 {
            eprintln!("--photo-scale должен быть 2 или 4");
            return 2;
        }
        settings.photo_scale = v;
    }
    if let Some(v) = video_profile {
        settings.video_profile = v;
    }
    if let Some(v) = video_quality {
        settings.video_quality = v;
    }
    if let Some(v) = video_target {
        settings.video_target = v;
    }
    if let Some(v) = tile {
        settings.tile = if v == 0 { 0 } else { v.clamp(64, 1024) };
    }
    // Сохранённая галочка GUI не должна разрешать перезапись из скрипта.
    settings.overwrite = overwrite;
    if cpu {
        settings.force_cpu = true;
    }

    if let Some(value) = encoder {
        if settings.force_cpu && !matches!(value, Encoder::Auto | Encoder::X265) {
            eprintln!("Аппаратный кодер несовместим с режимом CPU");
            return 2;
        }
        settings.encoder = value;
    }
    let tasks = match collect_tasks_to(&paths, sample.output_dir.as_deref()) {
        Ok(tasks) => tasks,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    if sample.preview.is_some() || sample.benchmark.is_some() {
        if tasks.len() != 1 || tasks[0].kind != TaskKind::Video {
            eprintln!("Для пробы выберите одно видео");
            return 2;
        }
        return match run_sample(&tasks[0].input, &settings, sample) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e:#}");
                1
            }
        };
    }
    if sample.at.is_some() {
        eprintln!("--at требует --preview или --benchmark");
        return 2;
    }
    if tasks.is_empty() {
        eprintln!(
            "Не найдено подходящих файлов (фото: jpg/png/webp/bmp/tif, видео: mp4/mkv/avi/mov/...)."
        );
        return 2;
    }

    println!("Задач в очереди: {}", tasks.len());
    for (i, t) in tasks.iter().enumerate() {
        println!(
            "  {:>3}. [{}] {} -> {}",
            i + 1,
            t.kind.label(),
            t.input.display(),
            t.out_file.display()
        );
    }
    if dry_run {
        return 0;
    }

    let ctrl = RunControl::new();
    let started = Instant::now();
    let last_bucket: std::cell::RefCell<HashMap<usize, i32>> =
        std::cell::RefCell::new(HashMap::new());
    let last_dl_mb: std::cell::RefCell<HashMap<usize, u64>> =
        std::cell::RefCell::new(HashMap::new());

    let summary = run_tasks(&tasks, &settings, &ctrl, &|ev| match ev {
        EngineEvent::TaskStarted { idx, .. } => {
            println!("\n[{}] {}", idx + 1, tasks[idx].input.display());
        }
        EngineEvent::Download {
            idx,
            file,
            downloaded,
            total,
        } => {
            let mb = downloaded / 1_048_576;
            let mut map = last_dl_mb.borrow_mut();
            let prev = *map.get(&idx).unwrap_or(&u64::MAX);
            if prev == u64::MAX || mb >= prev + 8 {
                map.insert(idx, mb);
                match total {
                    Some(t) if t > 0 => {
                        println!("  загрузка модели {file}: {} из {} МБ", mb, t / 1_048_576)
                    }
                    _ => println!("  загрузка модели {file}: {mb} МБ"),
                }
            }
        }
        EngineEvent::TaskProgress {
            idx,
            fraction,
            detail,
        } => {
            let pct = (fraction.clamp(0.0, 1.0) * 100.0).round() as i32;
            let bucket = pct / 10;
            let mut map = last_bucket.borrow_mut();
            let prev = *map.get(&idx).unwrap_or(&-1);
            if bucket > prev {
                map.insert(idx, bucket);
                println!("  {pct:>3}% — {detail}");
            }
        }
        EngineEvent::TaskDone {
            idx: _,
            skipped,
            message,
            out_file,
        } => {
            let out = out_file
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            if skipped {
                println!("  пропущено: {message} ({out})");
            } else {
                println!("  готово: {message}");
                println!("  файл: {out}");
            }
        }
        EngineEvent::TaskFailed { idx, error } => {
            eprintln!("  ошибка [{}]: {error}", tasks[idx].input.display());
        }
        EngineEvent::Finished { .. } => {}
    });

    let elapsed = started.elapsed();
    println!(
        "\nИтог: готово {}, пропущено {}, ошибок {}{} • время {}",
        summary.done,
        summary.skipped,
        summary.failed,
        if summary.cancelled {
            ", отменено"
        } else {
            ""
        },
        format_duration(elapsed)
    );
    if summary.failed > 0 || summary.cancelled {
        1
    } else {
        0
    }
}

fn format_duration(d: std::time::Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 {
        format!("{} ч {} мин", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{} мин {} с", s / 60, s % 60)
    } else {
        format!("{s} с")
    }
}

fn run_sample(
    input: &std::path::Path,
    settings: &Settings,
    args: SampleArgs,
) -> anyhow::Result<()> {
    if let Some(path) = &args.preview {
        anyhow::ensure!(
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
            "Для предпросмотра нужен путь с расширением .png"
        );
        anyhow::ensure!(!path.exists(), "Файл уже существует: {}", path.display());
    }
    let result = image_enhancer::video::sample_video(
        input,
        settings,
        args.at.unwrap_or(0.0),
        args.benchmark.unwrap_or(1) as usize,
        &RunControl::new(),
        &mut |_, text| eprintln!("{text}"),
    )?;
    if let (Some(img), Some(path)) = (result.image, args.preview) {
        let mut file = std::fs::File::create_new(&path)?;
        img.write_to(&mut file, image::ImageFormat::Png)?;
        println!("{}", path.display());
    }
    println!("{}", result.summary);
    Ok(())
}

fn cmd_doctor() -> i32 {
    if let Some(gpu) = image_enhancer::resources::gpu_status() {
        println!("{gpu}");
    }
    println!("ImageEnhancer — диагностика\n");
    println!("ОС: {}", std::env::consts::OS);
    println!("Кэш: {}", image_enhancer::config::cache_dir().display());
    println!("Модели: {}", image_enhancer::config::models_dir().display());
    println!();
    println!("ffmpeg:");
    match Command::new(image_enhancer::video::ffmpeg_bin())
        .arg("-version")
        .output()
    {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            println!("  {}", text.lines().next().unwrap_or("?"));
        }
        Ok(o) => println!("  ошибка: {}", String::from_utf8_lossy(&o.stderr).trim()),
        Err(e) => println!("  НЕ НАЙДЕН: {e} (установите ffmpeg и добавьте в PATH)"),
    }
    println!("ffprobe:");
    match Command::new(image_enhancer::video::ffprobe_bin())
        .arg("-version")
        .output()
    {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            println!("  {}", text.lines().next().unwrap_or("?"));
        }
        Ok(o) => println!("  ошибка: {}", String::from_utf8_lossy(&o.stderr).trim()),
        Err(e) => println!("  НЕ НАЙДЕН: {e}"),
    }

    println!("\nМодели (манифест):");
    for e in image_enhancer::config::manifest() {
        let present = models::is_model_ready(&e.file);
        println!(
            "  [{}] {} — ×{}, {:.1} МБ, {}{}",
            if present { "есть" } else { "нет " },
            e.file,
            e.scale,
            e.size as f64 / 1_048_576.0,
            e.kind,
            if e.sha256.is_empty() {
                " (манифест не заполнен!)"
            } else {
                ""
            }
        );
    }

    // Проверка GPU: пробуем загрузить первую доступную модель с DirectML.
    let ready = image_enhancer::config::manifest()
        .iter()
        .find(|e| models::is_model_ready(&e.file));
    match ready {
        Some(e) => {
            println!("\nПроверка инференса (модель {}):", e.file);
            match image_enhancer::inference::Upscaler::load(&e.file, e.scale, 320, true) {
                Ok(up) => {
                    println!("  устройство: {}", up.device.label());
                    if up.device == image_enhancer::inference::Device::Cpu {
                        println!("  GPU (DirectML) недоступен — работа пойдёт на CPU (медленно)");
                    }
                }
                Err(err) => println!("  ошибка загрузки модели: {err:#}"),
            }
        }
        None => {
            println!(
                "\nМодели ещё не скачаны. Запустите `ImageEnhancerCLI models` или начните обработку — они докачаются автоматически."
            );
        }
    }
    let _ = TaskKind::Photo;
    0
}

fn cmd_models(include_manga: bool) -> i32 {
    let mut last_print: HashMap<String, u64> = HashMap::new();
    let res = models::ensure_all_models(include_manga, &mut |file, done, total| {
        let pct = total
            .filter(|t| *t > 0)
            .map(|t| (done as f64 * 100.0 / t as f64).round() as u64)
            .unwrap_or(0);
        let prev = *last_print.get(file).unwrap_or(&101);
        if pct / 10 != prev / 10 && pct <= 100 {
            last_print.insert(file.to_string(), pct);
            println!("  {file}: {pct}% ({} МБ)", done / 1_048_576);
        }
    });
    match res {
        Ok(()) => {
            println!("Все модели на месте и проверены (sha256).");
            0
        }
        Err(e) => {
            eprintln!("Ошибка загрузки моделей: {e:#}");
            1
        }
    }
}
