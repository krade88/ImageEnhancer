//! Видео-пайплайн: ffprobe/idet → фильтры (IVTC/деинтерлейс/denoise) → покадровый
//! апскейл через ONNX → кодирование x265 10-bit → мукс с аудио/сабами в MKV.
//! Обработка идёт сегментами с возможностью докачки (resume).

use crate::config::{anime_video_entry, VideoProfile, VideoTarget, MODEL_X2PLUS, MODEL_X4PLUS};
use crate::inference::ModelCache;
use crate::pipeline::RunControl;
use crate::Cancelled;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub struct VideoOptions {
    pub profile: VideoProfile,
    pub preset: String,
    pub crf: u8,
    pub segment_secs: f64,
    /// Размер тайла; 0 — автоподбор под разрешение видео.
    pub tile: u32,
    /// Целевое разрешение (×2 / 1080p / 1440p / 4K).
    pub target: VideoTarget,
}

/// Итоговые размеры кадра (чётные — требование yuv420p) для целевого разрешения.
/// Для 4K высота 2160, ширина — по пропорциям исходника (480p 4:3 → 2880×2160).
/// Если исходник уже не меньше целевой высоты, размеры остаются исходными (чётными).
pub fn target_dims(w: u32, h: u32, target: VideoTarget) -> (u32, u32) {
    let even = |v: u32| (v / 2 * 2).max(2);
    match target {
        VideoTarget::X2 => (even(w.saturating_mul(2)), even(h.saturating_mul(2))),
        VideoTarget::P1080 | VideoTarget::P1440 | VideoTarget::Uhd2160 => {
            let th = match target {
                VideoTarget::P1080 => 1080,
                VideoTarget::P1440 => 1440,
                VideoTarget::Uhd2160 => 2160,
                VideoTarget::X2 => unreachable!(),
            };
            if th <= h {
                (even(w), even(h))
            } else {
                let out_h = even(th);
                let out_w = even((w as f64 * out_h as f64 / h as f64).round() as u32);
                (out_w, out_h)
            }
        }
    }
}

pub struct VideoOutcome {
    pub output: PathBuf,
    pub out_w: u32,
    pub out_h: u32,
    pub model: String,
    pub device: String,
    pub note: String,
    pub segments: usize,
    pub resumed_segments: usize,
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub fps_fraction: String,
    pub duration: f64,
    pub field_order: String,
    pub video_codec: String,
    pub audio_streams: usize,
    pub subtitle_codecs: Vec<String>,
    /// Sample aspect ratio (например, 8:9 у анаморфного DVD 720×480). None — квадратные пиксели.
    pub sar: Option<(u32, u32)>,
}

// ---------------------------------------------------------------------------
// Внешние утилиты
// ---------------------------------------------------------------------------

pub fn ffmpeg_bin() -> std::ffi::OsString {
    std::env::var_os("IE_FFMPEG").unwrap_or_else(|| "ffmpeg".into())
}

pub fn ffprobe_bin() -> std::ffi::OsString {
    std::env::var_os("IE_FFPROBE").unwrap_or_else(|| "ffprobe".into())
}

// ---------------------------------------------------------------------------
// ffprobe
// ---------------------------------------------------------------------------

pub fn probe(input: &Path) -> Result<VideoInfo> {
    let output = Command::new(ffprobe_bin())
        .args(["-v", "error", "-print_format", "json", "-show_format", "-show_streams"])
        .arg(input)
        .output()
        .context("не удалось запустить ffprobe (ffmpeg установлен и доступен в PATH?)")?;
    if !output.status.success() {
        bail!(
            "ffprobe завершился с ошибкой: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let v: Value = serde_json::from_slice(&output.stdout).context("разбор ответа ffprobe")?;
    let streams = v["streams"].as_array().cloned().unwrap_or_default();
    let vs = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .ok_or_else(|| anyhow!("в файле нет видеопотока"))?;

    let width = vs["width"].as_u64().unwrap_or(0) as u32;
    let height = vs["height"].as_u64().unwrap_or(0) as u32;
    if width == 0 || height == 0 {
        bail!("не удалось определить разрешение видео");
    }
    let (fps, fps_fraction) = parse_rate(vs["avg_frame_rate"].as_str())
        .or_else(|| parse_rate(vs["r_frame_rate"].as_str()))
        .ok_or_else(|| anyhow!("не удалось определить частоту кадров"))?;
    let duration = v["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| vs["duration"].as_str().and_then(|s| s.parse::<f64>().ok()))
        .unwrap_or(0.0);
    if !(duration.is_finite() && duration > 0.0) {
        bail!("не удалось определить длительность видео");
    }
    let field_order = vs["field_order"]
        .as_str()
        .unwrap_or("unknown")
        .to_ascii_lowercase();
    let audio_streams = streams
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .count();
    let subtitle_codecs = streams
        .iter()
        .filter(|s| s["codec_type"] == "subtitle")
        .filter_map(|s| s["codec_name"].as_str().map(|c| c.to_ascii_lowercase()))
        .collect();

    // SAR вида "8:9" (анаморфный DVD); "0:1"/"1:1"/"N/A" игнорируем.
    let sar = vs["sample_aspect_ratio"].as_str().and_then(|s| {
        let (n, d) = s.split_once(':')?;
        let n: u32 = n.trim().parse().ok()?;
        let d: u32 = d.trim().parse().ok()?;
        (n > 0 && d > 0 && n != d).then_some((n, d))
    });

    Ok(VideoInfo {
        width,
        height,
        fps,
        fps_fraction,
        duration,
        field_order,
        video_codec: vs["codec_name"].as_str().unwrap_or("?").to_string(),
        audio_streams,
        subtitle_codecs,
        sar,
    })
}

fn parse_rate(s: Option<&str>) -> Option<(f64, String)> {
    let s = s?;
    if s == "0/0" {
        return None;
    }
    let (n, d) = s.split_once('/')?;
    let n: u64 = n.parse().ok()?;
    let d: u64 = d.parse().ok()?;
    if n == 0 || d == 0 {
        return None;
    }
    Some((n as f64 / d as f64, format!("{n}/{d}")))
}

// ---------------------------------------------------------------------------
// Определение интерлейса/телесина
// ---------------------------------------------------------------------------

#[derive(Default, Debug, Clone, Copy)]
struct InterlaceStats {
    repeated_neither: u64,
    repeated_top: u64,
    repeated_bottom: u64,
    tff: u64,
    bff: u64,
    progressive: u64,
}

fn detect_interlace(input: &Path) -> Option<InterlaceStats> {
    // Анализируем первые ~25 секунд: достаточно, чтобы поймать телесин.
    let output = Command::new(ffmpeg_bin())
        .args(["-hide_banner", "-nostdin", "-loglevel", "info", "-t", "25", "-i"])
        .arg(input)
        .args(["-vf", "idet", "-an", "-sn", "-dn", "-f", "null", "-"])
        .output()
        .ok()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut stats = InterlaceStats::default();
    let mut found = false;

    for line in stderr.lines() {
        if let Some(rest) = line.split("Repeated Fields:").nth(1) {
            let v = parse_idet_numbers(rest);
            if v.len() >= 3 {
                stats.repeated_neither = v[0];
                stats.repeated_top = v[1];
                stats.repeated_bottom = v[2];
                found = true;
            }
        }
        if let Some(rest) = line.split("Multi frame detection:").nth(1) {
            let v = parse_idet_numbers(rest);
            if v.len() >= 3 {
                stats.tff = v[0];
                stats.bff = v[1];
                stats.progressive = v[2];
                found = true;
            }
        }
    }
    found.then_some(stats)
}

/// Из строки вида " Neither: 123 Top: 4 Bottom: 5" вытаскивает числа после "Ключ:".
fn parse_idet_numbers(s: &str) -> Vec<u64> {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let mut nums = Vec::new();
    let mut i = 0;
    while i + 1 < tokens.len() {
        if tokens[i].ends_with(':') {
            if let Ok(n) = tokens[i + 1].parse::<u64>() {
                nums.push(n);
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    nums
}

#[derive(Clone, Debug)]
struct FilterPlan {
    vf: String,
    fps_out: f64,
    fps_str: String,
    note: String,
}

fn plan_filters(input: &Path, info: &VideoInfo, profile: VideoProfile) -> FilterPlan {
    let mut chain: Vec<String> = Vec::new();
    let mut fps_out = info.fps;
    let mut fps_str = info.fps_fraction.clone();
    let mut note = String::new();

    let tagged_interlaced = matches!(info.field_order.as_str(), "tt" | "bb" | "tb" | "bt");
    let near_ntsc = (29.0..30.0).contains(&info.fps) || (59.0..60.0).contains(&info.fps);
    let near_pal = (24.5..25.5).contains(&info.fps);

    // Анализ idet запускаем для старого аниме (и для любых видео с неизвестным порядком полей).
    let mut stats: Option<InterlaceStats> = None;
    if profile == VideoProfile::AnimeOld || info.field_order == "unknown" || info.field_order.is_empty()
    {
        if info.fps >= 23.0 && info.fps <= 60.5 {
            stats = detect_interlace(input);
        }
    }

    enum Mode {
        Progressive,
        Telecine,
        Interlaced,
    }
    let mut mode = if tagged_interlaced {
        Mode::Interlaced
    } else {
        Mode::Progressive
    };

    if let Some(st) = stats {
        let rep_total = st.repeated_neither + st.repeated_top + st.repeated_bottom;
        let multi_total = st.tff + st.bff + st.progressive;
        let rep_ratio = if rep_total > 0 {
            (st.repeated_top + st.repeated_bottom) as f64 / rep_total as f64
        } else {
            0.0
        };
        let comb_ratio = if multi_total > 0 {
            (st.tff + st.bff) as f64 / multi_total as f64
        } else {
            0.0
        };
        if rep_ratio > 0.05 && near_ntsc && (profile == VideoProfile::AnimeOld || !tagged_interlaced)
        {
            mode = Mode::Telecine;
        } else if comb_ratio > 0.30 && !tagged_interlaced {
            mode = Mode::Interlaced;
        }
    }

    match mode {
        Mode::Telecine => {
            // Стандартная IVTC-цепочка: fieldmatch находит кадры из разных полей,
            // decimate выбрасывает лишние (дублирующиеся) кадры.
            chain.push("fieldmatch=order=auto:combmatch=full".to_string());
            chain.push("decimate".to_string());
            if info.fps > 55.0 {
                fps_out = 30000.0 / 1001.0;
                fps_str = "30000/1001".to_string();
            } else {
                fps_out = 24000.0 / 1001.0;
                fps_str = "24000/1001".to_string();
            }
            note = "IVTC (24p)".to_string();
        }
        Mode::Interlaced => {
            chain.push("bwdif=mode=send_frame:parity=auto:deint=all".to_string());
            note = "деинтерлейс".to_string();
        }
        Mode::Progressive => {}
    }

    if profile == VideoProfile::AnimeOld {
        // Мягкое временное шумоподавление — убирает «мусор» DVD-рипов, не съедая линии.
        chain.push("hqdn3d=1.2:1.2:4:4".to_string());
        if note.is_empty() {
            note = "progressive".to_string();
        }
    }

    let vf = chain.join(",");
    let _ = near_pal;
    FilterPlan {
        vf,
        fps_out,
        fps_str,
        note,
    }
}

// ---------------------------------------------------------------------------
// Процессы ffmpeg
// ---------------------------------------------------------------------------

struct Running {
    child: Child,
    stdout: Option<ChildStdout>,
    stderr_thread: JoinHandle<String>,
}

impl Running {
    fn finish(mut self) -> (std::process::ExitStatus, String) {
        let status = match self.child.wait() {
            Ok(s) => s,
            Err(e) => {
                let _ = self.child.kill();
                return (
                    std::process::ExitStatus::default(),
                    format!("ошибка ожидания процесса: {e}"),
                );
            }
        };
        let stderr = self.stderr_thread.join().unwrap_or_default();
        (status, stderr)
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_with_stderr(mut cmd: Command) -> Result<Running> {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().context("не удалось запустить ffmpeg")?;
    let stdout = child.stdout.take();
    let mut stderr = child.stderr.take().expect("stderr подключён");
    let stderr_thread = thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    Ok(Running {
        child,
        stdout,
        stderr_thread,
    })
}

/// Декодер: отдаёт сырые RGB24-кадры в stdout, начиная с `start` секунд.
fn spawn_decoder(
    input: &Path,
    vf: &str,
    start: f64,
    max_frames: usize,
) -> Result<Running> {
    let mut cmd = Command::new(ffmpeg_bin());
    cmd.args(["-hide_banner", "-nostdin", "-loglevel", "error"]);
    if start > 0.001 {
        cmd.args(["-ss", &format!("{start:.6}")]);
    }
    cmd.arg("-i").arg(input);
    if !vf.is_empty() {
        cmd.args(["-vf", vf]);
    }
    cmd.args([
        "-frames:v",
        &max_frames.to_string(),
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]);
    spawn_with_stderr(cmd)
}

/// Кодер сегмента: принимает RGB24-кадры в stdin, пишет x265 10-bit в MKV.
#[allow(clippy::too_many_arguments)]
fn spawn_encoder(
    out_path: &Path,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    fps_str: &str,
    preset: &str,
    crf: u8,
    sar: Option<&str>,
) -> Result<Running> {
    // SAR сохраняем (анаморфные DVD-рипы): пиксели апскейлятся равномерно, пропорции — в метаданных.
    // Если входной кадр не совпадает с целевым размером (например, 480p → 4K после модели ×4),
    // доводку делает swscale ffmpeg (SIMD/потоки) в том же проходе, что и перевод в yuv420p10le.
    let mut vf = if in_w != out_w || in_h != out_h {
        format!("scale={out_w}:{out_h}:flags=lanczos:out_color_matrix=bt709:out_range=tv")
    } else {
        "scale=out_color_matrix=bt709:out_range=tv".to_string()
    };
    vf.push_str(",format=yuv420p10le");
    if let Some(s) = sar {
        vf.push_str(&format!(",setsar={s}"));
    }
    let mut cmd = Command::new(ffmpeg_bin());
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{in_w}x{in_h}"),
        "-r",
        fps_str,
        "-i",
        "pipe:0",
        "-vf",
        &vf,
        "-c:v",
        "libx265",
        "-preset",
        preset,
        "-crf",
        &crf.to_string(),
        "-pix_fmt",
        "yuv420p10le",
        "-x265-params",
        "log-level=error",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-an",
        "-sn",
        "-dn",
    ]);
    cmd.arg(out_path);
    spawn_with_stderr(cmd)
}

// ---------------------------------------------------------------------------
// Основной пайплайн
// ---------------------------------------------------------------------------

fn work_dir_for(input: &Path) -> PathBuf {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(input.to_string_lossy().as_bytes());
    let mut hex = String::new();
    for b in &digest[..4] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    crate::config::work_dir().join(format!("{stem}-{hex}"))
}

fn escape_concat_path(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    s.replace('\'', "'\\''")
}

fn read_seg_frames(meta: &Path) -> Option<u64> {
    fs::read_to_string(meta).ok()?.trim().parse::<u64>().ok()
}

pub fn process_video(
    input: &Path,
    out_file: &Path,
    opts: &VideoOptions,
    cache: &mut ModelCache,
    ctrl: &RunControl,
    on_download: &mut dyn FnMut(&str, u64, Option<u64>),
    progress: &mut dyn FnMut(f32, &str),
) -> Result<VideoOutcome> {
    progress(0.005, "Анализ видео (ffprobe)");
    let info = probe(input)?;
    log::info!(
        "Видео: {}x{} @ {} fps, {:.1} c, поля: {}, кодек: {}",
        info.width,
        info.height,
        info.fps_fraction,
        info.duration,
        info.field_order,
        info.video_codec
    );

    progress(0.01, "Определение интерлейса/телесина");
    let plan = plan_filters(input, &info, opts.profile);
    if !plan.note.is_empty() {
        log::info!("Фильтры видео: {} ({})", plan.note, plan.vf);
    }

    // Итоговые размеры (чётные — требование yuv420p): ×2 либо целевая высота (1080/1440/2160).
    let (out_w, out_h) = target_dims(info.width, info.height, opts.target);

    // Выбор модели.
    // Live-action: для 480p и цели ≥1440p берём x4plus (×4), иначе x2plus (×2).
    let (model_file, model_scale) = match opts.profile {
        VideoProfile::LiveAction => {
            if info.height <= 600 && out_h >= 1440 {
                (MODEL_X4PLUS.to_string(), 4u32)
            } else {
                (MODEL_X2PLUS.to_string(), 2u32)
            }
        }
        VideoProfile::AnimeOld | VideoProfile::AnimeHd => match anime_video_entry() {
            Some(e) => (e.file.clone(), e.scale.max(1)),
            None => (MODEL_X2PLUS.to_string(), 2u32),
        },
    };
    // Полный выход модели (может совпадать с целевым, быть вдвое больше для ×4→×2
    // или меньше цели — тогда после модели кадр дотягивается Lanczos до целевого размера).
    let big_w = info.width * model_scale;
    let big_h = info.height * model_scale;

    let k_frames = (opts.segment_secs * plan.fps_out).round().max(1.0) as usize;
    let est_total_frames = (info.duration * plan.fps_out).round().max(1.0) as u64;
    let est_segments = ((est_total_frames + k_frames as u64 - 1) / k_frames as u64).max(1) as usize;

    let work = work_dir_for(input);
    fs::create_dir_all(&work).with_context(|| format!("создание {}", work.display()))?;

    // Тайл: 0 — автоподбор под разрешение видео (минимум лишних вычислений на краях).
    let tile = if opts.tile == 0 {
        crate::inference::optimal_tile(info.width, info.height)
    } else {
        opts.tile.clamp(64, 1024)
    };

    // Грузим (и при необходимости скачиваем) модель.
    let mut dl_note = String::new();
    let up = cache.get(&model_file, tile, &mut |file, done, total| {
        dl_note = match total {
            Some(t) if t > 0 => format!(
                "Загрузка модели {:.0}% ({} из {} МБ)",
                done as f64 * 100.0 / t as f64,
                done / 1_048_576,
                t / 1_048_576
            ),
            _ => format!("Загрузка модели ({:.1} МБ)", done as f64 / 1_048_576.0),
        };
        on_download(file, done, total);
    })?;
    if !dl_note.is_empty() {
        progress(0.02, &dl_note);
    }
    let device = up.device.label().to_string();
    let model_name = up.model_file.clone();

    let frame_bytes = info.width as usize * info.height as usize * 3;
    let mut fbuf = vec![0u8; frame_bytes];
    let mut completed: Vec<(PathBuf, u64)> = Vec::new();
    let mut done_frames: u64 = 0;
    let mut resumed_segments = 0usize;

    let report = |progress: &mut dyn FnMut(f32, &str),
                  done: u64,
                  seg_idx: usize,
                  total_segs: usize| {
        let frac = ((done as f32 / est_total_frames as f32) * 0.94 + 0.03).clamp(0.0, 0.97);
        let detail = format!(
            "Сегмент {}/{} • кадров: {} из ~{}",
            (seg_idx + 1).min(total_segs),
            total_segs,
            done,
            est_total_frames
        );
        progress(frac, &detail);
    };

    let mut seg_idx = 0usize;
    loop {
        if seg_idx > est_segments {
            break;
        }
        if ctrl.is_cancelled() {
            return Err(Cancelled.into());
        }
        let seg_path = work.join(format!("seg_{seg_idx:05}.mkv"));
        let meta_path = work.join(format!("seg_{seg_idx:05}.frames"));

        // Докачка: готовый сегмент с метаданными пропускаем.
        if let Some(n) = read_seg_frames(&meta_path) {
            if seg_path.exists() && n > 0 {
                done_frames += n;
                completed.push((seg_path, n));
                resumed_segments += 1;
                report(progress, done_frames, seg_idx, est_segments);
                if (n as usize) < k_frames {
                    break;
                }
                seg_idx += 1;
                continue;
            }
        }

        let start = (seg_idx as f64) * (k_frames as f64) / plan.fps_out;
        if start >= info.duration - 0.002 && seg_idx > 0 {
            break;
        }

        let part_path = work.join(format!("seg_{seg_idx:05}.part.mkv"));
        let _ = fs::remove_file(&part_path);

        let mut dec = spawn_decoder(input, &plan.vf, start, k_frames)
            .with_context(|| format!("запуск декодера (сегмент {seg_idx})"))?;
        let sar_str = info.sar.map(|(n, d)| format!("{n}/{d}"));
        // Три случая масштабирования кадра:
        //  - big == out: кадр модели идёт в кодер как есть;
        //  - big == out*2: уменьшение ×4→×2 в Rust (линейный свет, скринтон-безопасно);
        //  - иначе (например, 480p → 4K: модель дала ×4 = 1920p): кадр модели идёт в кодер,
        //    а доводку до целевого размера делает swscale ffmpeg (быстрее и многопоточно).
        let encoder_side_scale = !(big_w == out_w && big_h == out_h) && !(big_w == out_w * 2 && big_h == out_h * 2);
        let (enc_in_w, enc_in_h) = if encoder_side_scale {
            (big_w, big_h)
        } else {
            (out_w, out_h)
        };
        let mut enc = spawn_encoder(
            &part_path,
            enc_in_w,
            enc_in_h,
            out_w,
            out_h,
            &plan.fps_str,
            &opts.preset,
            opts.crf,
            sar_str.as_deref(),
        )
        .with_context(|| format!("запуск кодера (сегмент {seg_idx})"))?;

        let mut frames_done: u64 = 0;
        let seg_err: Option<anyhow::Error> = loop {
            // Пауза.
            while ctrl.is_paused() && !ctrl.is_cancelled() {
                thread::sleep(Duration::from_millis(60));
            }
            if ctrl.is_cancelled() {
                dec.kill();
                enc.kill();
                let _ = fs::remove_file(&part_path);
                let _ = fs::remove_file(&seg_path);
                let _ = fs::remove_file(&meta_path);
                return Err(Cancelled.into());
            }

            let stdout = dec.stdout.as_mut().expect("stdout декодера");
            match stdout.read_exact(&mut fbuf) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break None,
                Err(e) => break Some(anyhow!("чтение кадров из декодера: {e}")),
            }

            let upscaled = if big_w == out_w && big_h == out_h {
                // Выход модели точно совпадает с целевым размером (без ресайза).
                match up.upscale_rgb(
                    &fbuf,
                    info.width as usize,
                    info.height as usize,
                    out_w as usize,
                    out_h as usize,
                ) {
                    Ok(v) => v,
                    Err(e) => break Some(e.context("апскейл кадра")),
                }
            } else {
                let big = match up.upscale_rgb(
                    &fbuf,
                    info.width as usize,
                    info.height as usize,
                    big_w as usize,
                    big_h as usize,
                ) {
                    Ok(v) => v,
                    Err(e) => break Some(e.context("апскейл кадра")),
                };
                if big_w == out_w * 2 && big_h == out_h * 2 {
                    // ×4→×2 в линейном свете: меньше муара и точнее тон.
                    crate::resize::downscale2x_linear(&big, big_w, big_h)
                } else {
                    // Доводку до цели делает swscale в кодере (см. encoder_side_scale).
                    big
                }
            };

            let stdin = enc.child.stdin.as_mut().expect("stdin кодера");
            if let Err(e) = stdin.write_all(&upscaled) {
                break Some(anyhow!("запись кадра в кодер: {e}"));
            }
            frames_done += 1;
            if frames_done as usize % 4 == 0 || (frames_done as usize) < 2 {
                report(progress, done_frames + frames_done, seg_idx, est_segments);
            }
        };

        if let Some(e) = seg_err {
            dec.kill();
            enc.kill();
            let _ = fs::remove_file(&part_path);
            return Err(e);
        }

        // Завершаем декодер.
        drop(dec.stdout.take());
        let (dec_status, dec_err) = dec.finish();

        // Закрываем stdin кодера и дожидаемся его.
        let enc_child = &mut enc.child;
        drop(enc_child.stdin.take());
        let (enc_status, enc_err) = enc.finish();

        if frames_done == 0 {
            let _ = fs::remove_file(&part_path);
            if !dec_status.success() && !dec_err.trim().is_empty() {
                log::warn!("Декодер (сегмент {seg_idx}) завершился: {}", dec_err.trim());
            }
            break;
        }
        if !dec_status.success() && frames_done < k_frames as u64 {
            let _ = fs::remove_file(&part_path);
            bail!("декодер ffmpeg завершился с ошибкой: {}", dec_err.trim());
        }
        if !enc_status.success() {
            let _ = fs::remove_file(&part_path);
            bail!("кодер ffmpeg завершился с ошибкой: {}", enc_err.trim());
        }

        fs::rename(&part_path, &seg_path)
            .with_context(|| format!("переименование сегмента {}", seg_path.display()))?;
        fs::write(&meta_path, format!("{frames_done}\n"))?;
        done_frames += frames_done;
        completed.push((seg_path, frames_done));

        let is_last = (frames_done as usize) < k_frames;
        seg_idx += 1;
        if is_last {
            break;
        }
    }

    if completed.is_empty() {
        bail!("не удалось получить ни одного кадра видео");
    }
    let total_in = completed.iter().map(|(_, n)| *n).sum::<u64>();
    if total_in == 0 {
        bail!("видео не содержит кадров");
    }
    progress(0.975, "Сборка итогового файла (аудио, субтитры)");

    // Список сегментов для concat.
    let mut list = String::from("ffconcat version 1.0\n");
    for (p, _) in &completed {
        list.push_str(&format!("file '{}'\n", escape_concat_path(p)));
    }
    let list_path = work.join("concat.txt");
    fs::write(&list_path, list)?;

    if let Some(parent) = out_file.parent() {
        fs::create_dir_all(parent).with_context(|| format!("создание {}", parent.display()))?;
    }
    let tmp_out = out_file.with_extension("tmp.mkv");
    let _ = fs::remove_file(&tmp_out);

    let mut mux = Command::new(ffmpeg_bin());
    mux.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
    ])
    .arg(&list_path)
    .arg("-i")
    .arg(input)
    .args(["-map", "0:v:0"]);
    if info.audio_streams > 0 {
        mux.args(["-map", "1:a?"]);
    }
    mux.args(["-map", "1:s?", "-map", "1:t?", "-c:v", "copy", "-c:a", "copy"]);
    let sub_codec = if info.subtitle_codecs.iter().any(|c| c == "mov_text") {
        "srt"
    } else {
        "copy"
    };
    mux.args(["-c:s", sub_codec, "-c:t", "copy", "-map_metadata", "1"])
        .arg(&tmp_out);

    let mux_out = mux.output().context("запуск ffmpeg для сборки MKV")?;
    if !mux_out.status.success() {
        let _ = fs::remove_file(&tmp_out);
        bail!(
            "сборка итогового файла не удалась: {}",
            String::from_utf8_lossy(&mux_out.stderr).trim()
        );
    }
    fs::rename(&tmp_out, out_file)
        .with_context(|| format!("переименование в {}", out_file.display()))?;

    // Убираем временные сегменты только после успешной сборки.
    let _ = fs::remove_dir_all(&work);

    progress(1.0, "Готово");
    let segments = completed.len();
    Ok(VideoOutcome {
        output: out_file.to_path_buf(),
        out_w,
        out_h,
        model: model_name,
        device,
        note: plan.note,
        segments,
        resumed_segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frame_rate_fraction() {
        let (fps, s) = parse_rate(Some("24000/1001")).unwrap();
        assert!((fps - 23.976).abs() < 0.01);
        assert_eq!(s, "24000/1001");
        assert!(parse_rate(Some("0/0")).is_none());
        assert!(parse_rate(Some("garbage")).is_none());
        assert!(parse_rate(None).is_none());
    }

    #[test]
    fn parses_idet_numbers_in_order() {
        let v = parse_idet_numbers(" Neither: 12 Top: 3 Bottom: 4");
        assert_eq!(v, vec![12, 3, 4]);
        let v = parse_idet_numbers(" TFF: 100 BFF: 2 Progressive: 50 Undetermined: 0");
        assert_eq!(v, vec![100, 2, 50, 0]);
        assert!(parse_idet_numbers("").is_empty());
    }

    #[test]
    fn escapes_windows_paths_for_concat() {
        let p = Path::new(r"D:\Anime\it's here\seg_00001.mkv");
        let s = escape_concat_path(p);
        // Разделители пути — прямые слэши; апостроф экранирован для concat-демуксера.
        assert_eq!(s, r"D:/Anime/it'\''s here/seg_00001.mkv");
        assert!(!s.contains(r"D:\"));
    }

    #[test]
    fn plans_filters_by_profile_and_tags() {
        let info = VideoInfo {
            width: 640,
            height: 480,
            fps: 23.976,
            fps_fraction: "24000/1001".to_string(),
            duration: 60.0,
            field_order: "progressive".to_string(),
            video_codec: "h264".to_string(),
            audio_streams: 1,
            subtitle_codecs: vec![],
            sar: None,
        };
        // Без анализа (несуществующий файл) — только denoise для старого аниме.
        let plan_old = plan_filters(Path::new("Z:\\nonexistent\\ep.mkv"), &info, VideoProfile::AnimeOld);
        assert!(plan_old.vf.contains("hqdn3d"));
        assert!(!plan_old.vf.contains("fieldmatch"));
        assert!((plan_old.fps_out - 23.976).abs() < 0.01);

        let plan_hd = plan_filters(Path::new("Z:\\nonexistent\\ep.mkv"), &info, VideoProfile::AnimeHd);
        assert!(plan_hd.vf.is_empty());

        let plan_live = plan_filters(Path::new("Z:\\nonexistent\\ep.mkv"), &info, VideoProfile::LiveAction);
        assert!(plan_live.vf.is_empty());

        let mut interlaced = info.clone();
        interlaced.field_order = "tt".to_string();
        let plan = plan_filters(Path::new("Z:\\nonexistent\\ep.mkv"), &interlaced, VideoProfile::LiveAction);
        assert!(plan.vf.contains("bwdif"));
        assert!(plan.note.contains("деинтерлейс"));
    }

    #[test]
    fn target_dims_for_480p_and_4k() {
        assert_eq!(target_dims(640, 480, VideoTarget::X2), (1280, 960));
        assert_eq!(target_dims(640, 480, VideoTarget::Uhd2160), (2880, 2160));
        // 854×480 — не точное 16:9 (1.779), поэтому ширина округляется до чётного: 3842.
        assert_eq!(target_dims(854, 480, VideoTarget::Uhd2160), (3842, 2160));
        assert_eq!(target_dims(853, 480, VideoTarget::Uhd2160), (3838, 2160));
        assert_eq!(target_dims(1920, 1080, VideoTarget::Uhd2160), (3840, 2160));
        assert_eq!(target_dims(1920, 1080, VideoTarget::P1080), (1920, 1080));
        assert_eq!(target_dims(1280, 720, VideoTarget::P1080), (1920, 1080));
        assert_eq!(target_dims(1440, 1080, VideoTarget::X2), (2880, 2160));
        // DVD 720×480 (SAR 8:9): пиксели ×4.5 → 3240×2160, SAR в метаданных даёт дисплей 2880×2160 (4:3).
        assert_eq!(target_dims(720, 480, VideoTarget::Uhd2160), (3240, 2160));
    }
}
