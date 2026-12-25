//! Видео-пайплайн: ffprobe/idet → фильтры (IVTC/деинтерлейс/denoise) → покадровый
//! апскейл через ONNX → кодирование HEVC Main 10 → мукс с аудио/сабами в MKV.
//! Обработка идёт сегментами с возможностью докачки (resume).

use crate::Cancelled;
use crate::config::{AnimeModel, AnimeOptions, Cleanup, MODEL_ANIME6B, Settings};
use crate::config::{MODEL_X2PLUS, MODEL_X4PLUS, VideoProfile, VideoTarget, anime_video_entry};
use crate::encoder::Encoder;
use crate::inference::ModelCache;
use crate::pipeline::RunControl;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::{self, JoinHandle};
use std::time::Instant;
mod sample;
mod stream;
mod temporal;
pub use sample::{Motion, SampleMode, SampleResult, sample_video, sample_with_mode};

#[derive(serde::Serialize, Clone)]
pub struct VideoOptions {
    pub anime: AnimeOptions,
    pub encoder: Encoder,
    pub profile: VideoProfile,
    pub preset: String,
    pub crf: u8,
    pub segment_secs: f64,
    /// Размер тайла; 0 — автоподбор под разрешение видео.
    pub tile: u32,
    /// Целевое разрешение (×2 / 1080p / 1440p / 4K).
    pub target: VideoTarget,
}

impl From<&Settings> for VideoOptions {
    fn from(s: &Settings) -> Self {
        Self {
            profile: s.video_profile,
            anime: if s.video_profile == VideoProfile::LiveAction {
                AnimeOptions::default()
            } else {
                s.anime
            },
            preset: s.video_quality.preset().into(),
            crf: s.video_quality.crf(),
            segment_secs: 60.0,
            tile: s.tile,
            target: s.video_target,
            encoder: if s.force_cpu {
                Encoder::X265
            } else {
                s.encoder
            },
        }
    }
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
    pub encoder: Encoder,
    pub frames: u64,
    pub elapsed: std::time::Duration,
    pub playback_fps: f64,
    pub fps: f64,
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    /// Абсолютный индекс потока в контейнере, для -map 0:<index>.
    pub stream_index: u64,
    /// Размер кадра после автоматического поворота FFmpeg.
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

/// GUI запускает несколько процессов на сегмент. Не открываем консоль поверх окна.
pub(crate) fn media_command(bin: std::ffi::OsString) -> Command {
    let mut command = Command::new(bin);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

// ---------------------------------------------------------------------------
// ffprobe
// ---------------------------------------------------------------------------

pub fn probe(input: &Path) -> Result<VideoInfo> {
    let output = media_command(ffprobe_bin())
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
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
    parse_probe(&v)
}

fn parse_probe(v: &Value) -> Result<VideoInfo> {
    let streams = v["streams"].as_array().context("нет списка потоков")?;
    // Предпочитаем основную дорожку, затем наибольшую площадь и первый индекс.
    let vs = streams
        .iter()
        .filter(|s| {
            s["codec_type"] == "video"
                && s["disposition"]["attached_pic"] != 1
                && s["disposition"]["timed_thumbnails"] != 1
        })
        .max_by_key(|s| {
            (
                s["disposition"]["default"] == 1,
                s["width"]
                    .as_u64()
                    .unwrap_or_default()
                    .saturating_mul(s["height"].as_u64().unwrap_or_default()),
                std::cmp::Reverse(s["index"].as_u64().unwrap_or(u64::MAX)),
            )
        })
        .ok_or_else(|| anyhow!("в файле нет видеопотока"))?;
    let stream_index = vs["index"].as_u64().context("нет индекса видеопотока")?;

    let mut width = vs["width"].as_u64().unwrap_or(0) as u32;
    let mut height = vs["height"].as_u64().unwrap_or(0) as u32;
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
    let mut sar = vs["sample_aspect_ratio"].as_str().and_then(|s| {
        let (n, d) = s.split_once(':')?;
        let n: u32 = n.trim().parse().ok()?;
        let d: u32 = d.trim().parse().ok()?;
        (n > 0 && d > 0 && n != d).then_some((n, d))
    });

    let rotation = vs["side_data_list"]
        .as_array()
        .and_then(|items| items.iter().find_map(|s| s["rotation"].as_f64()))
        .or_else(|| vs["tags"]["rotate"].as_str()?.parse::<f64>().ok())
        .unwrap_or_default();
    if (rotation.rem_euclid(180.0) - 90.0).abs() < 1.0 {
        std::mem::swap(&mut width, &mut height);
        sar = sar.map(|(n, d)| (d, n));
    }

    Ok(VideoInfo {
        stream_index,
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

fn detect_interlace(input: &Path, stream_index: u64) -> Option<InterlaceStats> {
    // Анализируем первые ~25 секунд: достаточно, чтобы поймать телесин.
    let output = media_command(ffmpeg_bin())
        .args([
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "info",
            "-t",
            "25",
            "-i",
        ])
        .arg(input)
        .args(["-map", &format!("0:{stream_index}")])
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
        if tokens[i].ends_with(':')
            && let Ok(n) = tokens[i + 1].parse::<u64>()
        {
            nums.push(n);
            i += 2;
            continue;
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

fn plan_filters(
    input: &Path,
    info: &VideoInfo,
    profile: VideoProfile,
    cleanup: Cleanup,
) -> FilterPlan {
    let mut chain: Vec<String> = Vec::new();
    let mut fps_out = info.fps;
    let mut fps_str = info.fps_fraction.clone();
    let mut note = String::new();

    let tagged_interlaced = matches!(info.field_order.as_str(), "tt" | "bb" | "tb" | "bt");
    let near_ntsc = (29.0..30.0).contains(&info.fps) || (59.0..60.0).contains(&info.fps);

    // Анализ idet запускаем для старого аниме (и для любых видео с неизвестным порядком полей).
    let mut stats: Option<InterlaceStats> = None;
    if (profile == VideoProfile::AnimeOld
        || info.field_order == "unknown"
        || info.field_order.is_empty())
        && info.fps >= 23.0
        && info.fps <= 60.5
    {
        stats = detect_interlace(input, info.stream_index);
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
        if rep_ratio > 0.05
            && near_ntsc
            && (profile == VideoProfile::AnimeOld || !tagged_interlaced)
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

    if profile != VideoProfile::LiveAction {
        let denoise = match cleanup {
            Cleanup::Auto => profile == VideoProfile::AnimeOld,
            Cleanup::Off => false,
            Cleanup::Light => true,
            Cleanup::Compressed => {
                chain.push("deblock=filter=weak:block=8".into());
                true
            }
        };
        if denoise {
            chain.push("hqdn3d=1.2:1.2:4:4".to_string());
            if !note.is_empty() {
                note.push_str(" • ");
            }
            note.push_str(if cleanup == Cleanup::Compressed {
                "блоки и шум"
            } else {
                "шумоподавление"
            });
        }
    }

    let vf = chain.join(",");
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
    fn finish(mut self) -> Result<()> {
        let status = self
            .child
            .wait()
            .inspect_err(|_| self.kill())
            .context("ошибка ожидания ffmpeg")?;
        let stderr = self.stderr_thread.join().unwrap_or_default();
        check_exit(status.success(), &stderr)
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn check_exit(success: bool, stderr: &str) -> Result<()> {
    if !success {
        bail!("ffmpeg завершился с ошибкой: {}", stderr.trim());
    }
    Ok(())
}

// Только EOF между кадрами означает нормальный конец потока.
fn read_frame(reader: &mut impl Read, frame: &mut [u8]) -> std::io::Result<bool> {
    let n = reader.read(frame)?;
    if n == 0 {
        return Ok(false);
    }
    reader.read_exact(&mut frame[n..])?;
    Ok(true)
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
    stream_index: u64,
    plan: &FilterPlan,
    start: f64,
    max_frames: usize,
) -> Result<Running> {
    let mut cmd = media_command(ffmpeg_bin());
    cmd.args(["-hide_banner", "-nostdin", "-loglevel", "error", "-xerror"]);
    if start > 0.001 {
        // Сохраняем декодированные кадры от предыдущего ключевого кадра.
        // fps:start_time=0 сам отбрасывает отрицательные PTS и может удержать
        // последний кадр до границы сегмента, если следующий придёт позже.
        cmd.args(["-ss", &format!("{start:.6}"), "-noaccurate_seek"]);
    }
    cmd.arg("-i")
        .arg(input)
        .args(["-map", &format!("0:{stream_index}")]);
    // rawvideo не передаёт PTS. Раскладываем кадры по времени до перехода
    // в RGB, с той же частотой, что у кодера, без второго пересчёта FFmpeg.
    let mut vf = plan.vf.clone();
    if !vf.is_empty() {
        vf.push(',');
    }
    vf.push_str(&format!("fps=fps={}:start_time=0:round=near", plan.fps_str));
    cmd.args(["-vf", &vf, "-fps_mode", "passthrough"]);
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
    opts: &VideoOptions,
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
    if opts.anime.sharpness > 0 {
        let amount = f32::from(opts.anime.sharpness.min(100)) * 0.008;
        vf.push_str(&format!(
            ",format=yuv420p10le,unsharp=5:5:{amount:.3}:5:5:0"
        ));
    }
    vf.push_str(&format!(",format={}", opts.encoder.pixel_format()));
    if let Some(s) = sar {
        vf.push_str(&format!(",setsar={s}"));
    }
    let mut cmd = media_command(ffmpeg_bin());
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
    ]);
    opts.encoder.configure(&mut cmd, &opts.preset, opts.crf);
    cmd.args([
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

fn work_dir_for(
    input: &Path,
    opts: &VideoOptions,
    plan: &FilterPlan,
    model: &str,
    device: &str,
    dimensions: (u32, u32),
) -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    let meta = fs::metadata(input)?;
    let entry = crate::config::manifest_entry(model).context("нет модели в манифесте")?;
    // Не читаем многогигабайтный исходник целиком при каждом старте.
    let key = serde_json::to_vec(&(
        env!("CARGO_PKG_VERSION"),
        input.canonicalize()?,
        meta.len(),
        meta.modified()?,
        opts,
        dimensions,
        &plan.vf,
        &plan.fps_str,
        model,
        &entry.sha256,
        device,
    ))?;
    let hash = crate::models::hex(&Sha256::digest(key));
    Ok(crate::config::work_dir().join(hash))
}

fn escape_concat_path(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    s.replace('\'', "'\\''")
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SegmentMeta {
    frames: u64,
    sha256: String,
}

fn read_seg_frames(meta: &Path, segment: &Path, limit: usize) -> Option<u64> {
    let saved: SegmentMeta = serde_json::from_slice(&fs::read(meta).ok()?).ok()?;
    if saved.frames == 0 || saved.frames > limit as u64 || fs::metadata(segment).ok()?.len() == 0 {
        return None;
    }
    (crate::models::sha256_file(segment).ok()? == saved.sha256).then_some(saved.frames)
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
    run_video(
        input,
        out_file,
        opts,
        cache,
        ctrl,
        on_download,
        progress,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_video(
    input: &Path,
    out_file: &Path,
    options: &VideoOptions,
    cache: &mut ModelCache,
    ctrl: &RunControl,
    on_download: &mut dyn FnMut(&str, u64, Option<u64>),
    progress: &mut dyn FnMut(f32, &str),
    sample: Option<(f64, usize)>,
) -> Result<VideoOutcome> {
    let mut resolved = options.clone();
    let opts = &mut resolved;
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
    if opts.profile == VideoProfile::LiveAction {
        opts.anime = AnimeOptions::default();
    }
    let plan = plan_filters(input, &info, opts.profile, opts.anime.cleanup);
    if !plan.note.is_empty() {
        log::info!("Фильтры видео: {} ({})", plan.note, plan.vf);
    }

    // Итоговые размеры (чётные — требование yuv420p): ×2 либо целевая высота (1080/1440/2160).
    let (out_w, out_h) = target_dims(info.width, info.height, opts.target);
    if let Some((at, count)) = sample {
        anyhow::ensure!(
            at.is_finite() && at >= 0.0 && at < info.duration,
            "позиция кадра должна быть от 0 до {:.2} с",
            info.duration
        );
        anyhow::ensure!((1..=600).contains(&count), "допустимо от 1 до 600 кадров");
    }
    if ctrl.is_cancelled() {
        return Err(Cancelled.into());
    }
    progress(0.015, "Проверка видеокодера");
    opts.encoder = opts
        .encoder
        .resolve(out_w, out_h, &plan.fps_str, &opts.preset, opts.crf)?;
    log::info!("HEVC: {}", opts.encoder.label());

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
        _ if opts.anime.model == AnimeModel::Detail => (MODEL_ANIME6B.to_owned(), 4),
        VideoProfile::AnimeOld | VideoProfile::AnimeHd => match anime_video_entry() {
            Some(e) => (e.file.clone(), e.scale.max(1)),
            None => (MODEL_X2PLUS.to_string(), 2u32),
        },
    };
    // Полный выход модели (может совпадать с целевым, быть вдвое больше для ×4→×2
    // или меньше цели — тогда после модели кадр дотягивается Lanczos до целевого размера).
    let big_w = info.width * model_scale;
    let big_h = info.height * model_scale;

    // Предпросмотр показывает последний кадр короткой истории. Бенчмарк
    // по-прежнему измеряет ровно запрошенное число кадров.
    let sample = match sample {
        Some((at, 1)) if opts.anime.deflicker > 0 => {
            let warm = ((at * plan.fps_out).floor() as usize).min(4);
            Some(((at - warm as f64 / plan.fps_out).max(0.0), warm + 1))
        }
        other => other,
    };
    let (k_frames, est_total_frames) = match sample {
        Some((_, n)) => (n, n as u64),
        None => (
            (opts.segment_secs * plan.fps_out).round().max(1.0) as usize,
            (info.duration * plan.fps_out).round().max(1.0) as u64,
        ),
    };
    let est_segments = est_total_frames.div_ceil(k_frames as u64) as usize;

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
    let work = if sample.is_some() {
        out_file
            .parent()
            .context("нет временного каталога")?
            .to_owned()
    } else {
        work_dir_for(input, opts, &plan, &model_name, &device, (out_w, out_h))?
    };
    fs::create_dir_all(&work).with_context(|| format!("создание {}", work.display()))?;

    let frame_bytes = info.width as usize * info.height as usize * 3;
    let mut meter = stream::Meter::default();
    let mut completed: Vec<(PathBuf, u64)> = Vec::new();
    let mut done_frames: u64 = 0;
    let mut resumed_segments = 0usize;
    let mut stabilizer = temporal::Stabilizer::new(opts.anime.deflicker);

    let report = |progress: &mut dyn FnMut(f32, &str),
                  done: u64,
                  seg_idx: usize,
                  total_segs: usize,
                  meter: &stream::Meter| {
        let frac = ((done as f32 / est_total_frames as f32) * 0.94 + 0.03).clamp(0.0, 0.97);
        let detail = format!(
            "{} • Сегмент {}/{} • кадров: {} из ~{}{}",
            opts.encoder.label(),
            (seg_idx + 1).min(total_segs),
            total_segs,
            done,
            est_total_frames,
            meter.eta(est_total_frames.saturating_sub(done))
        );
        progress(frac, &detail);
    };

    let started = Instant::now();
    let mut seg_idx = 0usize;
    loop {
        if seg_idx > est_segments {
            break;
        }
        if ctrl.is_cancelled() {
            return Err(Cancelled.into());
        }
        let seg_path = work.join(format!("seg_{seg_idx:05}.mkv"));
        let meta_path = work.join(format!("seg_{seg_idx:05}.json"));

        // Докачка: готовый сегмент с метаданными пропускаем.
        if let Some(n) = read_seg_frames(&meta_path, &seg_path, k_frames) {
            stabilizer.reset();
            done_frames += n;
            completed.push((seg_path, n));
            resumed_segments += 1;
            report(progress, done_frames, seg_idx, est_segments, &meter);
            if (n as usize) < k_frames {
                break;
            }
            seg_idx += 1;
            continue;
        }

        let start = sample.map_or(
            seg_idx as f64 * k_frames as f64 / plan.fps_out,
            |(at, _)| at,
        );
        if start >= info.duration - 0.002 && seg_idx > 0 {
            break;
        }

        let part_path = work.join(format!("seg_{seg_idx:05}.part.mkv"));
        let _ = fs::remove_file(&part_path);

        // Размер HEVC зависит от сцены. Проверяем место перед каждым сегментом.
        crate::resources::check_space(&work, 32 * crate::resources::MIB)?;
        let mut dec = spawn_decoder(input, info.stream_index, &plan, start, k_frames)
            .with_context(|| format!("запуск декодера (сегмент {seg_idx})"))?;
        let sar_str = info.sar.map(|(n, d)| format!("{n}/{d}"));
        // Три случая масштабирования кадра:
        //  - big == out: кадр модели идёт в кодер как есть;
        //  - big == out*2: уменьшение ×4→×2 в Rust (линейный свет, скринтон-безопасно);
        //  - иначе (например, 480p → 4K: модель дала ×4 = 1920p): кадр модели идёт в кодер,
        //    а доводку до целевого размера делает swscale ffmpeg (быстрее и многопоточно).
        let encoder_side_scale =
            !(big_w == out_w && big_h == out_h) && !(big_w == out_w * 2 && big_h == out_h * 2);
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
            opts,
            sar_str.as_deref(),
        )
        .inspect_err(|_| dec.kill())
        .with_context(|| format!("запуск кодера (сегмент {seg_idx})"))?;

        let transfer = stream::pump(
            &mut dec,
            &mut enc,
            frame_bytes,
            ctrl,
            &mut meter,
            |input, output| {
                let half = big_w == out_w * 2 && big_h == out_h * 2;
                up.upscale_into(
                    input,
                    (info.width as usize, info.height as usize),
                    (big_w as usize, big_h as usize),
                    half,
                    output,
                    &mut |_, _| Ok(()),
                )
                .context("апскейл кадра")?;
                stabilizer.apply(output);
                Ok(())
            },
            |n, meter| report(progress, done_frames + n, seg_idx, est_segments, meter),
        );
        let frames_done = match transfer {
            Ok(n) => n,
            Err(e) => {
                dec.kill();
                enc.kill();
                let _ = fs::remove_file(&part_path);
                return Err(e);
            }
        };
        let flush = Instant::now();
        let decoded = dec
            .finish()
            .with_context(|| format!("декодер, сегмент {}", seg_idx + 1));
        let encoded = enc
            .finish()
            .with_context(|| format!("кодер, сегмент {}", seg_idx + 1));
        meter.add_flush_time(flush.elapsed());
        if let Err(e) = decoded.and(encoded) {
            let _ = fs::remove_file(&part_path);
            return Err(e);
        }
        if frames_done == 0 {
            let _ = fs::remove_file(&part_path);
            break;
        }

        if ctrl.is_cancelled() {
            let _ = fs::remove_file(&part_path);
            return Err(Cancelled.into());
        }
        if sample.is_some() {
            let elapsed = started.elapsed();
            fs::rename(&part_path, out_file)?;
            return Ok(VideoOutcome {
                output: out_file.to_path_buf(),
                out_w,
                out_h,
                model: model_name,
                device: up.device.label().to_string(),
                note: plan.note,
                segments: 1,
                resumed_segments: 0,
                encoder: opts.encoder,
                frames: frames_done,
                elapsed,
                fps: frames_done as f64 / elapsed.as_secs_f64(),
                playback_fps: plan.fps_out,
            });
        }
        let meta = SegmentMeta {
            frames: frames_done,
            sha256: crate::models::sha256_file(&part_path)?,
        };
        fs::rename(&part_path, &seg_path)
            .with_context(|| format!("переименование сегмента {}", seg_path.display()))?;
        fs::write(&meta_path, serde_json::to_vec(&meta)?)?;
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
    let mut required = 0u64;
    for (segment, _) in &completed {
        required = required.saturating_add(fs::metadata(segment)?.len());
    }
    crate::resources::check_space(out_file, required)?;
    let tmp_out = out_file.with_extension("mkv.part");
    let _ = fs::remove_file(&tmp_out);

    let mut mux = media_command(ffmpeg_bin());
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
    mux.args([
        "-map", "1:s?", "-map", "1:t?", "-c:v", "copy", "-c:a", "copy",
    ]);
    let sub_codec = if info.subtitle_codecs.iter().any(|c| c == "mov_text") {
        "srt"
    } else {
        "copy"
    };
    mux.args(["-c:s", sub_codec, "-c:t", "copy", "-map_metadata", "1"])
        .args(["-f", "matroska"])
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
        device: up.device.label().to_string(),
        note: plan.note,
        segments,
        resumed_segments,
        encoder: opts.encoder,
        frames: total_in,
        elapsed: started.elapsed(),
        fps: meter.fps(),
        playback_fps: plan.fps_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_errors_and_partial_frames_are_not_eof() {
        assert!(check_exit(false, "").is_err());
        assert!(
            check_exit(false, "bad packet")
                .unwrap_err()
                .to_string()
                .contains("bad packet")
        );
        let mut frame = [0; 3];
        let mut stream = &b"abc"[..];
        assert!(read_frame(&mut stream, &mut frame).unwrap());
        assert_eq!(&frame, b"abc");
        assert!(!read_frame(&mut stream, &mut frame).unwrap());
        assert!(read_frame(&mut &b"ab"[..], &mut frame).is_err());
    }

    #[test]
    fn resume_depends_on_source_and_settings() {
        let path = std::env::temp_dir().join(format!("ie_source_{}.mp4", std::process::id()));
        fs::write(&path, b"first").unwrap();
        let mut opts = VideoOptions {
            anime: AnimeOptions::default(),
            encoder: Encoder::X265,
            profile: VideoProfile::AnimeHd,
            preset: "medium".into(),
            crf: 19,
            segment_secs: 60.0,
            tile: 0,
            target: VideoTarget::X2,
        };
        let plan = FilterPlan {
            vf: String::new(),
            fps_out: 24.0,
            fps_str: "24/1".into(),
            note: String::new(),
        };
        let key = |options: &VideoOptions| {
            work_dir_for(&path, options, &plan, MODEL_X2PLUS, "GPU", (1280, 960)).unwrap()
        };
        let original = key(&opts);
        assert_eq!(original, key(&opts));
        opts.anime.deflicker = 60;
        assert_ne!(original, key(&opts));
        opts.anime.deflicker = 0;
        opts.encoder = Encoder::Nvenc;
        assert_ne!(original, key(&opts));
        opts.encoder = Encoder::X265;
        opts.target = VideoTarget::Uhd2160;
        assert_ne!(original, key(&opts));
        opts.target = VideoTarget::X2;
        opts.crf = 18;
        assert_ne!(original, key(&opts));
        opts.crf = 19;
        fs::write(&path, b"replacement").unwrap();
        assert_ne!(original, key(&opts));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn resume_rejects_bad_segments_and_metadata() {
        let path = std::env::temp_dir().join(format!("ie_seg_{}.mkv", std::process::id()));
        let meta = path.with_extension("json");
        fs::write(&path, b"data").unwrap();
        let saved = SegmentMeta {
            frames: 10,
            sha256: crate::models::sha256_file(&path).unwrap(),
        };
        fs::write(&meta, serde_json::to_vec(&saved).unwrap()).unwrap();
        assert_eq!(read_seg_frames(&meta, &path, 10), Some(10));
        assert_eq!(read_seg_frames(&meta, &path, 9), None);
        fs::write(&path, b"oops").unwrap();
        assert_eq!(read_seg_frames(&meta, &path, 10), None);
        fs::write(&meta, b"1").unwrap();
        assert_eq!(read_seg_frames(&meta, &path, 10), None);
        fs::remove_file(meta).unwrap();
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn probe_ignores_covers_and_rotates_non_square_pixels() {
        let mut meta = serde_json::json!({
            "format": {"duration": "5.0"},
            "streams": [
                {"index":0, "codec_type":"video", "width":2048, "height":2048,
                 "disposition":{"default":1, "attached_pic":1}},
                {"index":1, "codec_type":"audio"},
                {"index":2, "codec_type":"video","width":1920,"height":1080, "avg_frame_rate":"24/1"},
                {"index":3, "codec_type":"video","width":720,"height":480,"avg_frame_rate":"30/1",
                 "disposition":{"default":1}, "sample_aspect_ratio":"8:9",
                 "side_data_list":[{"rotation":-90}]}
            ]
        });
        let info = parse_probe(&meta).unwrap();
        assert_eq!(info.stream_index, 3);
        assert_eq!((info.width, info.height), (480, 720));
        assert_eq!(info.sar, Some((9, 8)));
        assert_eq!(info.audio_streams, 1);
        meta["streams"][3]["side_data_list"] = serde_json::json!([]);
        meta["streams"][3]["tags"] = serde_json::json!({"rotate":"180"});
        let info = parse_probe(&meta).unwrap();
        assert_eq!((info.width, info.height), (720, 480));
        assert_eq!(info.sar, Some((8, 9)));
        meta["streams"][3]["disposition"]["default"] = serde_json::json!(0);
        assert_eq!(parse_probe(&meta).unwrap().stream_index, 2);
    }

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
            stream_index: 0,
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
        let plan_old = plan_filters(
            Path::new("Z:\\nonexistent\\ep.mkv"),
            &info,
            VideoProfile::AnimeOld,
            Cleanup::Auto,
        );
        assert!(plan_old.vf.contains("hqdn3d"));
        assert!(!plan_old.vf.contains("fieldmatch"));
        assert!((plan_old.fps_out - 23.976).abs() < 0.01);

        let plan_hd = plan_filters(
            Path::new("Z:\\nonexistent\\ep.mkv"),
            &info,
            VideoProfile::AnimeHd,
            Cleanup::Auto,
        );
        assert!(plan_hd.vf.is_empty());
        let compressed = plan_filters(
            Path::new("missing.mkv"),
            &info,
            VideoProfile::AnimeHd,
            Cleanup::Compressed,
        );
        assert!(compressed.vf.starts_with("deblock="));
        assert_eq!(compressed.vf.matches("hqdn3d").count(), 1);
        assert!(
            plan_filters(
                Path::new("missing.mkv"),
                &info,
                VideoProfile::AnimeOld,
                Cleanup::Off
            )
            .vf
            .is_empty()
        );

        let plan_live = plan_filters(
            Path::new("Z:\\nonexistent\\ep.mkv"),
            &info,
            VideoProfile::LiveAction,
            Cleanup::Compressed,
        );
        assert!(plan_live.vf.is_empty());

        let mut interlaced = info.clone();
        interlaced.field_order = "tt".to_string();
        let plan = plan_filters(
            Path::new("Z:\\nonexistent\\ep.mkv"),
            &interlaced,
            VideoProfile::LiveAction,
            Cleanup::Auto,
        );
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
