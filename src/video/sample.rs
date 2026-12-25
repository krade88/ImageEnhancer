//! Короткий прогон полного видеоконвейера без изменения очереди или кэша возобновления.
use super::{ModelCache, RunControl, Settings, VideoOptions, ffmpeg_bin, run_video};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct SampleResult {
    pub summary: String,
    pub image: Option<image::RgbImage>,
    pub motion: Option<Motion>,
}

#[derive(Clone, Copy)]
pub enum SampleMode {
    Frame,
    Motion,
    Benchmark(usize),
}

pub struct Motion {
    pub fps: f64,
    rgb: Vec<u8>,
}

impl Motion {
    pub const SIZE: [usize; 2] = [640, 360];
    const BYTES: usize = Self::SIZE[0] * Self::SIZE[1] * 3;
    pub fn frames(&self) -> usize {
        self.rgb.len() / Self::BYTES
    }
    pub fn frame(&self, n: usize) -> &[u8] {
        let start = (n % self.frames()) * Self::BYTES;
        &self.rgb[start..start + Self::BYTES]
    }

    fn decode(path: &Path, fps: f64) -> Result<Self> {
        // Ограничиваем память независимо от размера результата, учитываем SAR DVD.
        let output = super::media_command(ffmpeg_bin())
            .args(["-nostdin", "-v", "error", "-i"]).arg(path)
            .args(["-vf", "scale=w='max(1,round(min(640,360*dar)))':h='max(1,round(min(360,640/dar)))',setsar=1,pad=640:360:(ow-iw)/2:(oh-ih)/2",
                "-frames:v", "48", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .output().context("извлечение фрагмента")?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        ensure!(
            !output.stdout.is_empty() && output.stdout.len().is_multiple_of(Self::BYTES),
            "неполный фрагмент"
        );
        Ok(Self {
            rgb: output.stdout,
            fps,
        })
    }
}

struct Temporary(PathBuf);

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn sample_video(
    input: &Path,
    settings: &Settings,
    seconds: f64,
    frames: usize,
    ctrl: &RunControl,
    progress: &mut dyn FnMut(f32, &str),
) -> Result<SampleResult> {
    let mode = if frames == 1 {
        SampleMode::Frame
    } else {
        SampleMode::Benchmark(frames)
    };
    sample_with_mode(input, settings, seconds, mode, ctrl, progress)
}

pub fn sample_with_mode(
    input: &Path,
    settings: &Settings,
    seconds: f64,
    mode: SampleMode,
    ctrl: &RunControl,
    progress: &mut dyn FnMut(f32, &str),
) -> Result<SampleResult> {
    let frames = match mode {
        SampleMode::Frame => 1,
        SampleMode::Motion => 48,
        SampleMode::Benchmark(n) => {
            ensure!((2..=600).contains(&n), "допустимо от 2 до 600 кадров");
            n
        }
    };
    let dir = std::env::temp_dir().join(format!(
        "ie-sample-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    let temp = Temporary(dir);
    let path = temp.0.join("sample.mkv");
    let result = run_video(
        input,
        &path,
        &VideoOptions::from(settings),
        &mut ModelCache::new(!settings.force_cpu),
        ctrl,
        &mut |_, _, _| {},
        progress,
        Some((seconds, frames)),
    )?;
    let image = if frames == 1 {
        let output = super::media_command(ffmpeg_bin())
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(&path)
            .args(["-vf", &format!("select=eq(n\\,{})", result.frames - 1)])
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .output()
            .context("извлечение кадра")?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(
            image::RgbImage::from_raw(result.out_w, result.out_h, output.stdout)
                .context("неполный кадр предпросмотра")?,
        )
    } else {
        None
    };
    let mut summary = format!(
        "{}×{} • {} • {} • {} • {:.2} с",
        result.out_w,
        result.out_h,
        result.model.trim_end_matches(".onnx"),
        result.device,
        result.encoder.label(),
        result.elapsed.as_secs_f64()
    );
    let motion = if matches!(mode, SampleMode::Motion) {
        summary.push_str(&format!(
            " • {} кадр. • {:.2} кадр/с",
            result.frames, result.playback_fps
        ));
        Some(Motion::decode(&path, result.playback_fps)?)
    } else {
        None
    };
    if matches!(mode, SampleMode::Benchmark(_)) {
        summary.push_str(&format!(
            " • {} кадр. • {:.2} FPS",
            result.frames, result.fps
        ));
    }
    Ok(SampleResult {
        summary,
        image,
        motion,
    })
}
