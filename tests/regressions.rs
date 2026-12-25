//! Реальные файлы и CLI. Требуются FFmpeg, ONNX Runtime и базовые модели.
use image_enhancer::video::{ffmpeg_bin, ffprobe_bin};
use std::path::PathBuf;
use std::process::{Command, Output};

#[test]
#[ignore = "локальная Real-ESRGAN x2plus"]
fn pause_resume_and_cancel_between_photo_tiles() {
    use image_enhancer::config::Settings;
    use image_enhancer::pipeline::{EngineEvent, RunControl, collect_tasks, run_tasks};
    use std::sync::mpsc::{RecvTimeoutError, channel};
    use std::time::Duration;

    let dir = Fixture::new();
    let src = dir.0.join("photo.png");
    image::RgbImage::new(192, 160).save(&src).unwrap();
    let tasks = collect_tasks(&[src]);
    let out = &tasks[0].out_file;
    let settings = Settings {
        tile: 128,
        overwrite: true,
        ..Settings::default()
    };
    for cancel in [false, true] {
        let ctrl = RunControl::new();
        let (tx, rx) = channel();
        if cancel {
            std::fs::write(out, b"keep").unwrap();
        }
        let summary = std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let paused_once = std::cell::Cell::new(false);
                run_tasks(&tasks, &settings, &ctrl, &|event| {
                    if let EngineEvent::TaskProgress { fraction, .. } = event
                        && fraction > 0.12
                    {
                        if !paused_once.replace(true) {
                            ctrl.set_paused(true);
                        }
                        tx.send(fraction).unwrap();
                    }
                })
            });
            let first = rx.recv_timeout(Duration::from_secs(60));
            let next = rx.recv_timeout(Duration::from_millis(150));
            if cancel || first.is_err() {
                ctrl.cancel();
            }
            ctrl.set_paused(false);
            let summary = worker.join().unwrap();
            assert!(first.unwrap() < 0.92);
            assert_eq!(next, Err(RecvTimeoutError::Timeout));
            summary
        });
        assert_eq!(summary.cancelled, cancel);
        assert_eq!(summary.failed, 0);
        assert!(!out.with_extension("png.part").exists());
        if cancel {
            assert_eq!(summary.done, 0);
            assert_eq!(std::fs::read(out).unwrap(), b"keep");
        } else {
            assert_eq!(summary.done, 1);
            assert_eq!(image::image_dimensions(out).unwrap(), (384, 320));
        }
    }
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "ie-regression-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn run(&self, cmd: &mut Command) -> Output {
        let result = cmd.current_dir(&self.0).output().unwrap();
        assert!(
            result.status.success(),
            "{cmd:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        result
    }

    fn ffmpeg(&self, args: &[&str]) -> Vec<u8> {
        self.run(
            Command::new(ffmpeg_bin())
                .args(["-nostdin", "-v", "error"])
                .args(args),
        )
        .stdout
    }

    fn enhance(&self, args: &[&str]) {
        self.run(
            Command::new(env!("CARGO_BIN_EXE_ImageEnhancerCLI"))
                .env("IE_WORK_DIR", self.0.join("work"))
                .args([
                    "enhance",
                    "--video-profile",
                    "anime-hd",
                    "--anime-model",
                    "video",
                    "--video-target",
                    "x2",
                    "--encoder",
                    "x265",
                    "--cleanup",
                    "off",
                    "--deflicker",
                    "0",
                    "--sharpness",
                    "0",
                ])
                .args(args),
        );
    }

    fn probe(&self) -> serde_json::Value {
        let out = self.run(Command::new(ffprobe_bin()).args([
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            "enhanced/clip.mkv",
        ]));
        serde_json::from_slice(&out.stdout).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[ignore = "локальные FFmpeg и AnimeVideoV3"]
fn rotation_uses_display_dimensions() {
    let dir = Fixture::new();
    dir.ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=128x80:r=4:d=3",
        "-c:v",
        "libx264",
        "raw.mp4",
    ]);
    dir.ffmpeg(&[
        "-display_rotation",
        "90",
        "-i",
        "raw.mp4",
        "-c",
        "copy",
        "clip.mp4",
    ]);
    dir.enhance(&["clip.mp4", "--tile", "128"]);
    let stream = &dir.probe()["streams"][0];
    assert_eq!(stream["width"], 160);
    assert_eq!(stream["height"], 256);
    assert_eq!(stream["nb_read_frames"], "12");
}

#[test]
#[ignore = "локальные FFmpeg и AnimeVideoV3"]
fn default_track_is_used_for_probe_and_decode() {
    let dir = Fixture::new();
    dir.ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=red:s=64x48:r=2:d=2",
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=128x96:r=2:d=2",
        "-map",
        "0:v",
        "-map",
        "1:v",
        "-c:v",
        "libx264",
        "-disposition:v:0",
        "0",
        "-disposition:v:1",
        "default",
        "clip.mp4",
    ]);
    dir.enhance(&["clip.mp4", "--tile", "128"]);
    let meta = dir.probe();
    let stream = &meta["streams"][0];
    assert_eq!(stream["nb_read_frames"], "4");
    assert_eq!(stream["width"], 256);
    assert_eq!(stream["height"], 192);
    assert!(
        (meta["format"]["duration"]
            .as_str()
            .unwrap()
            .parse::<f64>()
            .unwrap()
            - 2.)
            .abs()
            < 0.05
    );
}

#[test]
#[ignore = "локальные FFmpeg и AnimeVideoV3"]
fn variable_frame_rate_preserves_cut_and_audio() {
    let dir = Fixture::new();
    dir.ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=white:s=128x80:r=4:d=60",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=60",
        "-vf",
        r"drawbox=color=black:t=fill:enable=gte(t\,30),select=lt(t\,30)+gte(t\,30)*not(mod(n\,4))",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-bf",
        "0",
        "-c:a",
        "aac",
        "clip.mp4",
    ]);
    dir.enhance(&["clip.mp4", "--tile", "128"]);
    let meta = dir.probe();
    assert_eq!(meta["streams"][1]["codec_type"], "audio");
    let video = &meta["streams"][0];
    let rate = image_enhancer::video::probe(&dir.0.join("clip.mp4"))
        .unwrap()
        .fps;
    let levels = dir.ffmpeg(&[
        "-i",
        "enhanced/clip.mkv",
        "-vf",
        "scale=1:1",
        "-pix_fmt",
        "gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-an",
        "-",
    ]);
    let cut = levels.iter().position(|v| *v < 64).unwrap() as f64 / rate;
    assert!((cut - 30.).abs() <= 1. / rate, "смена сцены в {cut} с");
    assert_eq!(video["nb_read_frames"], levels.len().to_string());
    assert!((levels.len() as f64 / rate - 59.25).abs() <= 1. / rate);
}

#[test]
#[ignore = "локальные FFmpeg и AnimeVideoV3"]
fn variable_rate_holds_last_frame_across_segment_boundary() {
    let dir = Fixture::new();
    dir.ffmpeg(&["-f","lavfi","-i","color=white:s=64x48:r=4:d=66",
        "-vf",r"drawbox=color=black:t=fill:enable=gte(t\,61),select=lt(t\,50)+gte(t\,50)*not(mod(n-4\,12))",
        "-fps_mode","vfr","-c:v","libx264","-bf","0","clip.mp4"]);
    dir.enhance(&["clip.mp4", "--tile", "128"]);
    let rate = image_enhancer::video::probe(&dir.0.join("clip.mp4"))
        .unwrap()
        .fps;
    let levels = dir.ffmpeg(&[
        "-i",
        "enhanced/clip.mkv",
        "-vf",
        "scale=1:1",
        "-pix_fmt",
        "gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-an",
        "-",
    ]);
    let cut = levels.iter().position(|v| *v < 64).unwrap() as f64 / rate;
    assert!((cut - 61.).abs() <= 1. / rate, "смена сцены в {cut} с");
}

#[test]
#[ignore = "локальная Real-ESRGAN x2plus"]
fn odd_tile_and_overwrite_preserve_the_second_photo() {
    let dir = Fixture::new();
    let sub = dir.0.join("enhanced");
    std::fs::create_dir(&sub).unwrap();
    let original = sub.join("still.png");
    image::RgbImage::new(128, 80)
        .save(dir.0.join("still.png"))
        .unwrap();
    image::RgbImage::new(64, 48).save(&original).unwrap();
    let bytes = std::fs::read(&original).unwrap();
    dir.enhance(&[
        "still.png",
        "enhanced/still.png",
        "--overwrite",
        "--photo-profile",
        "photo",
        "--photo-scale",
        "2",
        "--tile",
        "127",
    ]);
    assert_eq!(std::fs::read(original).unwrap(), bytes);
    assert_eq!(
        image::image_dimensions(sub.join("still (2).png")).unwrap(),
        (256, 160)
    );
    assert_eq!(
        image::image_dimensions(sub.join("enhanced/still.png")).unwrap(),
        (128, 96)
    );
}
