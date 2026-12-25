//! Сквозная проверка CLI с локальными моделями, FFmpeg и ONNX Runtime.
use std::process::Command;

#[test]
#[ignore = "требуются ffmpeg, ffprobe и модель animevideov3"]
fn video_preview_benchmark_and_segments() {
    let dir = std::env::temp_dir().join(format!(
        "ie-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let status = Command::new(image_enhancer::video::ffmpeg_bin())
        .current_dir(&dir)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x80:rate=2:duration=62",
            "-c:v",
            "libx264",
            "clip.mp4",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let run = |extra: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_ImageEnhancerCLI"))
            .current_dir(&dir)
            .env("IE_WORK_DIR", dir.join("work"))
            .args([
                "enhance",
                "clip.mp4",
                "--video-profile",
                "anime-hd",
                "--video-target",
                "x2",
                "--encoder",
                "x265",
                "--tile",
                "128",
            ])
            .args(extra)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    };
    run(&["--preview", "frame.png", "--at", "3.5"]);
    assert_eq!(
        image::image_dimensions(dir.join("frame.png")).unwrap(),
        (256, 160)
    );
    assert!(run(&["--benchmark", "8"]).contains("FPS"));
    use image_enhancer::config::{Settings, VideoProfile};
    use image_enhancer::video::{SampleMode, sample_with_mode};
    let mut settings = Settings {
        video_profile: VideoProfile::AnimeHd,
        encoder: image_enhancer::encoder::Encoder::X265,
        tile: 128,
        ..Default::default()
    };
    settings.anime.deflicker = 60;
    let sample = sample_with_mode(
        &dir.join("clip.mp4"),
        &settings,
        1.0,
        SampleMode::Motion,
        &image_enhancer::pipeline::RunControl::new(),
        &mut |_, _| {},
    )
    .unwrap();
    let clip = sample.motion.unwrap();
    assert_eq!(clip.frames(), 48);
    assert_eq!(clip.fps, 2.0);
    assert_eq!(clip.frame(0), clip.frame(48));
    assert_ne!(clip.frame(0), clip.frame(1));
    assert!(!dir.join("enhanced").exists());
    run(&[
        "--preview",
        "filtered.png",
        "--deflicker",
        "60",
        "--at",
        "3.5",
        "--cleanup",
        "compressed",
        "--sharpness",
        "15",
    ]);
    assert_eq!(
        image::image_dimensions(dir.join("filtered.png")).unwrap(),
        (256, 160)
    );
    assert!(run(&["--deflicker", "60", "--output-dir", "result"]).contains("2 сегм."));
    let o = Command::new(image_enhancer::video::ffprobe_bin())
        .current_dir(&dir)
        .args([
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,pix_fmt,width,height",
            "-of",
            "json",
            "result/clip.mkv",
        ])
        .output()
        .unwrap();
    assert!(o.status.success());
    let meta: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let stream = &meta["streams"][0];
    assert_eq!(stream["nb_read_frames"], "124");
    assert_eq!(stream["width"], 256);
    assert_eq!(stream["height"], 160);
    assert_eq!(stream["pix_fmt"], "yuv420p10le");
    std::fs::remove_dir_all(dir).unwrap();
}
