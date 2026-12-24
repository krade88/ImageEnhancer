//! Очередь задач, сбор файлов из путей/папок, общий раннер для GUI и CLI.

use crate::config::{Settings, MODEL_ANIME6B};
use crate::inference::ModelCache;
use crate::{photo, video, Cancelled};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskKind {
    Photo,
    Video,
}

impl TaskKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Photo => "ФОТО",
            Self::Video => "ВИДЕО",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Task {
    pub input: PathBuf,
    pub kind: TaskKind,
    pub out_dir: PathBuf,
    pub out_file: PathBuf,
}

const PHOTO_EXT: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"];
const VIDEO_EXT: &[&str] = &[
    "mp4", "mkv", "avi", "mov", "m4v", "webm", "wmv", "ts", "m2ts", "flv", "mpg", "mpeg", "ogv",
];

pub fn task_kind(path: &Path) -> Option<TaskKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if PHOTO_EXT.contains(&ext.as_str()) {
        Some(TaskKind::Photo)
    } else if VIDEO_EXT.contains(&ext.as_str()) {
        Some(TaskKind::Video)
    } else {
        None
    }
}

pub fn out_file_for(input: &Path, kind: TaskKind, out_dir: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    match kind {
        TaskKind::Video => out_dir.join(format!("{stem}.mkv")),
        TaskKind::Photo => {
            let ext = input
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| "png".to_string());
            out_dir.join(format!("{stem}.{ext}"))
        }
    }
}

/// Превращает список файлов/папок (drag-and-drop или аргументы CLI) в очередь задач.
/// Для файла результат кладётся в `<его папка>/enhanced/`; для папки — в
/// `<папка>/enhanced/<относительный путь>/`. Вложенные `enhanced` пропускаются.
pub fn collect_tasks(inputs: &[PathBuf]) -> Vec<Task> {
    let mut tasks = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push = |input: &Path, kind: TaskKind, out_dir: PathBuf, tasks: &mut Vec<Task>| {
        let key = input.to_string_lossy().to_ascii_lowercase();
        if !seen.insert(key) {
            return;
        }
        let out_file = out_file_for(input, kind, &out_dir);
        tasks.push(Task {
            input: input.to_path_buf(),
            kind,
            out_dir,
            out_file,
        });
    };

    for inp in inputs {
        if inp.is_file() {
            if let Some(kind) = task_kind(inp) {
                let parent = inp.parent().unwrap_or_else(|| Path::new("."));
                push(inp, kind, parent.join("enhanced"), &mut tasks);
            }
        } else if inp.is_dir() {
            let root_out = inp.join("enhanced");
            let walker = walkdir::WalkDir::new(inp)
                .follow_links(false)
                .into_iter()
                .filter_entry(|e| {
                    if e.depth() > 0 && e.file_type().is_dir() {
                        let name = e.file_name().to_string_lossy();
                        if name.eq_ignore_ascii_case("enhanced") || name.starts_with(".ie_tmp") {
                            return false;
                        }
                    }
                    true
                });
            let mut found: Vec<PathBuf> = Vec::new();
            for entry in walker.filter_map(|e| e.ok()) {
                if entry.file_type().is_file() && task_kind(entry.path()).is_some() {
                    found.push(entry.path().to_path_buf());
                }
            }
            found.sort();
            for path in found {
                let kind = task_kind(&path).expect("расширение проверено");
                let rel_dir = path
                    .parent()
                    .unwrap_or(inp)
                    .strip_prefix(inp)
                    .unwrap_or_else(|_| Path::new(""));
                let out_dir = root_out.join(rel_dir);
                push(&path, kind, out_dir, &mut tasks);
            }
        }
    }
    tasks
}

/// Управление выполнением: отмена и пауза.
#[derive(Clone, Default)]
pub struct RunControl {
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
}

impl RunControl {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
    pub fn set_paused(&self, paused: bool) {
        self.pause.store(paused, Ordering::SeqCst);
    }
    pub fn is_paused(&self) -> bool {
        self.pause.load(Ordering::SeqCst)
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

#[derive(Clone, Debug)]
pub enum EngineEvent {
    TaskStarted {
        idx: usize,
        input: PathBuf,
    },
    Download {
        idx: usize,
        file: String,
        downloaded: u64,
        total: Option<u64>,
    },
    TaskProgress {
        idx: usize,
        fraction: f32,
        detail: String,
    },
    TaskDone {
        idx: usize,
        skipped: bool,
        message: String,
        out_file: Option<PathBuf>,
    },
    TaskFailed {
        idx: usize,
        error: String,
    },
    Finished {
        done: usize,
        skipped: usize,
        failed: usize,
        cancelled: bool,
    },
}

#[derive(Clone, Debug, Default)]
pub struct RunSummary {
    pub done: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: bool,
    pub last_output: Option<PathBuf>,
}

/// Выполняет задачи последовательно в текущем потоке, отдавая события через `emit`.
pub fn run_tasks(
    tasks: &[Task],
    settings: &Settings,
    ctrl: &RunControl,
    emit: &dyn Fn(EngineEvent),
) -> RunSummary {
    let mut cache = ModelCache::new(!settings.force_cpu);
    let mut summary = RunSummary::default();

    for (idx, task) in tasks.iter().enumerate() {
        if ctrl.is_cancelled() {
            summary.cancelled = true;
            break;
        }
        emit(EngineEvent::TaskStarted {
            idx,
            input: task.input.clone(),
        });

        if task.out_file.exists() && !settings.overwrite {
            summary.skipped += 1;
            summary.last_output = Some(task.out_file.clone());
            emit(EngineEvent::TaskDone {
                idx,
                skipped: true,
                message: "уже существует — пропущено".to_string(),
                out_file: Some(task.out_file.clone()),
            });
            continue;
        }

        let result: anyhow::Result<String> = match task.kind {
            TaskKind::Photo => {
                let opts = photo::PhotoOptions::from_settings(settings);
                let mut progress = |f: f32, d: &str| {
                    emit(EngineEvent::TaskProgress {
                        idx,
                        fraction: f,
                        detail: d.to_string(),
                    })
                };
                let mut on_download = |file: &str, downloaded: u64, total: Option<u64>| {
                    emit(EngineEvent::Download {
                        idx,
                        file: file.to_string(),
                        downloaded,
                        total,
                    })
                };
                photo::process_photo(
                    &task.input,
                    &task.out_file,
                    &opts,
                    &mut cache,
                    &mut on_download,
                    &mut progress,
                )
                .map(|o| {
                    format!(
                        "{}×{} → {}×{} • {} • {}",
                        o.src_w,
                        o.src_h,
                        o.dst_w,
                        o.dst_h,
                        short_model(&o.model),
                        o.device
                    )
                })
            }
            TaskKind::Video => {
                let opts = video::VideoOptions {
                    profile: settings.video_profile,
                    preset: settings.video_quality.preset().to_string(),
                    crf: settings.video_quality.crf(),
                    // 60 с на сегмент: меньше перезапусков x265 и стабильнее rate-control,
                    // при этом докачка после прерывания теряет не больше минуты.
                    segment_secs: 60.0,
                    tile: settings.tile,
                    target: settings.video_target,
                };
                let mut progress = |f: f32, d: &str| {
                    emit(EngineEvent::TaskProgress {
                        idx,
                        fraction: f,
                        detail: d.to_string(),
                    })
                };
                let mut on_download = |file: &str, downloaded: u64, total: Option<u64>| {
                    emit(EngineEvent::Download {
                        idx,
                        file: file.to_string(),
                        downloaded,
                        total,
                    })
                };
                video::process_video(
                    &task.input,
                    &task.out_file,
                    &opts,
                    &mut cache,
                    ctrl,
                    &mut on_download,
                    &mut progress,
                )
                .map(|o| {
                    format!(
                        "→ {}×{} • {} • {} • {} сегм.{}",
                        o.out_w,
                        o.out_h,
                        short_model(&o.model),
                        o.device,
                        o.segments,
                        if o.resumed_segments > 0 {
                            format!(" (докачано {})", o.resumed_segments)
                        } else {
                            String::new()
                        }
                    )
                })
            }
        };

        match result {
            Ok(message) => {
                summary.done += 1;
                summary.last_output = Some(task.out_file.clone());
                emit(EngineEvent::TaskDone {
                    idx,
                    skipped: false,
                    message,
                    out_file: Some(task.out_file.clone()),
                });
            }
            Err(e) => {
                if e.downcast_ref::<Cancelled>().is_some() {
                    summary.cancelled = true;
                    emit(EngineEvent::TaskFailed {
                        idx,
                        error: "Отменено пользователем".to_string(),
                    });
                    break;
                }
                summary.failed += 1;
                log::error!("Ошибка обработки {}: {e:#}", task.input.display());
                emit(EngineEvent::TaskFailed {
                    idx,
                    error: format!("{e:#}"),
                });
            }
        }
    }

    emit(EngineEvent::Finished {
        done: summary.done,
        skipped: summary.skipped,
        failed: summary.failed,
        cancelled: summary.cancelled,
    });
    summary
}

fn short_model(file: &str) -> String {
    if file == MODEL_ANIME6B {
        "anime_6B".to_string()
    } else {
        file.trim_end_matches(".onnx").to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "ie_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn detects_kinds_by_extension() {
        assert_eq!(task_kind(Path::new("a/B.JPG")), Some(TaskKind::Photo));
        assert_eq!(task_kind(Path::new("ep.mkv")), Some(TaskKind::Video));
        assert_eq!(task_kind(Path::new("notes.txt")), None);
        assert_eq!(task_kind(Path::new("noext")), None);
    }

    #[test]
    fn builds_output_paths() {
        let dir = Path::new(r"D:\Anime\enhanced");
        assert_eq!(
            out_file_for(Path::new(r"D:\Anime\EP01.MKV"), TaskKind::Video, dir),
            PathBuf::from(r"D:\Anime\enhanced\EP01.mkv")
        );
        assert_eq!(
            out_file_for(Path::new(r"D:\Anime\photo.JPG"), TaskKind::Photo, dir),
            PathBuf::from(r"D:\Anime\enhanced\photo.jpg")
        );
    }

    #[test]
    fn collects_files_and_folders_with_structure() {
        let root = temp_root("collect");
        let season = root.join("Season1");
        fs::create_dir_all(season.join("sub")).unwrap();
        fs::write(season.join("ep01.mkv"), b"x").unwrap();
        fs::write(season.join("sub/pic.png"), b"x").unwrap();
        fs::write(season.join("readme.txt"), b"x").unwrap();
        // Вложенная enhanced должна игнорироваться.
        fs::create_dir_all(season.join("enhanced")).unwrap();
        fs::write(season.join("enhanced/old.png"), b"x").unwrap();

        let tasks = collect_tasks(&[season.clone(), season.join("ep01.mkv")]);
        // ep01 дублируется как файл и как часть папки — должен остаться один.
        assert_eq!(tasks.len(), 2, "{tasks:?}");

        let video = tasks.iter().find(|t| t.kind == TaskKind::Video).unwrap();
        assert_eq!(video.out_file, season.join("enhanced/ep01.mkv"));
        assert_eq!(video.out_dir, season.join("enhanced"));

        let photo = tasks.iter().find(|t| t.kind == TaskKind::Photo).unwrap();
        assert_eq!(photo.out_dir, season.join("enhanced/sub"));
        assert_eq!(photo.out_file, season.join("enhanced/sub/pic.png"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skipped_when_output_exists_and_not_overwrite() {
        let root = temp_root("skip");
        let input = root.join("pic.png");
        fs::write(&input, b"src").unwrap();
        let out_dir = root.join("enhanced");
        fs::create_dir_all(&out_dir).unwrap();
        let out = out_dir.join("pic.png");
        fs::write(&out, b"already").unwrap();

        let task = Task {
            input: input.clone(),
            kind: TaskKind::Photo,
            out_dir: out_dir.clone(),
            out_file: out.clone(),
        };
        let settings = Settings::default();
        let ctrl = RunControl::new();
        let summary = run_tasks(&[task], &settings, &ctrl, &|_| {});
        assert_eq!(summary.skipped, 1);
        assert_eq!(summary.done, 0);
        assert_eq!(fs::read(&out).unwrap(), b"already");

        // Отмена до старта: задача не выполняется.
        let ctrl2 = RunControl::new();
        ctrl2.cancel();
        let task2 = Task {
            input,
            kind: TaskKind::Photo,
            out_dir,
            out_file: root.join("enhanced/new.png"),
        };
        let s2 = run_tasks(&[task2], &settings, &ctrl2, &|_| {});
        assert!(s2.cancelled);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn control_flags_work() {
        let c = RunControl::new();
        assert!(!c.is_paused());
        assert!(!c.is_cancelled());
        c.set_paused(true);
        assert!(c.is_paused());
        c.set_paused(false);
        c.cancel();
        assert!(c.is_cancelled());
    }
}
