use super::{App, egui};
use image_enhancer::{config, resources};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Queue {
    pub inputs: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub positions: std::collections::BTreeMap<PathBuf, f64>,
}

impl Queue {
    pub fn path() -> PathBuf {
        config::cache_dir().join("queue.json")
    }
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        if !path.try_exists()? {
            return Ok(Self::default());
        }
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
    fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&tmp, serde_json::to_vec(self)?)?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Session {
    pub output: Option<PathBuf>,
    pub shutdown: bool,
    pub deadline: Option<Instant>,
    pub gpu: String,
    next_update: Option<Instant>,
    telemetry: Option<Receiver<Option<String>>>,
    free: Option<u64>,
}

impl Session {
    fn completed(&mut self, done: usize, failed: usize, cancelled: bool) {
        if std::mem::take(&mut self.shutdown) && done > 0 && failed == 0 && !cancelled {
            self.deadline = Some(Instant::now() + Duration::from_secs(60));
        }
    }

    fn poll(&mut self, ctx: &egui::Context, target: Option<&Path>) {
        ctx.request_repaint_after(Duration::from_secs(1));
        if let Some(rx) = &self.telemetry {
            match rx.try_recv() {
                Ok(data) => {
                    self.gpu = data.unwrap_or_default();
                    self.telemetry = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => self.telemetry = None,
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        let now = Instant::now();
        if self.telemetry.is_none() && self.next_update.is_none_or(|t| t <= now) {
            let (tx, rx) = mpsc::channel();
            self.telemetry = Some(rx);
            self.next_update = Some(now + Duration::from_secs(3));
            self.free = target.and_then(resources::free_space);
            std::thread::spawn(move || {
                let _ = tx.send(resources::gpu_status());
            });
        }
    }
}

impl App {
    pub(super) fn save_queue(&mut self) {
        let queue = Queue {
            inputs: self.inputs.clone(),
            output: self.session.output.clone(),
            positions: self
                .tasks
                .iter()
                .zip(&self.positions)
                .filter(|(_, t)| **t > 0.0)
                .map(|(task, t)| (task.input.clone(), *t))
                .collect(),
        };
        if let Err(e) = queue.save(&Queue::path()) {
            self.hint = format!("Не удалось сохранить очередь: {e}");
        }
    }

    pub(super) fn session_finished(&mut self, done: usize, failed: usize, cancelled: bool) {
        self.session.completed(done, failed, cancelled);
    }

    pub(super) fn poll_session(&mut self, ctx: &egui::Context) {
        let target = self.tasks.first().map(|t| t.out_dir.as_path());
        self.session.poll(ctx, target);
        if let Some(deadline) = self.session.deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let mut abort = false;
            egui::Window::new("Очередь завершена")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.heading(format!("Выключение ПК через {} с", remaining.as_secs() + 1));
                    ui.label("Сохраните открытые документы.");
                    abort = ui.button("Отменить выключение").clicked();
                });
            if abort || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.session.deadline = None;
                self.hint = "Выключение отменено".into();
            } else if remaining.is_zero() {
                self.session.deadline = None;
                if let Err(e) = shutdown() {
                    self.hint = format!("Выключение не выполнено: {e}");
                }
            }
        }
    }

    pub(super) fn output_controls(&mut self, ui: &mut egui::Ui) {
        let mut change = None;
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!self.running(), |ui| {
                if ui.button("Куда сохранить…").clicked()
                    && let Some(path) = rfd::FileDialog::new().pick_folder()
                {
                    change = Some(Some(path));
                }
                if self.session.output.is_some() && ui.button("Сбросить").clicked() {
                    change = Some(None);
                }
            });
            let desc = self
                .session
                .output
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "enhanced/ рядом с исходниками".to_owned());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(free) = self.session.free {
                    ui.label(format!("Свободно {:.1} ГиБ", free as f64 / 1073741824.0))
                        .on_hover_text("Диск первого результата в очереди");
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(&desc).truncate())
                        .on_hover_text(&desc);
                });
            });
        });
        if let Some(dest) = change {
            self.session.output = dest;
            self.session.next_update = None;
            self.hint.clear();
            self.rebuild_tasks();
            self.save_queue();
        }
    }
}

#[cfg(windows)]
fn shutdown() -> anyhow::Result<()> {
    use std::os::windows::process::CommandExt;
    let exe = PathBuf::from(
        std::env::var_os("SystemRoot").ok_or_else(|| anyhow::anyhow!("Нет SystemRoot"))?,
    )
    .join("System32/shutdown.exe");
    let status = std::process::Command::new(exe)
        .creation_flags(0x08000000)
        .args(["/s", "/t", "0"])
        .status()?;
    anyhow::ensure!(status.success(), "Windows: {status}");
    Ok(())
}
#[cfg(not(windows))]
fn shutdown() -> anyhow::Result<()> {
    anyhow::bail!("Доступно только в Windows")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_success_arms_one_shot_countdown() {
        for (done, failed, cancelled, expected) in [
            (1, 0, false, true),
            (0, 0, false, false),
            (1, 1, false, false),
            (1, 0, true, false),
        ] {
            let mut session = Session {
                shutdown: true,
                ..Default::default()
            };
            session.completed(done, failed, cancelled);
            assert_eq!(session.deadline.is_some(), expected);
            assert!(!session.shutdown);
        }
    }

    #[test]
    fn restore_paths_positions_and_empty_queue() {
        let file = std::env::temp_dir().join(format!("ie-queue-{}.json", std::process::id()));
        let path = PathBuf::from("Папка/тест 01.mkv");
        let q = Queue {
            inputs: vec![path.clone()],
            output: Some("out".into()),
            positions: [(path.clone(), 3.5)].into(),
        };
        q.save(&file).unwrap();
        let restored = Queue::load(&file).unwrap();
        assert_eq!(restored.inputs, q.inputs);
        assert_eq!(restored.positions[&path], 3.5);
        assert_eq!(restored.output, q.output);
        Queue::default().save(&file).unwrap();
        assert!(Queue::load(&file).unwrap().inputs.is_empty());
        std::fs::remove_file(file).unwrap();
    }
}
