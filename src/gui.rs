//! Графический интерфейс (egui/eframe): drag-and-drop, очередь, настройки, прогресс.

use eframe::egui;
use egui::{Color32, RichText};
use image_enhancer::config::{PhotoProfile, Settings, VideoProfile, VideoQuality, VideoTarget};
use image_enhancer::models;
use image_enhancer::pipeline::{
    collect_tasks, run_tasks, EngineEvent, RunControl, RunSummary, Task, TaskKind,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::Duration;

const COL_ACCENT: Color32 = Color32::from_rgb(86, 156, 255);
const COL_OK: Color32 = Color32::from_rgb(110, 210, 130);
const COL_WARN: Color32 = Color32::from_rgb(235, 195, 95);
const COL_ERR: Color32 = Color32::from_rgb(245, 115, 115);
const COL_VIDEO: Color32 = Color32::from_rgb(190, 140, 255);
const COL_PHOTO: Color32 = Color32::from_rgb(110, 200, 220);

enum TaskStatus {
    Queued,
    Running { fraction: f32, detail: String },
    Done { skipped: bool, message: String },
    Failed(String),
}

struct Engine {
    rx: Receiver<EngineEvent>,
    ctrl: RunControl,
    join: Option<JoinHandle<()>>,
}

pub struct App {
    settings: Settings,
    inputs: Vec<PathBuf>,
    tasks: Vec<Task>,
    statuses: Vec<TaskStatus>,
    engine: Option<Engine>,
    summary: Option<RunSummary>,
    last_output: Option<PathBuf>,
    hint: String,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let settings = Settings::load();
        Self {
            settings,
            inputs: Vec::new(),
            tasks: Vec::new(),
            statuses: Vec::new(),
            engine: None,
            summary: None,
            last_output: None,
            hint: String::new(),
        }
    }

    fn rebuild_tasks(&mut self) {
        self.tasks = collect_tasks(&self.inputs);
        self.statuses = (0..self.tasks.len()).map(|_| TaskStatus::Queued).collect();
        self.summary = None;
    }

    fn add_inputs(&mut self, paths: Vec<PathBuf>) {
        if self.engine.is_some() {
            self.hint = "Идёт обработка — дождитесь окончания или нажмите «Отмена», чтобы добавить файлы.".into();
            return;
        }
        let mut added = 0usize;
        for p in paths {
            if !p.exists() {
                continue;
            }
            let key = p.to_string_lossy().to_ascii_lowercase();
            if !self
                .inputs
                .iter()
                .any(|x| x.to_string_lossy().to_ascii_lowercase() == key)
            {
                self.inputs.push(p);
                added += 1;
            }
        }
        let _ = added;
        self.rebuild_tasks();
        self.hint.clear();
    }

    fn clear_inputs(&mut self) {
        if self.engine.is_some() {
            return;
        }
        self.inputs.clear();
        self.tasks.clear();
        self.statuses.clear();
        self.summary = None;
        self.hint.clear();
    }

    fn start(&mut self) {
        if self.engine.is_some() {
            return;
        }
        if self.tasks.is_empty() {
            self.hint = "Список пуст: перетащите фото, папки или видеофайлы в окно.".into();
            return;
        }
        self.statuses = (0..self.tasks.len()).map(|_| TaskStatus::Queued).collect();
        self.summary = None;
        self.hint.clear();
        let _ = self.settings.save();

        let ctrl = RunControl::new();
        let (tx, rx) = mpsc::channel::<EngineEvent>();
        let tasks = self.tasks.clone();
        let settings = self.settings.clone();
        let thread_ctrl = ctrl.clone();
        let handle = std::thread::spawn(move || {
            run_tasks(&tasks, &settings, &thread_ctrl, &|ev| {
                let _ = tx.send(ev);
            });
        });
        self.engine = Some(Engine {
            rx,
            ctrl,
            join: Some(handle),
        });
    }

    fn poll_events(&mut self) {
        let mut events: Vec<EngineEvent> = Vec::new();
        if let Some(engine) = &self.engine {
            while let Ok(ev) = engine.rx.try_recv() {
                events.push(ev);
            }
        }
        let mut finished = false;

        for ev in events {
            match ev {
                EngineEvent::TaskStarted { idx, .. } => {
                    if let Some(s) = self.statuses.get_mut(idx) {
                        *s = TaskStatus::Running {
                            fraction: 0.0,
                            detail: "Запуск…".to_string(),
                        };
                    }
                }
                EngineEvent::Download {
                    idx,
                    downloaded,
                    total,
                    ..
                } => {
                    let detail = match total {
                        Some(t) if t > 0 => format!(
                            "Загрузка модели: {:.0}% ({} из {} МБ)",
                            downloaded as f64 * 100.0 / t as f64,
                            downloaded / 1_048_576,
                            t / 1_048_576
                        ),
                        _ => format!("Загрузка модели: {:.1} МБ", downloaded as f64 / 1_048_576.0),
                    };
                    if let Some(TaskStatus::Running { detail: d, .. }) = self.statuses.get_mut(idx)
                    {
                        *d = detail;
                    }
                }
                EngineEvent::TaskProgress {
                    idx,
                    fraction,
                    detail,
                } => {
                    if let Some(s) = self.statuses.get_mut(idx) {
                        if matches!(s, TaskStatus::Running { .. }) {
                            *s = TaskStatus::Running { fraction, detail };
                        }
                    }
                }
                EngineEvent::TaskDone {
                    idx,
                    skipped,
                    message,
                    out_file,
                } => {
                    if let Some(s) = self.statuses.get_mut(idx) {
                        *s = TaskStatus::Done { skipped, message };
                    }
                    if let Some(o) = out_file {
                        self.last_output = Some(o);
                    }
                }
                EngineEvent::TaskFailed { idx, error } => {
                    if let Some(s) = self.statuses.get_mut(idx) {
                        *s = TaskStatus::Failed(error);
                    }
                }
                EngineEvent::Finished {
                    done,
                    skipped,
                    failed,
                    cancelled,
                } => {
                    self.summary = Some(RunSummary {
                        done,
                        skipped,
                        failed,
                        cancelled,
                        last_output: self.last_output.clone(),
                    });
                    finished = true;
                }
            }
        }

        if finished {
            if let Some(mut engine) = self.engine.take() {
                if let Some(join) = engine.join.take() {
                    let _ = join.join();
                }
            }
        }
    }

    fn handle_drop(&mut self, ui: &egui::Ui) {
        let dropped: Vec<PathBuf> = ui.ctx().input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if !dropped.is_empty() {
            self.add_inputs(dropped);
        }
    }

    fn running(&self) -> bool {
        self.engine.is_some()
    }

    fn paused(&self) -> bool {
        self.engine.as_ref().map(|e| e.ctrl.is_paused()).unwrap_or(false)
    }

    fn overall_progress(&self) -> f32 {
        if self.tasks.is_empty() {
            return 0.0;
        }
        let mut sum = 0f32;
        for s in &self.statuses {
            sum += match s {
                TaskStatus::Queued => 0.0,
                TaskStatus::Running { fraction, .. } => fraction.clamp(0.0, 1.0),
                TaskStatus::Done { .. } | TaskStatus::Failed(_) => 1.0,
            };
        }
        (sum / self.tasks.len() as f32).clamp(0.0, 1.0)
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_events();
        self.handle_drop(ui);
        // Применяем светлую/тёмную тему ОС, но с нашим акцентом.
        ui.ctx().set_visuals(egui::Visuals::light());

        if self.running() {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }

        let hovering = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());

        // ----- Верхняя панель: заголовок и настройки -----
        egui::Panel::top("header_panel").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("ImageEnhancer").size(24.0).strong().color(COL_ACCENT));
                ui.label(
                    RichText::new("улучшение качества фото и видео • локально, без интернета (кроме загрузки моделей)")
                        .weak(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let ready = models::all_models_ready();
                    if ready {
                        ui.colored_label(COL_OK, "Модели: загружены");
                    } else {
                        let total_mb: u64 = image_enhancer::config::manifest()
                            .iter()
                            .map(|e| e.size)
                            .sum::<u64>()
                            / 1_048_576;
                        ui.colored_label(
                            COL_WARN,
                            format!("Модели: скачаются при первом запуске (~{total_mb} МБ)"),
                        );
                    }
                });
            });
            ui.add_space(4.0);

            let mut changed = false;
            egui::Grid::new("settings_grid")
                .num_columns(2)
                .spacing([16.0, 8.0])
                .show(ui, |ui| {
                    // Фото
                    ui.label(RichText::new("Фото:").strong());
                    ui.horizontal(|ui| {
                        changed |= combo_enum(
                            ui,
                            "photo_profile",
                            &mut self.settings.photo_profile,
                            &PhotoProfile::all().map(|p| (p, p.label())),
                            280.0,
                        );
                        ui.label("Масштаб:");
                        for scale in [2u32, 4u32] {
                            if ui
                                .selectable_value(
                                    &mut self.settings.photo_scale,
                                    scale,
                                    format!("×{scale}"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        }
                        ui.separator();
                        ui.add_enabled(
                            false,
                            egui::Checkbox::new(&mut self.settings.face_restore, "Улучшать лица"),
                        )
                        .on_disabled_hover_text(
                            "Восстановление лиц (GFPGAN) появится в одном из следующих обновлений",
                        );
                    });
                    ui.end_row();

                    // Видео
                    ui.label(RichText::new("Видео:").strong());
                    ui.horizontal(|ui| {
                        changed |= combo_enum(
                            ui,
                            "video_profile",
                            &mut self.settings.video_profile,
                            &VideoProfile::all().map(|p| (p, p.label())),
                            250.0,
                        );
                        ui.label("Цель:");
                        changed |= combo_enum(
                            ui,
                            "video_target",
                            &mut self.settings.video_target,
                            &VideoTarget::all().map(|t| (t, t.label())),
                            150.0,
                        );
                        ui.label("Качество:");
                        changed |= combo_enum(
                            ui,
                            "video_quality",
                            &mut self.settings.video_quality,
                            &VideoQuality::all().map(|q| (q, q.label())),
                            235.0,
                        );
                    });
                    ui.end_row();

                    // Дополнительно
                    ui.label(RichText::new("Дополнительно:").strong());
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(&mut self.settings.overwrite, "Перезаписывать готовые файлы")
                            .changed()
                        {
                            changed = true;
                        }
                        if ui
                            .checkbox(&mut self.settings.force_cpu, "Считать на CPU (без GPU)")
                            .changed()
                        {
                            changed = true;
                        }
                    });
                    ui.end_row();
                });
            if changed {
                let _ = self.settings.save();
            }
            ui.label(
                RichText::new("Цель по умолчанию для видео: ×2 от исходника. Результаты — в папке enhanced/ рядом с исходниками.")
                    .small()
                    .weak(),
            );
            ui.add_space(6.0);
        });

        // ----- Нижняя панель: прогресс и управление -----
        let overall = self.overall_progress();
        let total = self.tasks.len();
        let overall_text = if let Some(s) = &self.summary {
            if s.cancelled {
                format!("Отменено: готово {}, пропущено {}, ошибок {}", s.done, s.skipped, s.failed)
            } else {
                format!("Готово: {}, пропущено {}, ошибок {}", s.done, s.skipped, s.failed)
            }
        } else if total == 0 {
            "Нет задач".to_string()
        } else {
            format!("{:.0}% • файлов: {}", overall * 100.0, total)
        };

        egui::Panel::bottom("bottom_panel").show(ui, |ui| {
            ui.add_space(6.0);
            ui.add(
                egui::ProgressBar::new(overall)
                    .desired_width(ui.available_width())
                    .text(overall_text.clone()),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if !self.running() {
                    let can_start = !self.tasks.is_empty();
                    if ui
                        .add_enabled(can_start, egui::Button::new(RichText::new("Старт").strong()))
                        .clicked()
                    {
                        self.start();
                    }
                    if ui
                        .add_enabled(can_start, egui::Button::new("Очистить список"))
                        .clicked()
                    {
                        self.clear_inputs();
                    }
                } else {
                    let paused = self.paused();
                    if ui
                        .button(if paused { "Продолжить" } else { "Пауза" })
                        .clicked()
                    {
                        if let Some(e) = &self.engine {
                            e.ctrl.set_paused(!paused);
                        }
                    }
                    if ui.button("Отмена").clicked() {
                        if let Some(e) = &self.engine {
                            e.ctrl.cancel();
                        }
                    }
                }

                if ui
                    .add_enabled(
                        self.last_output.is_some(),
                        egui::Button::new("Открыть папку результатов"),
                    )
                    .clicked()
                {
                    if let Some(p) = self.last_output.as_ref().and_then(|f| f.parent()) {
                        let _ = opener::open(p);
                    }
                }

                if !self.hint.is_empty() {
                    ui.colored_label(COL_WARN, &self.hint);
                }
            });
            ui.add_space(6.0);
        });

        // ----- Центральная область: зона перетаскивания и очередь -----
        egui::CentralPanel::default().show(ui, |ui| {
            if hovering {
                ui.add_space(4.0);
                ui.colored_label(
                    COL_ACCENT,
                    RichText::new("Отпустите файлы или папки здесь, чтобы добавить их в очередь").strong(),
                );
                ui.add_space(4.0);
            }

            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!self.running(), egui::Button::new("Добавить файлы…"))
                    .clicked()
                {
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter(
                            "Фото и видео",
                            &[
                                "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "mp4", "mkv",
                                "avi", "mov", "m4v", "webm", "wmv", "ts", "m2ts", "flv", "mpg",
                                "mpeg", "ogv",
                            ],
                        )
                        .pick_files()
                    {
                        self.add_inputs(files);
                    }
                }
                if ui
                    .add_enabled(!self.running(), egui::Button::new("Добавить папку…"))
                    .clicked()
                {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.add_inputs(vec![dir]);
                    }
                }
                if !self.tasks.is_empty() && !self.running() {
                    ui.label(
                        RichText::new(format!(
                            "В очереди: {} (фото: {}, видео: {})",
                            self.tasks.len(),
                            self.tasks.iter().filter(|t| t.kind == TaskKind::Photo).count(),
                            self.tasks.iter().filter(|t| t.kind == TaskKind::Video).count()
                        ))
                        .weak(),
                    );
                }
            });
            ui.add_space(6.0);

            if self.tasks.is_empty() {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("Перетащите сюда фото, папки или видеофайлы")
                            .size(20.0)
                            .strong(),
                    );
                    ui.add_space(8.0);
                    ui.label("Или нажмите «Добавить файлы…» / «Добавить папку…».");
                    ui.label("Серии и папки обрабатываются целиком; готовые файлы — в enhanced/ рядом с исходниками.");
                    ui.label("Оригиналы не изменяются.");
                });
                return;
            }

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for i in 0..self.tasks.len() {
                        let task = &self.tasks[i];
                        let status = &self.statuses[i];
                        let (badge, badge_color) = match task.kind {
                            TaskKind::Photo => ("ФОТО", COL_PHOTO),
                            TaskKind::Video => ("ВИДЕО", COL_VIDEO),
                        };
                        let file_name = task
                            .input
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| task.input.display().to_string());
                        let display_dir = task
                            .input
                            .parent()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default();
                        let out_name = task
                            .out_file
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default();

                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(badge).strong().color(badge_color));
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(&file_name).strong());
                                        ui.label(RichText::new(format!("→ enhanced/{out_name}")).weak().small());
                                    });
                                    ui.label(RichText::new(&display_dir).weak().small());
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| match status {
                                        TaskStatus::Queued => {
                                            ui.label(RichText::new("в очереди").weak());
                                        }
                                        TaskStatus::Running { fraction, .. } => {
                                            ui.label(
                                                RichText::new(format!("{:.0}%", fraction * 100.0))
                                                    .strong()
                                                    .color(COL_ACCENT),
                                            );
                                        }
                                        TaskStatus::Done { skipped, .. } => {
                                            if *skipped {
                                                ui.colored_label(COL_WARN, "пропущено");
                                            } else {
                                                ui.colored_label(
                                                    COL_OK,
                                                    RichText::new("готово").strong(),
                                                );
                                            }
                                        }
                                        TaskStatus::Failed(_) => {
                                            ui.colored_label(COL_ERR, RichText::new("ошибка").strong());
                                        }
                                    },
                                );
                            });

                            match status {
                                TaskStatus::Running { fraction, detail } => {
                                    ui.add_space(2.0);
                                    ui.add(
                                        egui::ProgressBar::new(*fraction)
                                            .desired_width(ui.available_width())
                                            .show_percentage(),
                                    );
                                    ui.label(RichText::new(detail).small().weak());
                                }
                                TaskStatus::Done { skipped: _, message } => {
                                    ui.label(RichText::new(message).small().weak());
                                }
                                TaskStatus::Failed(err) => {
                                    ui.colored_label(COL_ERR, RichText::new(err).small());
                                }
                                TaskStatus::Queued => {}
                            }
                        });
                        ui.add_space(4.0);
                    }
                });
        });
    }
}

fn combo_enum<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    id: &str,
    current: &mut T,
    options: &[(T, &'static str)],
    width: f32,
) -> bool {
    let mut changed = false;
    let selected_text = options
        .iter()
        .find(|(v, _)| v == current)
        .map(|(_, l)| *l)
        .unwrap_or("");
    egui::ComboBox::from_id_salt(id)
        .selected_text(selected_text)
        .width(width)
        .show_ui(ui, |ui| {
            for (value, label) in options {
                if ui.selectable_value(current, *value, *label).changed() {
                    changed = true;
                }
            }
        });
    changed
}
