//! Графический интерфейс (egui/eframe): drag-and-drop, очередь, настройки, прогресс.

use eframe::egui;
mod trial;
mod workspace;
use egui::{Color32, RichText};
use image_enhancer::config::{
    AnimeModel, Cleanup, PhotoProfile, Settings, VideoProfile, VideoQuality, VideoTarget,
};
use image_enhancer::encoder::Encoder;
use image_enhancer::models;
use image_enhancer::pipeline::{
    EngineEvent, RunControl, RunSummary, Task, TaskKind, collect_tasks_to, run_tasks,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::Duration;

const COL_ACCENT: Color32 = Color32::from_rgb(25, 92, 182);
const COL_OK: Color32 = Color32::from_rgb(19, 118, 75);
const COL_WARN: Color32 = Color32::from_rgb(146, 86, 5);
const COL_ERR: Color32 = Color32::from_rgb(178, 37, 46);
const COL_VIDEO: Color32 = Color32::from_rgb(112, 62, 165);
const COL_PHOTO: Color32 = Color32::from_rgb(5, 107, 130);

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

#[derive(Default)]
pub struct App {
    session: workspace::Session,
    settings: Settings,
    trial: trial::Trial,
    positions: Vec<f64>,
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
        cc.egui_ctx.set_visuals(egui::Visuals::light());
        let mut app = Self {
            settings: Settings::load(),
            ..Self::default()
        };
        match workspace::Queue::load(&workspace::Queue::path()) {
            Ok(saved) => {
                app.inputs = saved.inputs;
                app.session.output = saved.output;
                app.rebuild_tasks();
                for (task, pos) in app.tasks.iter().zip(&mut app.positions) {
                    if let Some(value) = saved.positions.get(&task.input) {
                        *pos = *value;
                    }
                }
            }
            Err(e) => app.hint = format!("Очередь не загружена: {e}"),
        }
        app
    }

    fn rebuild_tasks(&mut self) {
        let positions: std::collections::HashMap<_, _> = self
            .tasks
            .iter()
            .zip(&self.positions)
            .map(|(task, pos)| (task.input.clone(), *pos))
            .collect();
        self.tasks =
            collect_tasks_to(&self.inputs, self.session.output.as_deref()).unwrap_or_else(|e| {
                self.hint = e.to_string();
                Vec::new()
            });
        let missing = self.inputs.iter().filter(|p| !p.exists()).count();
        if missing > 0 {
            self.hint = format!("Недоступно путей: {missing}. Проверьте подключение диска.");
        }
        self.positions = self
            .tasks
            .iter()
            .map(|task| positions.get(&task.input).copied().unwrap_or_default())
            .collect();
        self.statuses = (0..self.tasks.len()).map(|_| TaskStatus::Queued).collect();
        self.summary = None;
    }

    fn add_inputs(&mut self, paths: Vec<PathBuf>) {
        if self.running() {
            self.hint =
                "Идёт обработка — дождитесь окончания или нажмите «Отмена», чтобы добавить файлы."
                    .into();
            return;
        }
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
            }
        }
        self.hint.clear();
        self.rebuild_tasks();
        self.save_queue();
    }

    fn clear_inputs(&mut self) {
        if self.running() {
            return;
        }
        self.inputs.clear();
        self.session.shutdown = false;
        self.tasks.clear();
        self.positions.clear();
        self.last_output = None;
        self.statuses.clear();
        self.summary = None;
        self.hint.clear();
        self.save_queue();
    }

    fn start(&mut self) {
        if self.running() {
            return;
        }
        if self.tasks.is_empty() {
            self.hint = "Список пуст: перетащите фото, папки или видеофайлы в окно.".into();
            return;
        }
        self.statuses = (0..self.tasks.len()).map(|_| TaskStatus::Queued).collect();
        self.summary = None;
        self.hint.clear();
        self.save_queue();
        if let Err(e) = self.settings.save() {
            self.hint = format!("Настройки не сохранены: {e}");
        }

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
                    if let Some(s) = self.statuses.get_mut(idx)
                        && matches!(s, TaskStatus::Running { .. })
                    {
                        *s = TaskStatus::Running { fraction, detail };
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
                    // Отмена может прийти уже во время записи последнего файла.
                    let cancelled =
                        cancelled || self.engine.as_ref().is_some_and(|e| e.ctrl.is_cancelled());
                    self.session_finished(
                        done,
                        failed,
                        cancelled || self.inputs.iter().any(|p| !p.exists()),
                    );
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

        if finished
            && let Some(mut engine) = self.engine.take()
            && let Some(join) = engine.join.take()
        {
            let _ = join.join();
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
        self.engine.is_some() || self.trial.busy() || self.session.deadline.is_some()
    }

    fn paused(&self) -> bool {
        self.engine
            .as_ref()
            .map(|e| e.ctrl.is_paused())
            .unwrap_or(false)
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
        self.show(ui);
    }
}

impl App {
    fn show(&mut self, ui: &mut egui::Ui) {
        self.poll_events();
        self.poll_session(ui.ctx());
        self.handle_drop(ui);
        self.trial.show(ui.ctx());

        if self.running() {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }

        let hovering = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());

        // ----- Верхняя панель: заголовок и настройки -----
        egui::Panel::top("header_panel").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(concat!("ImageEnhancer ", env!("CARGO_PKG_VERSION")))
                        .size(23.0)
                        .strong()
                        .color(COL_ACCENT),
                );
                ui.add(egui::Label::new(&self.session.gpu).truncate()).on_hover_text(&self.session.gpu);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let ready = models::all_models_ready();
                    if ready {
                        ui.colored_label(COL_OK, "Модели: загружены");
                    } else {
                        ui.colored_label(
                            COL_WARN,
                            "Модели загружаются по мере надобности",
                        );
                    }
                });
            });
            ui.add_space(4.0);

            let mut changed = false;
            ui.add_enabled_ui(!self.running(), |ui| {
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
                                215.0,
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
                                120.0,
                            );
                        });
                        ui.end_row();

                        if self.settings.video_profile != VideoProfile::LiveAction {
                            let anime = &mut self.settings.anime;
                            ui.label(RichText::new("Аниме").strong());
                            ui.horizontal(|ui| {
                                changed |= combo_enum(ui, "anime_model", &mut anime.model, &[
                                    (AnimeModel::Video, "AnimeVideoV3 · быстро"),
                                    (AnimeModel::Detail, "Anime 6B · детали")
                                ], 215.0);
                                ui.label("Очистка");
                                changed |= combo_enum(ui, "anime_cleanup", &mut anime.cleanup, &[
                                    (Cleanup::Auto,"Авто"), (Cleanup::Off,"Выкл."),
                                    (Cleanup::Light,"Мягкая"),(Cleanup::Compressed,"Блоки и шум")
                                ],150.0);
                                if ui.button("Сбросить настройки аниме").clicked() {
                                    *anime = Default::default();
                                    changed = true;
                                }
                            });
                            ui.end_row();
                            ui.label(RichText::new("Фильтры").strong());
                            ui.horizontal(|ui| {
                                ui.label("Подавление мерцания");
                                changed |= ui.add(egui::Slider::new(&mut anime.deflicker,0..=100).suffix("%"))
                                    .on_hover_text("Начните с 60%. Фильтр сглаживает небольшие изменения цвета между кадрами. 0% отключает его.").changed();
                                ui.label("Резкость");
                                changed |= ui.add(egui::Slider::new(&mut anime.sharpness,0..=100).suffix("%"))
                                    .on_hover_text("Усиливает контуры после масштабирования. Для тонких линий попробуйте 10–20%.").changed();
                            });
                            ui.end_row();
                        }
                        ui.label(RichText::new("Кодер HEVC").strong());
                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(!self.settings.force_cpu, |ui| {
                                changed |= combo_enum(
                                    ui,
                                    "encoder",
                                    &mut self.settings.encoder,
                                    &Encoder::ALL.map(|e| (e, e.label())),
                                    215.0,
                                );
                            });
                            ui.label(if self.settings.force_cpu {
                                "Только x265 на CPU"
                            } else {
                                "Авто проверяет NVENC, AMF и QSV. Резервный кодер — x265."
                            });
                        });
                        ui.end_row();
                        ui.label(RichText::new("Дополнительно:").strong());
                        ui.horizontal(|ui| {
                            if ui
                                .checkbox(
                                    &mut self.settings.overwrite,
                                    "Перезаписывать готовые файлы",
                                )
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
            });
            if changed {
                let _ = self.settings.save();
            }
            self.output_controls(ui);
            ui.add_space(6.0);
        });

        // ----- Нижняя панель: прогресс и управление -----
        let overall = if self.trial.busy() {
            self.trial.progress
        } else {
            self.overall_progress()
        };
        let total = self.tasks.len();
        let overall_text = if self.trial.busy() {
            self.trial.detail.clone()
        } else if let Some(s) = &self.summary {
            if s.cancelled {
                format!(
                    "Отменено: готово {}, пропущено {}, ошибок {}",
                    s.done, s.skipped, s.failed
                )
            } else {
                format!(
                    "Готово: {}, пропущено {}, ошибок {}",
                    s.done, s.skipped, s.failed
                )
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
                        .add_enabled(
                            can_start,
                            egui::Button::new(RichText::new("Старт").strong()),
                        )
                        .clicked()
                    {
                        self.start();
                    }
                    if ui
                        .add_enabled(
                            !self.inputs.is_empty(),
                            egui::Button::new("Очистить список"),
                        )
                        .clicked()
                    {
                        self.clear_inputs();
                    }
                } else if self.session.deadline.is_some() {
                    ui.label("Ожидание выключения");
                } else if self.trial.busy() {
                    if ui.button("Отменить пробу").clicked() {
                        self.trial.ctrl.cancel();
                    }
                } else {
                    let paused = self.paused();
                    if ui
                        .button(if paused {
                            "Продолжить"
                        } else {
                            "Пауза"
                        })
                        .clicked()
                        && let Some(e) = &self.engine
                    {
                        e.ctrl.set_paused(!paused);
                    }
                    if ui.button("Отмена").clicked()
                        && let Some(e) = &self.engine
                    {
                        e.ctrl.cancel();
                    }
                }

                if ui
                    .add_enabled(
                        self.last_output.is_some(),
                        egui::Button::new("Открыть папку результатов"),
                    )
                    .clicked()
                    && let Some(p) = self.last_output.as_ref().and_then(|f| f.parent())
                {
                    let _ = opener::open(p);
                }

                if cfg!(windows) && !self.trial.busy() && self.session.deadline.is_none() {
                    ui.checkbox(&mut self.session.shutdown, "Выключить ПК после обработки")
                        .on_hover_text(
                            "Только для этой очереди. После успеха будет 60 секунд на отмену.",
                        );
                }
            });
            if !self.hint.is_empty() {
                ui.colored_label(COL_WARN, &self.hint);
            }
            ui.add_space(6.0);
        });

        // ----- Центральная область: зона перетаскивания и очередь -----
        let mut position_changed = false;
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
                    && let Some(files) = rfd::FileDialog::new()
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
                if ui
                    .add_enabled(!self.running(), egui::Button::new("Добавить папку…"))
                    .clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.add_inputs(vec![dir]);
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
                        let idle = !self.running();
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
                                    ui.set_max_width((ui.available_width() - 112.0).max(100.0));
                                    ui.add(egui::Label::new(RichText::new(&file_name).strong()).truncate())
                                        .on_hover_text(&file_name);
                                    ui.add(egui::Label::new(RichText::new(format!("Результат: enhanced/{out_name}")).weak()).truncate())
                                        .on_hover_text(task.out_file.display().to_string());
                                    ui.add(egui::Label::new(&display_dir).truncate()).on_hover_text(&display_dir);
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
                            if task.kind == TaskKind::Video {
                                ui.add_enabled_ui(idle, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Позиция");
                                        let value = ui.add(egui::DragValue::new(&mut self.positions[i])
                                            .range(0.0..=864000.0).speed(0.5).suffix(" с"));
                                        position_changed |= value.drag_stopped() || value.lost_focus()
                                            || (value.changed() && !value.dragged());
                                        use image_enhancer::video::SampleMode;
                                        for (label, mode) in [("Предпросмотр", SampleMode::Frame), ("В движении · 48 кадров", SampleMode::Motion), ("Бенчмарк • 30 кадров", SampleMode::Benchmark(30))] {
                                            if ui.button(label).clicked() {
                                                self.trial.start(&task.input, &self.settings, self.positions[i], mode);
                                            }
                                        }
                                    });
                                });
                            }
                            match status {
                                TaskStatus::Running { fraction, detail } => {
                                    ui.add_space(2.0);
                                    ui.add(
                                        egui::ProgressBar::new(*fraction)
                                            .desired_width(ui.available_width())
                                            .show_percentage(),
                                    );
                                    ui.label(detail);
                                }
                                TaskStatus::Done { skipped: _, message } => {
                                    ui.label(message);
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
        if position_changed {
            self.save_queue();
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_during_final_write_disarms_shutdown() {
        let mut app = App::default();
        let (tx, rx) = mpsc::channel();
        let ctrl = RunControl::new();
        app.session.shutdown = true;
        app.engine = Some(Engine {
            rx,
            ctrl: ctrl.clone(),
            join: None,
        });
        tx.send(EngineEvent::Finished {
            done: 1,
            skipped: 0,
            failed: 0,
            cancelled: false,
        })
        .unwrap();
        ctrl.cancel();
        app.poll_events();
        assert!(app.summary.unwrap().cancelled);
        assert!(app.session.deadline.is_none());
        assert!(!app.session.shutdown);
    }

    #[test]
    fn draw_anime_controls_and_queue_at_minimum_size() {
        let mut app = App::default();
        app.tasks.push(Task {
            input: "series.mp4".into(),
            out_dir: "enhanced".into(),
            out_file: "enhanced/series.mkv".into(),
            kind: TaskKind::Video,
        });
        app.positions.push(0.);
        app.statuses.push(TaskStatus::Queued);
        app.session.gpu = "RTX 4070 • GPU 73% • VRAM 2300 / 12282 МиБ • 65 °C".to_string();
        let ctx = egui::Context::default();
        for profile in VideoProfile::all() {
            app.settings.video_profile = profile;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(860., 620.),
                    )),
                    ..Default::default()
                },
                |ui| app.show(ui),
            );
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
        }
    }
}
