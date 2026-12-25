use super::{RunControl, Settings, egui};
use image_enhancer::video::{Motion, SampleMode, SampleResult, sample_with_mode};
use std::path::Path;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::{Duration, Instant};

enum Event {
    Progress(f32, String),
    Done(anyhow::Result<SampleResult>),
}

#[derive(Default)]
pub(super) struct Trial {
    rx: Option<Receiver<Event>>,
    pub ctrl: RunControl,
    pub progress: f32,
    pub detail: String,
    title: String,
    visible: bool,
    image: Option<egui::TextureHandle>,
    motion: Option<Motion>,
    start_time: Option<Instant>,
    index: usize,
    drawn: Option<usize>,
    zoom: bool,
}

impl Trial {
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    pub fn start(&mut self, input: &Path, settings: &Settings, seconds: f64, mode: SampleMode) {
        let path = input.to_owned();
        let settings = settings.clone();
        let (tx, rx) = channel();
        let ctrl = RunControl::new();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let kind = match mode {
            SampleMode::Frame => "Предпросмотр",
            SampleMode::Motion => "В движении",
            SampleMode::Benchmark(_) => "Бенчмарк",
        };
        *self = Self {
            rx: Some(rx),
            ctrl: ctrl.clone(),
            title: format!("{kind} • {name} • {seconds:.1} с"),
            detail: "Подготовка видео".into(),
            ..Default::default()
        };
        std::thread::spawn(move || {
            let result =
                sample_with_mode(&path, &settings, seconds, mode, &ctrl, &mut |p, text| {
                    let _ = tx.send(Event::Progress(p, text.to_owned()));
                });
            let _ = tx.send(Event::Done(result));
        });
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        while let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(Event::Progress(p, text)) => {
                    self.progress = p;
                    self.detail = text;
                    continue;
                }
                Ok(Event::Done(Ok(sample))) => {
                    self.detail = sample.summary;
                    self.motion = sample.motion;
                    self.start_time = self.motion.as_ref().map(|_| Instant::now());
                    if let Some(mut rgb) = sample.image {
                        let max = ctx.input(|i| i.max_texture_side) as u32;
                        if rgb.width().max(rgb.height()) > max {
                            rgb = image::DynamicImage::ImageRgb8(rgb)
                                .thumbnail(max, max)
                                .into_rgb8();
                        }
                        let size = [rgb.width() as usize, rgb.height() as usize];
                        self.image = Some(ctx.load_texture(
                            "Кадр",
                            egui::ColorImage::from_rgb(size, &rgb),
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                }
                Ok(Event::Done(Err(e))) => self.detail = format!("{e:#}"),
                Err(TryRecvError::Disconnected) => {
                    self.detail = "Поток обработки завершился с ошибкой".into()
                }
                Err(TryRecvError::Empty) => break,
            }
            self.rx = None;
            self.visible = !self.ctrl.is_cancelled();
        }
        if !self.visible {
            return;
        }
        let bounds = ctx.content_rect().size() * 0.84;
        let mut close = false;
        egui::Window::new(&self.title)
            .id(egui::Id::unique("trial_result"))
            .open(&mut self.visible)
            .resizable(false)
            .collapsible(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(bounds.x);
                ui.horizontal_wrapped(|ui| {
                    ui.strong(&self.detail);
                    if self.image.is_some() && self.motion.is_none() {
                        ui.toggle_value(&mut self.zoom, "100%");
                    }
                    close = ui.button("Закрыть").clicked();
                });
                if let Some(clip) = &self.motion {
                    let fps = clip.fps.clamp(1.0, 120.0);
                    if let Some(start) = self.start_time {
                        self.index = (start.elapsed().as_secs_f64() * fps) as usize % clip.frames();
                        ctx.request_repaint_after(Duration::from_secs_f64(0.5 / fps));
                    }
                    ui.horizontal(|ui| {
                        if self.start_time.is_some() {
                            if ui.button("Пауза").clicked() {
                                self.start_time = None;
                            }
                        } else if ui.button("Продолжить").clicked() {
                            self.start_time = Instant::now()
                                .checked_sub(Duration::from_secs_f64(self.index as f64 / fps));
                        }
                        if ui
                            .add(
                                egui::Slider::new(&mut self.index, 0..=clip.frames() - 1)
                                    .show_value(false),
                            )
                            .changed()
                        {
                            self.start_time = None;
                        }
                        ui.label(format!("{} / {}", self.index + 1, clip.frames()));
                    });
                    if self.drawn != Some(self.index) {
                        let image =
                            egui::ColorImage::from_rgb(Motion::SIZE, clip.frame(self.index));
                        if let Some(texture) = &mut self.image {
                            texture.set(image, egui::TextureOptions::LINEAR);
                        } else {
                            self.image = Some(ctx.load_texture(
                                "Фрагмент",
                                image,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                        self.drawn = Some(self.index);
                    }
                }
                if let Some(texture) = &self.image {
                    let native = texture.resolution_vec2() / ctx.pixels_per_point();
                    let fit = (bounds.x / native.x)
                        .min((bounds.y - 96.0) / native.y)
                        .min(1.0);
                    if self.zoom {
                        egui::ScrollArea::both()
                            .max_width(bounds.x)
                            .max_height(bounds.y - 60.0)
                            .show(ui, |ui| {
                                ui.image((texture.id(), native));
                            });
                    } else {
                        ui.image((texture.id(), native * fit));
                    }
                }
            });
        if close || !self.visible {
            self.visible = false;
            self.image = None;
            self.motion = None;
        }
    }
}
