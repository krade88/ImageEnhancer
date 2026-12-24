#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod gui;

fn main() -> eframe::Result {
    // Логи пишем в файл кэша (у GUI-приложения нет консоли).
    let log_path = image_enhancer::config::cache_dir().join("ImageEnhancer.log");
    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut builder =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"));
    if let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        builder.target(env_logger::Target::Pipe(Box::new(file)));
    }
    let _ = builder.try_init();

    log::info!("=== Запуск ImageEnhancer ===");

    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_inner_size([1040.0, 780.0])
        .with_min_inner_size([860.0, 620.0])
        .with_title("ImageEnhancer");
    if let Some(icon) = load_icon() {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "ImageEnhancer",
        options,
        Box::new(|cc| Ok(Box::new(gui::App::new(cc)))),
    )
}

fn load_icon() -> Option<eframe::egui::IconData> {
    let img = image::load_from_memory(include_bytes!("../assets/icon.png"))
        .ok()?
        .into_rgba8();
    let (width, height) = img.dimensions();
    Some(eframe::egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}
