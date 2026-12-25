use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=assets/icon.png");
    println!("cargo:rerun-if-changed=runtime/onnxruntime.dll");
    println!("cargo:rerun-if-changed=runtime/onnxruntime_providers_shared.dll");
    println!("cargo:rerun-if-changed=runtime/DirectML.dll");

    copy_runtime_dlls();

    // Иконка и метаданные exe (только Windows; ошибки rc.exe не валят сборку).
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "ImageEnhancer");
        res.set(
            "FileDescription",
            "ImageEnhancer - local photo and video upscaler",
        );
        res.set("LegalCopyright", "MIT License");
        res.set("FileVersion", env!("CARGO_PKG_VERSION"));
        res.set("ProductVersion", env!("CARGO_PKG_VERSION"));
        if let Err(e) = res.compile() {
            println!("cargo:warning=winresource: {e}");
        }
    }
}

/// Копирует onnxruntime.dll (DirectML-сборка) рядом с собранными бинарниками.
fn copy_runtime_dlls() {
    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return;
    };
    let out_dir = PathBuf::from(out_dir);
    // .../target/<profile>/build/<pkg>-<hash>/out -> .../target/<profile>
    let Some(profile_dir) = out_dir
        .ancestors()
        .find(|p| p.file_name().map(|n| n == "build").unwrap_or(false))
        .and_then(|p| p.parent())
    else {
        return;
    };
    for name in [
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
        "DirectML.dll",
    ] {
        let src = Path::new("runtime").join(name);
        if src.exists() {
            let dst = profile_dir.join(name);
            // Старая сборка ort могла оставить ссылку на DLL в общем кэше.
            // Заменяем саму ссылку, не перезаписывая внешний файл.
            if dst.is_symlink() {
                std::fs::remove_file(&dst).expect("не удалось удалить ссылку на DLL в target");
            }
            if let Err(e) = std::fs::copy(&src, &dst) {
                println!("cargo:warning=не удалось скопировать {name}: {e}");
            }
        }
    }
}
