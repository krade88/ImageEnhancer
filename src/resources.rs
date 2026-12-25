//! Свободное место на томе и необязательные показатели NVIDIA.
use anyhow::{Result, ensure};
use std::path::Path;

pub const MIB: u64 = 1024 * 1024;

#[cfg(windows)]
pub fn free_space(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let absolute = std::path::absolute(path).ok()?;
    let dir = absolute.ancestors().find(|p| p.is_dir())?;
    let name: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: name is a live NUL-terminated UTF-16 path, free is a writable u64.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            name.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free)
}

#[cfg(not(windows))]
pub fn free_space(_: &Path) -> Option<u64> {
    None
}

pub fn check_space(path: &Path, bytes: u64) -> Result<()> {
    if let Some(free) = free_space(path) {
        ensure!(
            free >= bytes,
            "Мало места в {}. Доступно {} МиБ, требуется минимум {} МиБ",
            path.display(),
            free / MIB,
            bytes.div_ceil(MIB)
        );
    }
    Ok(())
}

pub fn gpu_status() -> Option<String> {
    let path = std::path::PathBuf::from(std::env::var_os("SystemRoot")?)
        .join("System32")
        .join("nvidia-smi.exe");
    if !path.is_file() {
        return None;
    }
    let output = crate::video::media_command(path.into_os_string())
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
            "--id=0",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    format_gpu(std::str::from_utf8(&output.stdout).ok()?)
}

fn format_gpu(csv: &str) -> Option<String> {
    let parts: Vec<_> = csv.trim().split(',').map(str::trim).collect();
    let [name, load, used, total, temp] = parts.as_slice() else {
        return None;
    };
    let temp = temp.parse::<f32>().ok()?;
    Some(format!(
        "{} • GPU {}% • VRAM {} / {} МиБ • {:.0} °C",
        name.trim_start_matches("NVIDIA GeForce "),
        load,
        used,
        total,
        temp
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_telemetry() {
        assert_eq!(
            format_gpu("NVIDIA GeForce RTX 4070, 9, 1087, 12282, 45.54\n").unwrap(),
            "RTX 4070 • GPU 9% • VRAM 1087 / 12282 МиБ • 46 °C"
        );
        assert!(format_gpu("N/A").is_none());
    }
    #[cfg(windows)]
    #[test]
    fn checks_space_before_creating_directory() {
        let path = std::env::temp_dir().join("ie-missing-output/folder");
        assert!(free_space(&path).is_some());
        assert!(check_space(&path, u64::MAX).is_err());
    }
}
