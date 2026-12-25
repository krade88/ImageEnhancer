//! Выбор HEVC Main 10. Проверяем реальную запись кадра, а не только список кодеков.
use crate::video::ffmpeg_bin;
use anyhow::{Context, Result, bail};
use std::process::Command;

#[derive(
    Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize, clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum Encoder {
    Auto,
    Nvenc,
    Amf,
    Qsv,
    X265,
}

impl Encoder {
    pub const ALL: [Self; 5] = [Self::Auto, Self::Nvenc, Self::Amf, Self::Qsv, Self::X265];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Авто (GPU / CPU)",
            Self::Nvenc => "NVIDIA NVENC",
            Self::Amf => "AMD AMF",
            Self::Qsv => "Intel QSV",
            Self::X265 => "x265 (CPU)",
        }
    }

    pub(crate) fn pixel_format(self) -> &'static str {
        if self == Self::X265 {
            "yuv420p10le"
        } else {
            "p010le"
        }
    }

    pub(crate) fn configure(self, cmd: &mut Command, preset: &str, crf: u8) {
        let level = match preset {
            "fast" => 0,
            "slow" => 2,
            _ => 1,
        };
        let q = crf.to_string();
        cmd.args(["-pix_fmt", self.pixel_format(), "-profile:v", "main10"]);
        match self {
            Self::Auto => unreachable!("выберите кодер перед запуском"),
            Self::X265 => cmd.args([
                "-c:v",
                "libx265",
                "-preset",
                preset,
                "-crf",
                &q,
                "-x265-params",
                "log-level=error",
            ]),
            Self::Nvenc => cmd.args([
                "-c:v",
                "hevc_nvenc",
                "-preset",
                ["p3", "p5", "p7"][level],
                "-rc",
                "vbr",
                "-cq",
                &q,
                "-b:v",
                "0",
            ]),
            Self::Amf => cmd.args([
                "-c:v",
                "hevc_amf",
                "-quality",
                ["speed", "balanced", "quality"][level],
                "-rc",
                "cqp",
                "-qp_i",
                &q,
                "-qp_p",
                &q,
            ]),
            Self::Qsv => cmd.args(["-c:v", "hevc_qsv", "-preset", preset, "-global_quality", &q]),
        };
    }

    pub(crate) fn resolve(self, w: u32, h: u32, rate: &str, preset: &str, crf: u8) -> Result<Self> {
        if self == Self::X265 {
            return Ok(self);
        }
        for candidate in [Self::Nvenc, Self::Amf, Self::Qsv] {
            if self != Self::Auto && self != candidate {
                continue;
            }
            let mut cmd = crate::video::media_command(ffmpeg_bin());
            cmd.args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                &format!("color=size={w}x{h}:rate={rate}"),
                "-frames:v",
                "1",
            ]);
            candidate.configure(&mut cmd, preset, crf);
            let output = cmd
                .args(["-f", "null", "-"])
                .output()
                .context("проверка HEVC в ffmpeg")?;
            if output.status.success() {
                return Ok(candidate);
            }
            let error = String::from_utf8_lossy(&output.stderr);
            if self != Self::Auto {
                bail!(
                    "{} недоступен для {w}×{h}. Выберите Авто или x265. {}",
                    self.label(),
                    error.trim()
                );
            }
            log::debug!("{}: {}", candidate.label(), error.trim());
        }
        Ok(Self::X265)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoders_use_ten_bit_formats_and_quality() {
        for encoder in Encoder::ALL.into_iter().skip(1) {
            let mut cmd = Command::new("ffmpeg");
            encoder.configure(&mut cmd, "medium", 19);
            let args: Vec<_> = cmd.get_args().collect();
            for value in [encoder.pixel_format(), "19", "main10"] {
                assert!(args.iter().any(|s| *s == value));
            }
        }
    }
}
