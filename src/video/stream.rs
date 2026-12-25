//! Параллельное чтение, обработка и запись. Буферы возвращаются по обратным каналам.
use super::{Running, read_frame};
use crate::{Cancelled, pipeline::RunControl};
use anyhow::{Context, Result, anyhow};
use std::io::Write;
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Meter {
    frames: u64,
    elapsed: Duration,
}

impl Meter {
    pub fn add_flush_time(&mut self, duration: Duration) {
        self.elapsed += duration;
    }

    pub fn fps(&self) -> f64 {
        self.frames as f64 / self.elapsed.as_secs_f64().max(0.000001)
    }

    pub fn eta(&self, remaining: u64) -> String {
        if self.frames == 0 {
            return String::new();
        }
        let seconds = (remaining as f64 / self.fps()).ceil() as u64;
        format!(
            " • {:.2} FPS • осталось ~{:02}:{:02}:{:02}",
            self.fps(),
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        )
    }
}

pub(super) fn pump(
    dec: &mut Running,
    enc: &mut Running,
    input_bytes: usize,
    ctrl: &RunControl,
    meter: &mut Meter,
    mut transform: impl FnMut(&[u8], &mut Vec<u8>) -> Result<()>,
    mut report: impl FnMut(u64, &Meter),
) -> Result<u64> {
    let mut source = dec.stdout.take().context("нет stdout декодера")?;
    let mut sink = enc.child.stdin.take().context("нет stdin кодера")?;
    thread::scope(|scope| {
        let (empty_in, recycle_in) = sync_channel(2);
        let (empty_out, recycle_out) = sync_channel(2);
        let (decoded, inputs) = sync_channel(1);
        let (processed, outputs) = sync_channel::<Vec<u8>>(1);
        for _ in 0..2 {
            empty_in.send(vec![0; input_bytes]).unwrap();
            empty_out.send(Vec::new()).unwrap();
        }
        let reader = scope.spawn(move || -> Result<()> {
            while let Ok(mut frame) = recycle_in.recv() {
                if !read_frame(&mut source, &mut frame).context("чтение кадра")? {
                    break;
                }
                if decoded.send(frame).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let writer = scope.spawn(move || -> Result<()> {
            for frame in outputs {
                sink.write_all(&frame).context("запись кадра в ffmpeg")?;
                let _ = empty_out.send(frame);
            }
            Ok(())
        });
        let mut frames = 0u64;
        let mut last = Instant::now();
        let result = (|| -> Result<()> {
            while let Ok(input) = inputs.recv() {
                if ctrl.is_paused() {
                    meter.elapsed += last.elapsed();
                    while ctrl.is_paused() && !ctrl.is_cancelled() {
                        thread::sleep(Duration::from_millis(60));
                    }
                    last = Instant::now();
                }
                if ctrl.is_cancelled() {
                    return Err(Cancelled.into());
                }
                let mut output = recycle_out.recv().context("кодер остановлен")?;
                transform(&input, &mut output)?;
                let _ = empty_in.send(input);
                processed
                    .send(output)
                    .map_err(|_| anyhow!("кодер остановлен"))?;
                frames += 1;
                meter.frames += 1;
                meter.elapsed += last.elapsed();
                last = Instant::now();
                if frames == 1 || frames.is_multiple_of(4) {
                    report(frames, meter);
                }
            }
            Ok(())
        })();
        drop((inputs, empty_in, processed, recycle_out));
        if result.is_err() {
            dec.kill();
            enc.kill();
        }
        let read = reader.join().map_err(|_| anyhow!("сбой потока чтения"))?;
        let written = writer.join().map_err(|_| anyhow!("сбой потока записи"))?;
        result?;
        read?;
        written?;
        meter.elapsed += last.elapsed();
        Ok(frames)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eta_uses_only_new_frames() {
        let mut m = Meter::default();
        assert_eq!(m.eta(20), "");
        m.frames = 50;
        m.elapsed = Duration::from_secs(2);
        assert_eq!(m.fps(), 25.0);
        assert!(m.eta(1525).ends_with("00:01:01"));
    }
}
