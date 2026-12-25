//! Подавление малых межкадровых колебаний после нейросети.
//! Храним один предыдущий сглаженный RGB-кадр. Для каждого пикселя все
//! каналы получают один вес, чтобы при движении не оставлять цветных следов.
pub(super) struct Stabilizer {
    previous: Vec<u8>,
    weights: [u8; 256],
}

impl Stabilizer {
    pub fn new(strength: u8) -> Self {
        // Вес истории в долях 1/256. Даже при максимальной настройке
        // сохраняем не менее 37.5% текущего кадра. При разнице 24/255
        // и выше полностью доверяем новому пикселю.
        let peak = 160 * usize::from(strength.min(100)) / 100;
        let weights =
            std::array::from_fn(|delta| (peak * 24usize.saturating_sub(delta).min(16) / 16) as u8);
        Self {
            previous: Vec::new(),
            weights,
        }
    }

    pub fn reset(&mut self) {
        self.previous.clear();
    }

    pub fn apply(&mut self, rgb: &mut [u8]) {
        if self.weights[0] == 0 || rgb.is_empty() {
            return;
        }
        debug_assert!(rgb.len().is_multiple_of(3));
        if self.previous.len() != rgb.len() || scene_cut(rgb, &self.previous) {
            self.previous.clear();
            self.previous.extend_from_slice(rgb);
            return;
        }
        for (now, old) in rgb
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(self.previous.as_chunks_mut::<3>().0)
        {
            let weight = i32::from(self.weights[delta(now, old) as usize]);
            if weight != 0 {
                for (value, last) in now.iter_mut().zip(old.iter()) {
                    let change = i32::from(*last) - i32::from(*value);
                    // Округление к текущему кадру не даёт залипнуть на ±1.
                    if change.abs() > 1 {
                        *value = (i32::from(*value)
                            + (change * weight + change.signum() * 127) / 256)
                            as u8;
                    }
                }
            }
            old.copy_from_slice(now);
        }
    }
}

fn delta(a: &[u8], b: &[u8]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

fn scene_cut(now: &[u8], old: &[u8]) -> bool {
    let stride = (now.len() / 3).div_ceil(4096);
    let mut changes = 0;
    let mut samples = 0;
    for (a, b) in now
        .as_chunks::<3>()
        .0
        .iter()
        .zip(old.as_chunks::<3>().0)
        .step_by(stride)
    {
        samples += 1;
        changes += usize::from(delta(a, b) >= 32);
    }
    changes * 3 >= samples
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disabled_never_allocates() {
        let mut filter = Stabilizer::new(0);
        for n in [20, 27] {
            let mut rgb = [n; 6];
            filter.apply(&mut rgb);
            assert_eq!(rgb, [n; 6]);
        }
        assert_eq!(filter.previous.capacity(), 0);
    }

    #[test]
    fn reduces_flicker_and_converges_on_static_color() {
        let mut filter = Stabilizer::new(80);
        let mut last = 100u8;
        let mut variation = 0;
        for i in 0..31 {
            let mut rgb = [100 + 8 * (i % 2); 12];
            filter.apply(&mut rgb);
            variation += u32::from(rgb[0].abs_diff(last));
            last = rgb[0];
        }
        assert!(variation < 30 * 4);
        for _ in 0..8 {
            filter.apply(&mut [101; 12]);
        }
        assert_eq!(filter.previous, [101; 12]);
    }

    #[test]
    fn motion_keeps_all_channels_and_cut_resets_background() {
        let mut filter = Stabilizer::new(100);
        let mut first = [50; 30];
        first[..3].copy_from_slice(&[50, 190, 50]);
        let original = first;
        filter.apply(&mut first);
        assert_eq!(first, original);
        let mut moved = [57; 30];
        moved[3..6].copy_from_slice(&[57, 195, 57]);
        filter.apply(&mut moved);
        assert_eq!(&moved[..6], &[57, 57, 57, 57, 195, 57]);
        assert!(moved[6] < 57);
        let mut cut = [210; 30];
        cut[27..].fill(59);
        let expected = cut;
        filter.apply(&mut cut);
        assert_eq!(cut, expected);
        filter.reset();
        let mut next = [215; 30];
        filter.apply(&mut next);
        assert_eq!(next, [215; 30]);
    }
}
