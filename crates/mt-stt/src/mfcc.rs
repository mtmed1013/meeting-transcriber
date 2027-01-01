//! MFCC voice signature ported from `voice_signature` in `meeting_transcriber.py`
//! (`librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=5)` then `np.mean(mfcc, axis=1)`).
//!
//! Pipeline, with the librosa defaults the Python worker relies on:
//! 1. centered STFT (`n_fft=2048`, `hop_length=512`, periodic Hann window, `center=True`,
//!    `pad_mode='constant'`, i.e. `n_fft / 2` zeros on each side) and power spectrum `|X|²`;
//! 2. 128-band mel filterbank over 0..8000 Hz, Slaney mel scale (`htk=False`) and
//!    `norm='slaney'` (each triangle scaled by `2 / bandwidth`);
//! 3. `power_to_db(S, ref=1.0, amin=1e-10, top_db=80.0)` over the whole block;
//! 4. DCT-II with `norm='ortho'` (the `librosa.feature.mfcc` default), first 5 coefficients;
//! 5. mean of each coefficient over all frames.
//!
//! Closeness to librosa: the algorithm and constants are the same, so results differ only
//! by floating-point rounding (this port runs the FFT and dB step in `f32`, the filterbank
//! edges in `f64`). Intentional simplifications: the filterbank is stored sparsely (only each
//! triangle's nonzero support), and empty audio yields no signature instead of an error
//! (the Python worker never calls it with an empty block).

use crate::SAMPLE_RATE;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// FFT size (librosa `n_fft` default).
pub const N_FFT: usize = 2048;
/// Hop between frames (librosa `hop_length` default, `n_fft / 4`).
pub const HOP_LENGTH: usize = 512;
/// Frequency bins of a real FFT of [`N_FFT`] samples.
pub const N_FREQ_BINS: usize = N_FFT / 2 + 1;
/// Mel bands (librosa `n_mels` default).
pub const N_MELS: usize = 128;
/// MFCC coefficients kept (`n_mfcc=5` in the Python worker).
pub const N_MFCC: usize = 5;
/// Lowest mel-filter frequency (librosa `fmin` default).
pub const FMIN_HZ: f64 = 0.0;
/// Highest mel-filter frequency (librosa `fmax` default, Nyquist).
pub const FMAX_HZ: f64 = SAMPLE_RATE as f64 / 2.0;
/// Floor applied before the logarithm (librosa `power_to_db` `amin`).
pub const AMIN: f32 = 1e-10;
/// Dynamic range kept below the loudest value (librosa `power_to_db` `top_db`).
pub const TOP_DB: f32 = 80.0;
/// Decibels per decade of power.
const DB_PER_DECADE: f32 = 10.0;
/// Slaney mel scale: width of one mel in the linear region (Hz).
const SLANEY_HZ_PER_MEL: f64 = 200.0 / 3.0;
/// Slaney mel scale: frequency where the scale turns logarithmic (Hz).
const SLANEY_LOG_START_HZ: f64 = 1000.0;
/// Slaney mel scale: log step, `ln(6.4) / 27`.
fn slaney_log_step() -> f64 {
    6.4_f64.ln() / 27.0
}

/// Mean MFCC vector of one block of audio.
pub type VoiceSignature = [f32; N_MFCC];

/// Periodic Hann window (`scipy.signal.get_window("hann", n, fftbins=True)`).
pub fn hann_window(length: usize) -> Vec<f32> {
    (0..length).map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / length as f64).cos()) as f32).collect()
}

/// Frames produced by a centered STFT of `samples` samples.
pub fn frame_count(samples: usize) -> usize {
    1 + samples / HOP_LENGTH
}

/// `audio` with `N_FFT / 2` zeros on each side (`center=True`, `pad_mode='constant'`).
fn center_pad(audio: &[f32]) -> Vec<f32> {
    let pad = vec![0.0; N_FFT / 2];
    [pad.as_slice(), audio, pad.as_slice()].concat()
}

/// FFT plan and window shared by every frame.
struct Stft {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
}

impl Stft {
    fn new() -> Self {
        Self { fft: FftPlanner::new().plan_fft_forward(N_FFT), window: hann_window(N_FFT) }
    }

    /// Centered power spectrogram, one `Vec` of [`N_FREQ_BINS`] values per frame.
    fn power(&self, audio: &[f32]) -> Vec<Vec<f32>> {
        let padded = center_pad(audio);
        let mut buffer = vec![Complex::default(); N_FFT];
        let mut scratch = vec![Complex::default(); self.fft.get_inplace_scratch_len()];
        (0..frame_count(audio.len()))
            .map(|frame| {
                let samples = &padded[frame * HOP_LENGTH..frame * HOP_LENGTH + N_FFT];
                for ((slot, sample), weight) in buffer.iter_mut().zip(samples).zip(&self.window) {
                    *slot = Complex::new(sample * weight, 0.0);
                }
                self.fft.process_with_scratch(&mut buffer, &mut scratch);
                buffer[..N_FREQ_BINS].iter().map(Complex::norm_sqr).collect()
            })
            .collect()
    }
}

/// Centered power spectrogram, one `Vec` of [`N_FREQ_BINS`] values per frame.
pub fn power_spectrogram(audio: &[f32]) -> Vec<Vec<f32>> {
    Stft::new().power(audio)
}

/// Hz to mel on the Slaney scale (librosa `hz_to_mel(htk=False)`).
fn hz_to_mel(hz: f64) -> f64 {
    if hz < SLANEY_LOG_START_HZ {
        return hz / SLANEY_HZ_PER_MEL;
    }
    SLANEY_LOG_START_HZ / SLANEY_HZ_PER_MEL + (hz / SLANEY_LOG_START_HZ).ln() / slaney_log_step()
}

/// Mel to Hz on the Slaney scale (librosa `mel_to_hz(htk=False)`).
fn mel_to_hz(mel: f64) -> f64 {
    let log_start_mel = SLANEY_LOG_START_HZ / SLANEY_HZ_PER_MEL;
    if mel < log_start_mel {
        return mel * SLANEY_HZ_PER_MEL;
    }
    SLANEY_LOG_START_HZ * (slaney_log_step() * (mel - log_start_mel)).exp()
}

/// `n` mel-spaced frequencies from `FMIN_HZ` to `FMAX_HZ` (librosa `mel_frequencies`).
fn mel_edges_hz(n: usize) -> Vec<f64> {
    let (low, high) = (hz_to_mel(FMIN_HZ), hz_to_mel(FMAX_HZ));
    (0..n).map(|i| mel_to_hz(low + (high - low) * i as f64 / (n - 1) as f64)).collect()
}

/// Centre frequency of each FFT bin (`np.fft.rfftfreq(N_FFT, 1 / sr)`).
fn fft_frequency(bin: usize) -> f64 {
    bin as f64 * SAMPLE_RATE as f64 / N_FFT as f64
}

/// One triangular mel filter: nonzero weights starting at FFT bin `start`.
#[derive(Debug, Clone, PartialEq)]
pub struct MelFilter {
    pub start: usize,
    pub weights: Vec<f32>,
}

impl MelFilter {
    /// Slaney-normalized triangle between `lower`, `centre` and `upper` Hz.
    fn triangle(lower: f64, centre: f64, upper: f64) -> Self {
        let norm = 2.0 / (upper - lower);
        let weight = |bin: usize| {
            let hz = fft_frequency(bin);
            let rising = (hz - lower) / (centre - lower);
            let falling = (upper - hz) / (upper - centre);
            (rising.min(falling).max(0.0) * norm) as f32
        };
        let support: Vec<usize> = (0..N_FREQ_BINS).filter(|&bin| weight(bin) > 0.0).collect();
        let start = support.first().copied().unwrap_or(0);
        Self { start, weights: support.iter().map(|&bin| weight(bin)).collect() }
    }

    /// Weighted sum of the power bins under this filter.
    fn energy(&self, power: &[f32]) -> f32 {
        power[self.start..].iter().zip(&self.weights).map(|(p, w)| p * w).sum()
    }
}

/// Slaney mel filterbank, stored sparsely.
#[derive(Debug, Clone, PartialEq)]
pub struct MelFilterbank {
    filters: Vec<MelFilter>,
    edges_hz: Vec<f64>,
    n_bins: usize,
}

impl MelFilterbank {
    /// Filterbank with the librosa defaults.
    pub fn slaney() -> Self {
        let edges_hz = mel_edges_hz(N_MELS + 2);
        let filters = edges_hz.windows(3).map(|edge| MelFilter::triangle(edge[0], edge[1], edge[2])).collect();
        Self { filters, edges_hz, n_bins: N_FREQ_BINS }
    }

    /// Filters, lowest band first.
    pub fn filters(&self) -> &[MelFilter] {
        &self.filters
    }

    /// FFT bins each filter spans.
    pub fn n_bins(&self) -> usize {
        self.n_bins
    }

    /// Weight of `bin` in filter `mel` (zero outside its support).
    pub fn weight(&self, mel: usize, bin: usize) -> f32 {
        let filter = &self.filters[mel];
        bin.checked_sub(filter.start).and_then(|offset| filter.weights.get(offset)).copied().unwrap_or(0.0)
    }

    /// Bandwidth in Hz of filter `mel`.
    pub fn bandwidth_hz(&self, mel: usize) -> f64 {
        self.edges_hz[mel + 2] - self.edges_hz[mel]
    }

    /// Mel energies of one power-spectrum frame.
    pub fn apply(&self, power: &[f32]) -> Vec<f32> {
        self.filters.iter().map(|filter| filter.energy(power)).collect()
    }
}

/// `librosa.power_to_db(S, ref=1.0, amin=AMIN, top_db=TOP_DB)`.
pub fn power_to_db(frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let db: Vec<Vec<f32>> = frames
        .iter()
        .map(|frame| frame.iter().map(|&power| DB_PER_DECADE * power.max(AMIN).log10()).collect())
        .collect();
    let floor = db.iter().flatten().copied().fold(f32::NEG_INFINITY, f32::max) - TOP_DB;
    db.into_iter().map(|frame| frame.into_iter().map(|value| value.max(floor)).collect()).collect()
}

/// First `n_out` coefficients of the orthonormal DCT-II (`scipy.fft.dct(type=2, norm='ortho')`).
pub fn dct2_ortho(input: &[f32], n_out: usize) -> Vec<f32> {
    let n = input.len() as f64;
    (0..n_out)
        .map(|k| {
            let scale = if k == 0 { (1.0 / n).sqrt() } else { (2.0 / n).sqrt() };
            let sum: f64 = input
                .iter()
                .enumerate()
                .map(|(i, &x)| x as f64 * (PI * k as f64 * (2 * i + 1) as f64 / (2.0 * n)).cos())
                .sum();
            (scale * sum) as f32
        })
        .collect()
}

/// Mean of each column of `rows`. Pure.
fn column_means(rows: &[Vec<f32>]) -> VoiceSignature {
    let mut means = [0.0_f32; N_MFCC];
    for row in rows {
        for (mean, value) in means.iter_mut().zip(row) {
            *mean += value;
        }
    }
    means.map(|sum| sum / rows.len() as f32)
}

/// Reusable MFCC pipeline (window, FFT plan and filterbank built once).
pub struct MfccExtractor {
    stft: Stft,
    bank: MelFilterbank,
}

impl MfccExtractor {
    /// Builds the pipeline.
    pub fn new() -> Self {
        Self { stft: Stft::new(), bank: MelFilterbank::slaney() }
    }

    /// Mean MFCC vector of `audio`, `None` when `audio` is empty.
    pub fn signature(&self, audio: &[f32]) -> Option<VoiceSignature> {
        if audio.is_empty() {
            return None;
        }
        let mel: Vec<Vec<f32>> = self.stft.power(audio).iter().map(|frame| self.bank.apply(frame)).collect();
        let mfcc: Vec<Vec<f32>> = power_to_db(&mel).iter().map(|frame| dct2_ortho(frame, N_MFCC)).collect();
        Some(column_means(&mfcc))
    }
}

impl Default for MfccExtractor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const SECOND: usize = SAMPLE_RATE;

    fn sine(frequency: f32, samples: usize) -> Vec<f32> {
        (0..samples).map(|i| 0.5 * (TAU * frequency * i as f32 / SAMPLE_RATE as f32).sin()).collect()
    }

    #[test]
    fn hann_window_is_periodic_symmetric_and_bounded() {
        let window = hann_window(N_FFT);
        assert_eq!(window.len(), N_FFT);
        assert_eq!(window[0], 0.0);
        assert!((window[N_FFT / 2] - 1.0).abs() < 1e-6);
        assert!((1..N_FFT).all(|i| (window[i] - window[N_FFT - i]).abs() < 1e-6));
        assert!(window.iter().all(|w| (0.0..=1.0).contains(w)));
    }

    #[test]
    fn centered_stft_has_one_frame_per_hop_plus_one() {
        assert_eq!(frame_count(SECOND), 1 + SECOND / HOP_LENGTH);
        assert_eq!(frame_count(0), 1);
        let frames = power_spectrogram(&sine(440.0, SECOND));
        assert_eq!(frames.len(), frame_count(SECOND));
        assert!(frames.iter().all(|frame| frame.len() == N_FREQ_BINS));
    }

    #[test]
    fn stft_of_a_bin_centred_sine_peaks_at_that_bin() {
        const BIN: usize = 64;
        let frequency = (BIN * SAMPLE_RATE / N_FFT) as f32;
        let frames = power_spectrogram(&sine(frequency, SECOND));
        let middle = &frames[frames.len() / 2];
        let peak = (0..N_FREQ_BINS).max_by(|&a, &b| middle[a].total_cmp(&middle[b])).unwrap();
        assert_eq!(peak, BIN);
    }

    #[test]
    fn mel_filterbank_is_128_by_1025_with_zero_weights_outside_each_filter() {
        let bank = MelFilterbank::slaney();
        assert_eq!(bank.filters().len(), N_MELS);
        assert_eq!(bank.n_bins(), N_FREQ_BINS);
        for (mel, filter) in bank.filters().iter().enumerate() {
            assert!(!filter.weights.is_empty(), "filter {mel} is empty");
            assert!(filter.weights.iter().all(|w| *w > 0.0));
            let end = filter.start + filter.weights.len();
            assert!(end <= N_FREQ_BINS);
            assert!((0..filter.start).chain(end..N_FREQ_BINS).all(|bin| bank.weight(mel, bin) == 0.0));
        }
    }

    #[test]
    fn mel_filter_bandwidth_never_shrinks_and_grows_above_one_kilohertz() {
        let bank = MelFilterbank::slaney();
        let widths: Vec<f64> = (0..N_MELS).map(|mel| bank.bandwidth_hz(mel)).collect();
        assert!(widths.windows(2).all(|pair| pair[1] >= pair[0] - 1e-6));
        assert!(widths[N_MELS - 1] > 4.0 * widths[0]);
        let first = &bank.filters()[0];
        let last = &bank.filters()[N_MELS - 1];
        assert!(last.weights.len() > first.weights.len());
    }

    #[test]
    fn slaney_norm_gives_each_filter_unit_area_per_hz() {
        // norm='slaney' scales each triangle by 2 / bandwidth: peak * bandwidth / 2 == 1.
        let bank = MelFilterbank::slaney();
        for mel in [10, 60, 120] {
            let peak = bank.filters()[mel].weights.iter().copied().fold(0.0_f32, f32::max) as f64;
            let area = peak * bank.bandwidth_hz(mel) / 2.0;
            assert!(area <= 1.0 + 1e-6 && area > 0.5, "filter {mel} area {area}");
        }
    }

    #[test]
    fn power_to_db_floors_and_clips_to_top_db_below_the_max() {
        let db = power_to_db(&[vec![1.0, 0.0], vec![1e-9, 100.0]]);
        assert_eq!(db, vec![vec![0.0, -60.0], vec![-60.0, 20.0]]);
        let silent = power_to_db(&[vec![0.0, 0.0]]);
        assert_eq!(silent, vec![vec![-100.0, -100.0]]);
    }

    #[test]
    fn orthonormal_dct_of_a_constant_keeps_only_a_scaled_dc_term() {
        let n = N_MELS as f32;
        let coefficients = dct2_ortho(&[3.0; N_MELS], N_MFCC);
        assert_eq!(coefficients.len(), N_MFCC);
        // norm='ortho': DC = sum / sqrt(N) = c * sqrt(N); the rest cancel to zero.
        assert!((coefficients[0] - 3.0 * n.sqrt()).abs() < 1e-3);
        assert!(coefficients[1..].iter().all(|c| c.abs() < 1e-4));
    }

    #[test]
    fn orthonormal_dct_of_a_cosine_basis_vector_is_unit_length_on_its_coefficient() {
        let n = N_MELS as f32;
        let basis: Vec<f32> = (0..N_MELS)
            .map(|i| (2.0 / n).sqrt() * (std::f32::consts::PI * 2.0 * (2 * i + 1) as f32 / (2.0 * n)).cos())
            .collect();
        let coefficients = dct2_ortho(&basis, N_MFCC);
        assert!((coefficients[2] - 1.0).abs() < 1e-4);
        assert!([0, 1, 3, 4].iter().all(|&k| coefficients[k].abs() < 1e-4));
    }

    #[test]
    fn signature_has_five_finite_values_for_sine_silence_and_short_audio() {
        let extractor = MfccExtractor::new();
        for audio in [sine(440.0, SECOND), vec![0.0; SECOND], vec![0.1; 10]] {
            let signature = extractor.signature(&audio).expect("signature");
            assert!(signature.iter().all(|value| value.is_finite()), "{signature:?}");
        }
        assert_eq!(extractor.signature(&[]), None);
    }

    #[test]
    fn silence_signature_is_the_dc_term_of_the_amin_floor() {
        // Every mel value floors to 10*log10(AMIN) = -100 dB; DC = -100 * sqrt(128).
        let signature = MfccExtractor::new().signature(&[0.0; SECOND]).unwrap();
        assert!((signature[0] + 100.0 * (N_MELS as f32).sqrt()).abs() < 1e-2);
        assert!(signature[1..].iter().all(|c| c.abs() < 1e-3));
    }

    #[test]
    fn signature_is_deterministic_and_equal_for_identical_audio() {
        let audio = sine(300.0, SECOND);
        let extractor = MfccExtractor::new();
        assert_eq!(extractor.signature(&audio), extractor.signature(&audio.clone()));
        assert_eq!(extractor.signature(&audio), MfccExtractor::new().signature(&audio));
    }

    #[test]
    #[ignore = "timing measurement; run with --ignored --nocapture"]
    fn measure_signature_of_a_thirty_second_block() {
        let audio = sine(440.0, crate::BLOCK_SECONDS * SECOND);
        let extractor = MfccExtractor::new();
        let started = std::time::Instant::now();
        let signature = extractor.signature(&audio).unwrap();
        println!("30 s block signature in {:?}: {signature:?}", started.elapsed());
    }
}
