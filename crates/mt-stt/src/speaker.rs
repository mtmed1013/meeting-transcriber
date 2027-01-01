//! Speaker-change detection, ported from `voice_signature` / `speaker_changed` in
//! `meeting_transcriber.py`. [`NoSpeakerChanges`] is used when markers are disabled;
//! [`MfccSpeakerDetector`] compares the mean MFCC signature of consecutive blocks.

use crate::mfcc::{MfccExtractor, VoiceSignature};

/// Euclidean distance between consecutive signatures above which the speaker changed
/// (Python `speaker_changed(current_sig, threshold=25.0)`).
pub const DEFAULT_SPEAKER_CHANGE_THRESHOLD: f32 = 25.0;

/// Estimates whether the speaker changed inside a block of audio.
pub trait SpeakerChangeDetector {
    /// Returns true when the block should be preceded by a speaker-change marker.
    fn speaker_changed(&mut self, audio: &[f32]) -> bool;
}

/// Detector that never reports a change (markers disabled).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoSpeakerChanges;

impl SpeakerChangeDetector for NoSpeakerChanges {
    fn speaker_changed(&mut self, _audio: &[f32]) -> bool {
        false
    }
}

/// Detector for a session: MFCC when speaker markers are enabled, otherwise the no-op.
pub fn detector_for(speaker_markers: bool) -> Box<dyn SpeakerChangeDetector> {
    if speaker_markers { Box::new(MfccSpeakerDetector::new()) } else { Box::new(NoSpeakerChanges) }
}

/// Euclidean distance between two signatures. Pure.
pub fn signature_distance(a: &VoiceSignature, b: &VoiceSignature) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>().sqrt()
}

/// One step of the Python state machine. Pure.
///
/// Returns whether the speaker changed and the signature to remember next.
pub fn next_state(
    last: Option<VoiceSignature>,
    current: Option<VoiceSignature>,
    threshold: f32,
) -> (bool, Option<VoiceSignature>) {
    match (last, current) {
        (_, None) => (false, last),
        (None, Some(current)) => (false, Some(current)),
        (Some(last), Some(current)) => (signature_distance(&current, &last) > threshold, Some(current)),
    }
}

/// MFCC speaker-change detector.
pub struct MfccSpeakerDetector {
    extractor: MfccExtractor,
    threshold: f32,
    last: Option<VoiceSignature>,
}

impl MfccSpeakerDetector {
    /// Detector with [`DEFAULT_SPEAKER_CHANGE_THRESHOLD`].
    pub fn new() -> Self {
        Self::with_threshold(DEFAULT_SPEAKER_CHANGE_THRESHOLD)
    }

    /// Detector with a custom distance threshold.
    pub fn with_threshold(threshold: f32) -> Self {
        Self { extractor: MfccExtractor::new(), threshold, last: None }
    }

    /// Distance threshold in use.
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Signature of the last block that produced one.
    pub fn last_signature(&self) -> Option<VoiceSignature> {
        self.last
    }
}

impl Default for MfccSpeakerDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeakerChangeDetector for MfccSpeakerDetector {
    fn speaker_changed(&mut self, audio: &[f32]) -> bool {
        let (changed, last) = next_state(self.last, self.extractor.signature(audio), self.threshold);
        self.last = last;
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SAMPLE_RATE;
    use std::f32::consts::TAU;

    fn sine(frequency: f32) -> Vec<f32> {
        (0..SAMPLE_RATE).map(|i| 0.5 * (TAU * frequency * i as f32 / SAMPLE_RATE as f32).sin()).collect()
    }

    #[test]
    fn default_threshold_is_twenty_five() {
        assert_eq!(DEFAULT_SPEAKER_CHANGE_THRESHOLD, 25.0);
        assert_eq!(MfccSpeakerDetector::new().threshold(), 25.0);
    }

    #[test]
    fn distance_is_euclidean() {
        assert_eq!(signature_distance(&[0.0; 5], &[3.0, 4.0, 0.0, 0.0, 0.0]), 5.0);
    }

    #[test]
    fn state_machine_mirrors_python() {
        let a = [1.0, 0.0, 0.0, 0.0, 0.0];
        let b = [30.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(next_state(None, None, 25.0), (false, None));
        assert_eq!(next_state(Some(a), None, 25.0), (false, Some(a)));
        assert_eq!(next_state(None, Some(a), 25.0), (false, Some(a)));
        assert_eq!(next_state(Some(a), Some(a), 25.0), (false, Some(a)));
        assert_eq!(next_state(Some(a), Some(b), 25.0), (true, Some(b)));
        // Exactly at the threshold is not a change (`distance > threshold`).
        assert!(!next_state(Some(a), Some([26.0, 0.0, 0.0, 0.0, 0.0]), 25.0).0);
    }

    #[test]
    fn empty_audio_reports_no_change_and_keeps_the_last_signature() {
        let mut detector = MfccSpeakerDetector::new();
        assert!(!detector.speaker_changed(&[]));
        assert_eq!(detector.last_signature(), None);
        assert!(!detector.speaker_changed(&sine(300.0)));
        let stored = detector.last_signature();
        assert!(stored.is_some());
        assert!(!detector.speaker_changed(&[]));
        assert_eq!(detector.last_signature(), stored);
    }

    #[test]
    fn first_block_and_an_identical_block_report_no_change() {
        let mut detector = MfccSpeakerDetector::new();
        let audio = sine(300.0);
        assert!(!detector.speaker_changed(&audio));
        assert!(!detector.speaker_changed(&audio));
    }

    #[test]
    fn different_signals_cross_an_injected_threshold_and_every_call_stores_its_signature() {
        let (low, high) = (sine(300.0), sine(3_000.0));
        let extractor = MfccExtractor::new();
        let (low_sig, high_sig) = (extractor.signature(&low).unwrap(), extractor.signature(&high).unwrap());
        let distance = signature_distance(&low_sig, &high_sig);
        assert!(distance > 0.0);

        let mut sensitive = MfccSpeakerDetector::with_threshold(distance / 2.0);
        assert!(!sensitive.speaker_changed(&low));
        assert!(sensitive.speaker_changed(&high));
        assert_eq!(sensitive.last_signature(), Some(high_sig));
        assert!(sensitive.speaker_changed(&low));
        assert_eq!(sensitive.last_signature(), Some(low_sig));

        let mut tolerant = MfccSpeakerDetector::with_threshold(distance * 2.0);
        assert!(!tolerant.speaker_changed(&low));
        assert!(!tolerant.speaker_changed(&high));
        assert_eq!(tolerant.last_signature(), Some(high_sig));
    }

    #[test]
    fn detector_for_uses_mfcc_only_when_markers_are_enabled() {
        let (tone, silence) = (sine(300.0), vec![0.0; SAMPLE_RATE]);
        let mut enabled = detector_for(true);
        assert!(!enabled.speaker_changed(&tone));
        assert!(enabled.speaker_changed(&silence));
        let mut disabled = detector_for(false);
        assert!(!disabled.speaker_changed(&tone));
        assert!(!disabled.speaker_changed(&silence));
    }

    #[test]
    fn silence_after_a_tone_exceeds_the_default_threshold() {
        let mut detector = MfccSpeakerDetector::new();
        assert!(!detector.speaker_changed(&sine(300.0)));
        assert!(detector.speaker_changed(&vec![0.0; SAMPLE_RATE]));
    }
}
