//! Speaker-change seam. F1 ships a no-op detector; F5 plugs MFCC detection behind the same trait.

/// Estimates whether the speaker changed inside a block of audio.
pub trait SpeakerChangeDetector {
    /// Returns true when the block should be preceded by a speaker-change marker.
    fn speaker_changed(&mut self, audio: &[f32]) -> bool;
}

/// Detector that never reports a change (F1 default).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoSpeakerChanges;

impl SpeakerChangeDetector for NoSpeakerChanges {
    fn speaker_changed(&mut self, _audio: &[f32]) -> bool {
        false
    }
}
