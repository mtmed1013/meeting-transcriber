//! Framed audio pipe used by the macOS helper (`macos/MeetingTranscriberAudio/main.swift`):
//! `[u8 source ('S' | 'M')][u64 LE start_ns][u32 LE sample_count][f32 LE samples]`.

use crate::SAMPLE_RATE;
use std::io::Read;
use thiserror::Error;

/// Bytes of the frame header: source (1) + timestamp (8) + sample count (4).
pub const HEADER_BYTES: usize = 13;
/// Bytes per audio sample (little-endian f32).
pub const SAMPLE_BYTES: usize = 4;
/// Source byte for system audio.
pub const SYSTEM_SOURCE: u8 = b'S';
/// Source byte for microphone audio.
pub const MICROPHONE_SOURCE: u8 = b'M';
/// Largest frame accepted, in seconds (`SAMPLE_RATE * 4` samples, mirroring the Python reader).
pub const MAX_FRAME_SECONDS: usize = 4;
/// Largest frame accepted, in samples.
pub const MAX_SAMPLES: usize = SAMPLE_RATE * MAX_FRAME_SECONDS;

/// Which capture source produced a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    /// System audio (ScreenCaptureKit).
    System,
    /// Microphone audio.
    Microphone,
}

impl Source {
    /// Decodes the wire byte, or `None` when unknown.
    pub fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            SYSTEM_SOURCE => Some(Self::System),
            MICROPHONE_SOURCE => Some(Self::Microphone),
            _ => None,
        }
    }

    /// Wire byte for this source.
    pub fn as_byte(self) -> u8 {
        match self {
            Self::System => SYSTEM_SOURCE,
            Self::Microphone => MICROPHONE_SOURCE,
        }
    }
}

/// One decoded packet: source, start timestamp (ns, monotonic host clock) and mono f32 samples.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturePacket {
    pub source: Source,
    pub start_ns: i64,
    pub samples: Vec<f32>,
}

/// Protocol violations in the helper stream (Spanish messages mirror the Python reader).
#[derive(Debug, Error, PartialEq, Eq)]
pub enum FrameError {
    /// The source byte is neither `S` nor `M`.
    #[error("El capturador macOS envió una fuente desconocida")]
    UnknownSource(u8),
    /// The sample count is zero or larger than [`MAX_SAMPLES`].
    #[error("El capturador macOS envió un bloque inválido")]
    InvalidCount(u32),
}

/// Error while reading packets: I/O failure or a protocol violation.
#[derive(Debug, Error)]
pub enum PacketReadError {
    /// Underlying stream failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Invalid frame header.
    #[error(transparent)]
    Frame(#[from] FrameError),
}

/// Decodes a 13-byte header into `(source, start_ns, sample_count)`.
pub fn decode_header(header: &[u8; HEADER_BYTES]) -> Result<(Source, i64, usize), FrameError> {
    let source = Source::from_byte(header[0]).ok_or(FrameError::UnknownSource(header[0]))?;
    let start_ns = u64::from_le_bytes(header[1..9].try_into().expect("8 bytes")) as i64;
    let count = u32::from_le_bytes(header[9..13].try_into().expect("4 bytes"));
    if count == 0 || count as usize > MAX_SAMPLES {
        return Err(FrameError::InvalidCount(count));
    }
    Ok((source, start_ns, count as usize))
}

/// Decodes little-endian f32 samples from `payload` (length must be a multiple of 4).
pub fn decode_samples(payload: &[u8]) -> Vec<f32> {
    payload
        .as_chunks::<SAMPLE_BYTES>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Encodes one packet in the helper wire format (used by tests and fake helpers).
pub fn encode_packet(source: Source, start_ns: i64, samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_BYTES + samples.len() * SAMPLE_BYTES);
    out.push(source.as_byte());
    out.extend_from_slice(&(start_ns as u64).to_le_bytes());
    out.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Reads exactly `buf.len()` bytes; returns the number actually read (short at EOF).
fn read_full<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut read = 0;
    while read < buf.len() {
        match reader.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(count) => read += count,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(read)
}

/// Reads one framed packet. EOF or a truncated trailing packet yields `Ok(None)`, matching the
/// Python reader that drains complete packets to EOF and drops a cut-off one.
pub fn read_packet<R: Read>(reader: &mut R) -> Result<Option<CapturePacket>, PacketReadError> {
    let mut header = [0_u8; HEADER_BYTES];
    if read_full(reader, &mut header)? < HEADER_BYTES {
        return Ok(None);
    }
    let (source, start_ns, count) = decode_header(&header)?;
    let mut payload = vec![0_u8; count * SAMPLE_BYTES];
    if read_full(reader, &mut payload)? < payload.len() {
        return Ok(None);
    }
    Ok(Some(CapturePacket { source, start_ns, samples: decode_samples(&payload) }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn header_round_trips_source_timestamp_and_count() {
        let samples = [0.25_f32, -0.5, 0.75];
        let start_ns = 987_654_321_000_i64;
        let bytes = encode_packet(Source::System, start_ns, &samples);
        let header: [u8; HEADER_BYTES] = bytes[..HEADER_BYTES].try_into().unwrap();
        let (source, decoded_start, count) = decode_header(&header).unwrap();
        assert_eq!(source, Source::System);
        assert_eq!(decoded_start, start_ns);
        assert_eq!(count, samples.len());
    }

    #[test]
    fn unknown_source_is_rejected() {
        let mut header = [0_u8; HEADER_BYTES];
        header[0] = b'X';
        assert_eq!(decode_header(&header), Err(FrameError::UnknownSource(b'X')));
    }

    #[test]
    fn zero_and_oversized_counts_are_rejected() {
        for count in [0_u32, (MAX_SAMPLES as u32) + 1] {
            let mut header = [0_u8; HEADER_BYTES];
            header[0] = b'S';
            header[9..13].copy_from_slice(&count.to_le_bytes());
            assert_eq!(decode_header(&header), Err(FrameError::InvalidCount(count)));
        }
    }

    #[test]
    fn read_packet_keeps_the_start_timestamp_as_is() {
        let start_ns = 987_654_321_000_i64;
        let samples = [0.25_f32, -0.5, 0.75];
        let bytes = encode_packet(Source::System, start_ns, &samples);
        let packet = read_packet(&mut Cursor::new(bytes)).unwrap().expect("packet");
        assert_eq!(packet.source, Source::System);
        assert_eq!(packet.start_ns, start_ns);
        assert_eq!(packet.samples, samples);
        assert!(read_packet(&mut Cursor::new(Vec::<u8>::new())).unwrap().is_none());
    }

    #[test]
    fn truncated_trailing_packet_is_dropped_like_eof() {
        let mut bytes = encode_packet(Source::Microphone, 42, &[0.5_f32; 4]);
        bytes.truncate(bytes.len() - 2);
        assert!(read_packet(&mut Cursor::new(bytes)).unwrap().is_none());
    }

    #[test]
    fn burst_of_three_packets_preserves_twenty_millisecond_spacing() {
        // Pure Rust port of tests/test_macos_packet_timing.py: 3 packets, 320 samples, 20 ms apart.
        let base_ns = 1_700_000_000_000_000_i64;
        let mut stream = Vec::new();
        for index in 0..3_i64 {
            stream.extend(encode_packet(
                Source::System,
                base_ns + index * 20_000_000,
                &[0.25_f32; 320],
            ));
        }
        let mut cursor = Cursor::new(stream);
        let mut timestamps = Vec::new();
        let mut packets = 0;
        while let Some(packet) = read_packet(&mut cursor).unwrap() {
            assert_eq!(packet.source, Source::System);
            assert_eq!(packet.samples.len(), 320);
            timestamps.push(packet.start_ns);
            packets += 1;
        }
        assert_eq!(packets, 3);
        for pair in timestamps.windows(2) {
            let delta_ms = (pair[1] - pair[0]) as f64 / 1_000_000.0;
            assert!((delta_ms - 20.0).abs() < 0.1, "delta was {delta_ms} ms");
        }
    }
}
