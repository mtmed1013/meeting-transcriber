//! Thin `wasapi` adapter: endpoint queries and shared-mode capture at 16 kHz. Every decision
//! lives in the platform-neutral modules.

use super::blocks::BlockAssembler;
use super::devices::{AudioBackend, Endpoint, RecordedBlock, Recorder};
use super::reader::max_lag_ns;
use crate::SAMPLE_RATE;
use crate::capture::frame::{Source, decode_samples};
use crate::clock::{MonoClock, SystemMono};
use crate::wav::mono_from_interleaved;
use std::collections::VecDeque;
use std::time::Duration;
use wasapi::{
    AudioCaptureClient, AudioClient, Device, DeviceEnumerator, Direction, SampleType, StreamMode, WasapiError,
    WaveFormat,
};

/// Channels requested from Windows, which are averaged into mono.
const CHANNELS: usize = 2;
/// Bits of an f32 sample.
const SAMPLE_BITS: usize = 32;
/// WASAPI time units (100 ns) per second.
const UNITS_PER_SECOND: f64 = 10_000_000.0;
/// Pause between checks for new packets. Loopback sends no events while nothing plays.
const PACKET_POLL: Duration = Duration::from_millis(10);

/// WASAPI endpoints seen from the thread that connected.
pub struct WasapiBackend {
    enumerator: DeviceEnumerator,
}

impl WasapiBackend {
    /// Initialises COM on this thread. Windows releases it with the process.
    pub fn connect() -> Result<Self, String> {
        #[expect(deprecated, reason = "the replacement needs a direct windows-core dependency")]
        let initialized = wasapi::initialize_mta();
        initialized.ok().map_err(|error| format!("No se pudo inicializar COM: {error}"))?;
        Ok(Self { enumerator: DeviceEnumerator::new().map_err(describe)? })
    }
}

impl AudioBackend for WasapiBackend {
    fn endpoints(&self, source: Source) -> Result<Vec<Endpoint>, String> {
        let devices = self.enumerator.get_device_collection(direction(source)).map_err(describe)?;
        devices.into_iter().map(|device| to_endpoint(&device.map_err(describe)?)).collect()
    }

    fn default_endpoint(&self, source: Source) -> Result<Endpoint, String> {
        to_endpoint(&self.enumerator.get_default_device(direction(source)).map_err(describe)?)
    }

    fn open(&self, _source: Source, id: &str, buffer_seconds: f64) -> Result<Box<dyn Recorder + '_>, String> {
        let device = self.enumerator.get_device(id).map_err(describe)?;
        Ok(Box::new(WasapiRecorder::start(&device, buffer_seconds).map_err(describe)?))
    }
}

fn direction(source: Source) -> Direction {
    match source {
        Source::Microphone => Direction::Capture,
        Source::System => Direction::Render,
    }
}

fn to_endpoint(device: &Device) -> Result<Endpoint, String> {
    let id = device.get_id().map_err(describe)?;
    let name = device.get_friendlyname().unwrap_or_else(|_| id.clone());
    Ok(Endpoint { id, name })
}

fn describe(error: WasapiError) -> String {
    error.to_string()
}

struct WasapiRecorder {
    client: AudioClient,
    packets: AudioCaptureClient,
    blocks: BlockAssembler,
}

impl WasapiRecorder {
    fn start(device: &Device, buffer_seconds: f64) -> Result<Self, WasapiError> {
        let mut client = device.get_iaudioclient()?;
        let format = WaveFormat::new(SAMPLE_BITS, SAMPLE_BITS, SampleType::Float, SAMPLE_RATE, CHANNELS, None);
        let mode = StreamMode::PollingShared {
            autoconvert: true,
            buffer_duration_hns: (buffer_seconds * UNITS_PER_SECOND) as i64,
        };
        // Capturing from a render endpoint makes the crate request a loopback stream.
        client.initialize_client(&format, Direction::Capture, mode, None)?;
        let packets = client.get_audiocaptureclient()?;
        client.start_stream()?;
        let blocks = BlockAssembler::new(SystemMono.now_ns(), max_lag_ns(buffer_seconds));
        Ok(Self { client, packets, blocks })
    }

    /// Moves every waiting packet to the assembler, returning how many reported a gap.
    fn receive_packets(&mut self) -> Result<u32, WasapiError> {
        let mut discontinuities = 0;
        let mut bytes = VecDeque::new();
        while self.packets.get_next_packet_size()?.is_some_and(|frames| frames > 0) {
            let info = self.packets.read_from_device_to_deque(&mut bytes)?;
            discontinuities += u32::from(info.flags.data_discontinuity);
        }
        if !bytes.is_empty() {
            let samples = decode_samples(bytes.make_contiguous());
            self.blocks.push(SystemMono.now_ns(), &mono_from_interleaved(&samples, CHANNELS));
        }
        Ok(discontinuities)
    }
}

impl Recorder for WasapiRecorder {
    fn record(&mut self) -> Result<RecordedBlock, String> {
        let mut discontinuities = 0;
        // Ends within `IDLE_NS`: without packets the assembler produces silence.
        loop {
            discontinuities += self.receive_packets().map_err(describe)?;
            if let Some(samples) = self.blocks.take(SystemMono.now_ns()) {
                return Ok(RecordedBlock { samples, discontinuities });
            }
            std::thread::sleep(PACKET_POLL);
        }
    }
}

impl Drop for WasapiRecorder {
    fn drop(&mut self) {
        // The stream may already be gone along with its device.
        let _ = self.client.stop_stream();
    }
}
