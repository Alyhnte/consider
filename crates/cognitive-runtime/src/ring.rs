//! Lock-free real-time SPSC sensory ring buffers backed by `rtrb`.
//!
//! Audio, video, and text producer threads push encoded frames without acquiring any mutex.
//! The 80 ms cognitive clock drains the freshest frame per modality and reports dropped
//! backlog counts so real-time latency remains strictly bounded.

use rtrb::{Consumer, Producer, RingBuffer};

use cognitive_core::SensoryInput;

/// Encoded audio frame arriving from a real-time microphone / Mimi codec thread.
#[derive(Debug, Clone)]
pub struct AudioFrame {
    pub timestamp_us: u64,
    pub embedding: Vec<f32>,
    pub user_speaking: f32,
    pub clause_completion: f32,
    pub backchannel_cue: f32,
}

/// Encoded visual frame arriving from a live camera / screen capture thread.
#[derive(Debug, Clone)]
pub struct VideoFrame {
    pub timestamp_us: u64,
    pub embedding: Vec<f32>,
}

/// Encoded text frame arriving from a streaming transcript / chat interface.
#[derive(Debug, Clone)]
pub struct TextFrame {
    pub timestamp_us: u64,
    pub embedding: Vec<f32>,
}

/// Lock-free producer endpoints given to real-time media capture threads.
pub struct SensoryIngress {
    audio: Producer<AudioFrame>,
    video: Producer<VideoFrame>,
    text: Producer<TextFrame>,
}

impl SensoryIngress {
    /// Pushes an audio frame without blocking; returns `false` if the ring buffer is full.
    pub fn push_audio(&mut self, frame: AudioFrame) -> bool {
        self.audio.push(frame).is_ok()
    }

    /// Pushes a video frame without blocking; returns `false` if the ring buffer is full.
    pub fn push_video(&mut self, frame: VideoFrame) -> bool {
        self.video.push(frame).is_ok()
    }

    /// Pushes a text frame without blocking; returns `false` if the ring buffer is full.
    pub fn push_text(&mut self, frame: TextFrame) -> bool {
        self.text.push(frame).is_ok()
    }

    #[must_use]
    pub fn audio_slots_free(&self) -> usize {
        self.audio.slots()
    }

    #[must_use]
    pub fn video_slots_free(&self) -> usize {
        self.video.slots()
    }

    #[must_use]
    pub fn text_slots_free(&self) -> usize {
        self.text.slots()
    }
}

/// Fresh sensory snapshot drained on a single 80 ms clock tick.
#[derive(Debug, Clone)]
pub struct DrainedSensory {
    pub input: SensoryInput,
    pub dropped_audio: usize,
    pub dropped_video: usize,
    pub dropped_text: usize,
    pub has_fresh_data: bool,
}

/// Lock-free consumer endpoints owned exclusively by the 80 ms cognitive clock task.
pub struct SensoryDrain {
    audio: Consumer<AudioFrame>,
    video: Consumer<VideoFrame>,
    text: Consumer<TextFrame>,
    last_user_speaking: f32,
    last_clause_completion: f32,
    last_backchannel_cue: f32,
}

impl SensoryDrain {
    /// Drains all queued frames from every lock-free ring buffer, retaining only the freshest
    /// frame per modality so live perception never lags behind stale backlog.
    #[must_use]
    pub fn drain_latest(&mut self) -> DrainedSensory {
        let mut latest_audio: Option<AudioFrame> = None;
        let mut dropped_audio = 0_usize;
        while let Ok(frame) = self.audio.pop() {
            if latest_audio.is_some() {
                dropped_audio += 1;
            }
            latest_audio = Some(frame);
        }

        let mut latest_video: Option<VideoFrame> = None;
        let mut dropped_video = 0_usize;
        while let Ok(frame) = self.video.pop() {
            if latest_video.is_some() {
                dropped_video += 1;
            }
            latest_video = Some(frame);
        }

        let mut latest_text: Option<TextFrame> = None;
        let mut dropped_text = 0_usize;
        while let Ok(frame) = self.text.pop() {
            if latest_text.is_some() {
                dropped_text += 1;
            }
            latest_text = Some(frame);
        }

        let has_fresh_data =
            latest_audio.is_some() || latest_video.is_some() || latest_text.is_some();

        let audio_emb = if let Some(a) = latest_audio {
            self.last_user_speaking = a.user_speaking;
            self.last_clause_completion = a.clause_completion;
            self.last_backchannel_cue = a.backchannel_cue;
            Some(a.embedding)
        } else {
            None
        };

        let input = SensoryInput {
            vision: latest_video.map(|v| v.embedding),
            audio: audio_emb,
            text: latest_text.map(|t| t.embedding),
            user_speaking: self.last_user_speaking,
            clause_completion: self.last_clause_completion,
            backchannel_cue: self.last_backchannel_cue,
        };

        DrainedSensory {
            input,
            dropped_audio,
            dropped_video,
            dropped_text,
            has_fresh_data,
        }
    }
}

/// Constructs a paired lock-free `(SensoryIngress, SensoryDrain)` channel set with per-modality
/// ring capacity `ring_capacity`.
#[must_use]
pub fn create_sensory_channels(ring_capacity: usize) -> (SensoryIngress, SensoryDrain) {
    let cap = ring_capacity.max(2);
    let (a_tx, a_rx) = RingBuffer::new(cap);
    let (v_tx, v_rx) = RingBuffer::new(cap);
    let (t_tx, t_rx) = RingBuffer::new(cap);

    (
        SensoryIngress {
            audio: a_tx,
            video: v_tx,
            text: t_tx,
        },
        SensoryDrain {
            audio: a_rx,
            video: v_rx,
            text: t_rx,
            last_user_speaking: 0.0,
            last_clause_completion: 1.0,
            last_backchannel_cue: 0.0,
        },
    )
}
