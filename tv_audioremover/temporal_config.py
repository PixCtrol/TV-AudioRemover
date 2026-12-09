import math
from dataclasses import dataclass


@dataclass
class TemporalConfiguration:
    """Temporal parameters shared by audio preprocessing and visual conditioning."""

    total_time_seconds: float = 8.0
    audio_sample_rate: int = 44100
    spec_frame_frequency: int = 512
    latent_reduction_factor: int = 2
    clip_frame_frequency: int = 8
    sync_frame_frequency: int = 25
    sync_segment_frame_count: int = 16
    sync_stride_frames: int = 8
    sync_downsampling_factor: int = 2

    def __post_init__(self) -> None:
        for parameter_name, parameter_value in vars(self).items():
            if not math.isfinite(parameter_value) or parameter_value <= 0:
                raise ValueError(f'{parameter_name} must be finite and positive')

    @property
    def output_audio_sample_count(self) -> int:
        """Requested waveform length before the codec's internal stride padding."""
        return max(1, round(self.total_time_seconds * self.audio_sample_rate))

    @property
    def total_audio_sample_count(self) -> int:
        return self.latent_sequence_length * self.spec_frame_frequency * self.latent_reduction_factor

    @property
    def latent_sequence_length(self) -> int:
        return math.ceil(self.total_time_seconds * self.audio_sample_rate /
                         (self.spec_frame_frequency * self.latent_reduction_factor))

    @property
    def clip_sequence_length(self) -> int:
        return max(1, int(self.total_time_seconds * self.clip_frame_frequency))

    @property
    def sync_sequence_length(self) -> int:
        frame_count = self.total_time_seconds * self.sync_frame_frequency
        segment_count = (frame_count - self.sync_segment_frame_count) // self.sync_stride_frames + 1
        segment_count = max(1, segment_count)
        return int(segment_count * self.sync_segment_frame_count / self.sync_downsampling_factor)


DEFAULT_44K_CONFIG = TemporalConfiguration()
