import dataclasses
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
from colorlog import ColoredFormatter
from PIL import Image
from torchvision.transforms import v2

from lib.flow_matching import FlowMatching
from tv_audioremover.audio_model import TVAudioRemover
from tv_audioremover.feature_extractor import FeaturesUtils
from tv_audioremover.media_utils import (ImageData, MediaClipData, encode_media_with_sound,
                                       extract_video_segments, remux_media_with_sound)
from tv_audioremover.temporal_config import DEFAULT_44K_CONFIG, TemporalConfiguration


__all__ = [
    'FeaturesUtils',
    'FlowMatching',
    'ModelConfig',
    'all_model_cfg',
    'separate',
    'load_audio_mixture',
    'prepare_audio_mixture',
    'load_video',
    'load_image',
    'make_video',
    'make_video_from_video_and_audio',
    'setup_eval_logging',
]


log = logging.getLogger(__name__)


@dataclasses.dataclass
class ModelConfig:
    """Checkpoint locations and temporal configuration for a separation model."""

    model_name: str
    model_path: Path
    vae_path: Path
    mode: str = '44k'
    synchformer_ckpt: Path = dataclasses.field(
        default_factory=lambda: Path('./model_weights/ext_weights/synchformer_state_dict.pth'))

    @property
    def seq_cfg(self) -> TemporalConfiguration:
        if self.mode != '44k':
            raise ValueError(f'Unsupported model mode: {self.mode}')
        return dataclasses.replace(DEFAULT_44K_CONFIG)


all_model_cfg: dict[str, ModelConfig] = {
    'tv-audioremover-lite': ModelConfig(
        model_name='tv-audioremover-lite',
        model_path=Path('./model_weights/weights/tv-audioremover-lite.pth'),
        vae_path=Path('./model_weights/ext_weights/v1-44.pth')),
}


def _encode_visual_conditions(clip_video: Optional[torch.Tensor], sync_video: Optional[torch.Tensor],
                              *, batch_size: int, feature_utils: FeaturesUtils, net: TVAudioRemover,
                              clip_batch_size: int, sync_batch_size: int,
                              image_input: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract shared visual conditions, falling back to learned empty features."""
    if clip_video is None:
        clip_features = net.get_empty_clip_sequence(batch_size)
    else:
        clip_features = feature_utils.encode_video_with_clip(
            clip_video.to(feature_utils.device, feature_utils.dtype, non_blocking=True),
            batch_size=clip_batch_size)
        if image_input:
            clip_features = clip_features.expand(-1, net.clip_seq_len, -1)
    if sync_video is None or image_input:
        sync_features = net.get_empty_sync_sequence(batch_size)
    else:
        sync_features = feature_utils.encode_video_with_sync(
            sync_video.to(feature_utils.device, feature_utils.dtype, non_blocking=True),
            batch_size=sync_batch_size)
    return clip_features, sync_features


@torch.inference_mode()
def separate(
    clip_video: Optional[torch.Tensor],
    sync_video: Optional[torch.Tensor],
    text: Optional[list[str]],
    audio_mixture: torch.Tensor,
    *,
    feature_utils: FeaturesUtils,
    net: TVAudioRemover,
    fm: FlowMatching,
    rng: torch.Generator,
    cfg_strength: float,
    clip_batch_size_multiplier: int = 40,
    sync_batch_size_multiplier: int = 40,
    image_input: bool = False,
) -> torch.Tensor:
    """Separate the instructed sound using mixed-audio latents and visual conditions."""
    if audio_mixture.ndim != 2 or audio_mixture.shape[0] == 0:
        raise ValueError('audio_mixture must have shape (B, samples) with a nonempty batch')
    batch_size = audio_mixture.shape[0]
    if text is not None and len(text) != batch_size:
        raise ValueError('Prompt batches must match the mixed-audio batch')
    for video in (clip_video, sync_video):
        if video is not None and (video.ndim != 5 or video.shape[0] != batch_size):
            raise ValueError('Video batches must have shape (B, T, C, H, W) matching the audio')
    if clip_batch_size_multiplier <= 0 or sync_batch_size_multiplier <= 0:
        raise ValueError('Encoder batch-size multipliers must be positive')
    device, dtype = feature_utils.device, feature_utils.dtype
    clip_features, sync_features = _encode_visual_conditions(
        clip_video, sync_video, batch_size=batch_size, feature_utils=feature_utils, net=net,
        clip_batch_size=batch_size * clip_batch_size_multiplier,
        sync_batch_size=batch_size * sync_batch_size_multiplier, image_input=image_input)
    text_features = (feature_utils.encode_text(text) if text is not None
                     else net.get_empty_string_sequence(batch_size))
    distribution = feature_utils.encode_audio(audio_mixture.to(device=device, dtype=dtype))
    latent_mean = distribution.mean.detach().transpose(1, 2)
    latent_std = distribution.std.detach().transpose(1, 2)
    audio_condition = net.normalize(latent_mean + latent_std *
                                    torch.empty_like(latent_mean).normal_(generator=rng))
    initial_latents = torch.randn(batch_size, net.latent_seq_len, net.latent_dim,
                                  device=device, dtype=dtype, generator=rng)
    conditions = net.preprocess_conditions(clip_features, sync_features, text_features, audio_condition)
    empty_conditions = net.get_empty_conditions(batch_size, audio_condition=audio_condition)

    def guided_flow(timesteps: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        return net.ode_wrapper(timesteps, latents, conditions, empty_conditions, cfg_strength)

    separated_latents = net.unnormalize(fm.to_data(guided_flow, initial_latents))
    return feature_utils.vocode(feature_utils.decode(separated_latents))


def load_audio_mixture(audio_path: Path, *, sequence_config: TemporalConfiguration,
                       device: str, dtype: torch.dtype) -> torch.Tensor:
    """Resample, downmix, and align the mixture to the codec's latent stride."""
    waveform, sample_rate = torchaudio.load(str(audio_path))
    return prepare_audio_mixture(waveform, sample_rate, sequence_config=sequence_config,
                                  device=device, dtype=dtype)


def prepare_audio_mixture(waveform: torch.Tensor, sample_rate: int, *,
                           sequence_config: TemporalConfiguration,
                           device: str, dtype: torch.dtype) -> torch.Tensor:
    """Apply the requested duration before padding to the codec's latent stride."""
    if waveform.ndim != 2 or min(waveform.shape) == 0 or sample_rate <= 0:
        raise ValueError('Input audio must have shape (channels, samples) and a positive sample rate')
    if sample_rate != sequence_config.audio_sample_rate:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sample_rate, new_freq=sequence_config.audio_sample_rate)(waveform)
    if waveform.shape[0] != 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    sample_count = sequence_config.total_audio_sample_count
    waveform = waveform[..., :sequence_config.output_audio_sample_count]
    waveform = torch.nn.functional.pad(waveform, (0, sample_count - waveform.shape[-1]))
    return waveform.to(device=device, dtype=dtype)


def setup_eval_logging(log_level: int = logging.INFO) -> None:
    formatter = ColoredFormatter(
        '[%(log_color)s%(levelname)-8s%(reset)s]: %(log_color)s%(message)s%(reset)s')
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logging.basicConfig(level=log_level, handlers=[handler])


_CLIP_SIZE = 384
_CLIP_FPS = 8.0

_SYNC_SIZE = 224
_SYNC_FPS = 25.0


def _build_video_transforms() -> tuple:
    """Build the shared CLIP and Synchformer frame preprocessing pipelines."""
    clip_transform = v2.Compose([
        v2.Resize((_CLIP_SIZE, _CLIP_SIZE), interpolation=v2.InterpolationMode.BICUBIC),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])

    sync_transform = v2.Compose([
        v2.Resize(_SYNC_SIZE, interpolation=v2.InterpolationMode.BICUBIC),
        v2.CenterCrop(_SYNC_SIZE),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    return clip_transform, sync_transform


def load_video(video_path: Path, total_duration: float, load_all_frames: bool = True) -> MediaClipData:

    clip_transform, sync_transform = _build_video_transforms()

    output_frames, frame_sequence, original_frame_rate = extract_video_segments(
        video_path,
        frame_rate_transforms=[(_CLIP_FPS, clip_transform), (_SYNC_FPS, sync_transform)],
        start_time=0,
        end_time=total_duration,
        extract_all_frames=load_all_frames)
    clip_embeddings, sync_embeddings = output_frames
    clip_embeddings = _align_video_frames(clip_embeddings, max(1, int(_CLIP_FPS * total_duration)), 'CLIP')
    sync_embeddings = _align_video_frames(sync_embeddings, max(16, int(_SYNC_FPS * total_duration)),
                                           'Synchformer')
    if load_all_frames:
        frame_count = max(1, int(original_frame_rate * total_duration))
        frame_sequence = frame_sequence[:frame_count]
        if len(frame_sequence) < frame_count:
            frame_sequence.extend([frame_sequence[-1]] * (frame_count - len(frame_sequence)))

    media_data = MediaClipData(
        total_duration=total_duration,
        frame_rate=original_frame_rate,
        clip_embeddings=clip_embeddings,
        sync_embeddings=sync_embeddings,
        frame_sequence=frame_sequence if load_all_frames else None,
    )
    return media_data


def _align_video_frames(frames: torch.Tensor, frame_count: int, encoder_name: str) -> torch.Tensor:
    """Preserve the requested audio duration by repeating the last visual frame if needed."""
    if frames.shape[0] < frame_count:
        log.warning('%s video frames are too short (%d < %d); repeating the last frame',
                    encoder_name, frames.shape[0], frame_count)
        padding = frames[-1:].expand(frame_count - frames.shape[0], -1, -1, -1)
        frames = torch.cat((frames, padding), dim=0)
    return frames[:frame_count]


def load_image(image_path: Path) -> ImageData:
    clip_transform, sync_transform = _build_video_transforms()

    image = Image.open(image_path).convert('RGB')
    frame = np.array(image)

    width, height = image.size
    even_width = width if width % 2 == 0 else width + 1
    even_height = height if height % 2 == 0 else height + 1

    if (width != even_width) or (height != even_height):
        image = image.resize((even_width, even_height), Image.BICUBIC)
        frame = np.array(image)

    clip_chunk = torch.from_numpy(frame).unsqueeze(0).permute(0, 3, 1, 2)
    sync_chunk = torch.from_numpy(frame).unsqueeze(0).permute(0, 3, 1, 2)

    clip_embeddings = clip_transform(clip_chunk)
    sync_embeddings = sync_transform(sync_chunk)

    media_data = ImageData(
        clip_embeddings=clip_embeddings,
        sync_embeddings=sync_embeddings,
        original_frame=frame,
    )
    return media_data


def make_video(media_data: MediaClipData, output_path: Path, audio: torch.Tensor, sampling_rate: int):
    encode_media_with_sound(media_data, output_path, audio, sampling_rate)


def make_video_from_video_and_audio(video_path: Path, output_path: Path, audio: torch.Tensor, sampling_rate: int):
    remux_media_with_sound(video_path, audio, output_path, sampling_rate)
