from pathlib import Path
from typing import Optional

import torch
from einops import rearrange
from open_clip import create_model_from_pretrained
from torch import nn
from torchvision.transforms import Normalize
from transformers import AutoTokenizer, T5EncoderModel

from lib.autoencoder import AutoEncoderModule
from lib.distributions import DiagonalGaussianDistribution
from lib.mel_converter import get_mel_converter
from lib.synchformer import Synchformer


class FeaturesUtils(nn.Module):
    """Frozen CLIP, Synchformer, T5, and audio-codec feature extraction."""

    def __init__(
        self,
        *,
        tod_vae_ckpt: Optional[Path] = None,
        synchformer_ckpt: Optional[Path] = None,
        enable_conditions: bool = True,
        mode: str = '44k',
        need_vae_encoder: bool = True,
        t5_model_name: Optional[str] = None,
    ) -> None:
        super().__init__()
        if mode != '44k':
            raise ValueError('TV-AudioRemover supports only the 44k audio codec')
        self._initialize_visual_encoders(enable_conditions, synchformer_ckpt)
        self._initialize_text_encoder(t5_model_name)
        self._initialize_audio_codec(tod_vae_ckpt, mode, need_vae_encoder)
        self.requires_grad_(False)
        self.eval()

    def _initialize_visual_encoders(self, enabled: bool, checkpoint: Optional[Path]) -> None:
        """Load the shared CLIP image encoder and temporal Synchformer encoder."""
        self.clip_model = None
        self.synchformer = None
        if not enabled:
            return
        if checkpoint is None:
            raise ValueError('synchformer_ckpt is required when visual conditions are enabled')
        self.clip_model = create_model_from_pretrained(
            'hf-hub:apple/DFN5B-CLIP-ViT-H-14-384', return_transform=False)
        self.clip_preprocess = Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711])
        self.synchformer = Synchformer()
        self.synchformer.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))

    def _initialize_text_encoder(self, model_name: Optional[str]) -> None:
        """Keep the T5 hidden-state conditioning used by TV-AudioRemover weights."""
        self.t5_model = None
        self.t5_tokenizer = None
        if model_name is not None:
            self.t5_model = T5EncoderModel.from_pretrained(model_name)
            self.t5_tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _initialize_audio_codec(self, checkpoint: Optional[Path], mode: str,
                                need_encoder: bool) -> None:
        self.tod = None
        if checkpoint is not None:
            self.mel_converter = get_mel_converter(mode)
            self.tod = AutoEncoderModule(vae_ckpt_path=checkpoint, mode=mode,
                                         need_vae_encoder=need_encoder)

    def compile(self) -> None:
        if self.clip_model is not None:
            self.clip_model.encode_image = torch.compile(self.clip_model.encode_image)
        if self.synchformer is not None:
            self.synchformer = torch.compile(self.synchformer)
        if self.t5_model is not None:
            self.t5_model = torch.compile(self.t5_model)
        if self.tod is not None:
            self.decode = torch.compile(self.decode)
            self.vocode = torch.compile(self.vocode)

    def train(self, mode: bool = True) -> 'FeaturesUtils':
        return super().train(False)

    @staticmethod
    def _validate_video(frames: torch.Tensor, image_size: int, batch_size: int) -> None:
        if frames.ndim != 5 or tuple(frames.shape[2:]) != (3, image_size, image_size):
            raise ValueError(f'Expected video shape (B, T, 3, {image_size}, {image_size})')
        if frames.shape[0] == 0 or frames.shape[1] == 0 or batch_size == 0:
            raise ValueError('Video and encoder batches must not be empty')

    @torch.inference_mode()
    def encode_video_with_clip(self, frames: torch.Tensor, batch_size: int = -1) -> torch.Tensor:
        if self.clip_model is None:
            raise RuntimeError('CLIP is not loaded')
        self._validate_video(frames, 384, batch_size)
        video_batch_size, frame_count = frames.shape[:2]
        frames = rearrange(self.clip_preprocess(frames), 'b t c h w -> (b t) c h w')
        if batch_size < 0:
            batch_size = video_batch_size * frame_count
        features = [self.clip_model.encode_image(frames[start:start + batch_size], normalize=True)
                    for start in range(0, frames.shape[0], batch_size)]
        return rearrange(torch.cat(features), '(b t) d -> b t d', b=video_batch_size)

    @torch.inference_mode()
    def encode_video_with_sync(self, frames: torch.Tensor, batch_size: int = -1) -> torch.Tensor:
        if self.synchformer is None:
            raise RuntimeError('Synchformer is not loaded')
        self._validate_video(frames, 224, batch_size)
        video_batch_size, frame_count = frames.shape[:2]
        segment_size, stride = 16, 8
        if frame_count < segment_size:
            raise ValueError(f'Synchformer requires at least {segment_size} frames')
        segments = torch.stack([frames[:, start:start + segment_size]
                                for start in range(0, frame_count - segment_size + 1, stride)], dim=1)
        segments = rearrange(segments, 'b s t c h w -> (b s) 1 t c h w')
        if batch_size < 0:
            batch_size = video_batch_size
        features = [self.synchformer(segments[start:start + batch_size])
                    for start in range(0, segments.shape[0], batch_size)]
        return rearrange(torch.cat(features), '(b s) 1 t d -> b (s t) d', b=video_batch_size)

    @torch.inference_mode()
    def encode_text(self, text: list[str], max_length: int = 77) -> torch.Tensor:
        """Encode removal instructions as fixed-length T5 hidden states."""
        if self.t5_model is None or self.t5_tokenizer is None:
            raise RuntimeError('T5 is not loaded')
        tokens = self.t5_tokenizer(text, return_tensors='pt', padding='max_length',
                                   truncation=True, max_length=max_length).to(self.device)
        return self.t5_model(input_ids=tokens.input_ids,
                             attention_mask=tokens.attention_mask).last_hidden_state

    @torch.inference_mode()
    def encode_audio(self, waveform: torch.Tensor) -> DiagonalGaussianDistribution:
        if self.tod is None:
            raise RuntimeError('VAE is not loaded')
        return self.tod.encode(self.mel_converter(waveform))

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        if self.tod is None:
            raise RuntimeError('VAE is not loaded')
        return self.tod.decode(latents.transpose(1, 2))

    @torch.inference_mode()
    def vocode(self, spectrogram: torch.Tensor) -> torch.Tensor:
        if self.tod is None:
            raise RuntimeError('VAE is not loaded')
        return self.tod.vocode(spectrogram)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype
