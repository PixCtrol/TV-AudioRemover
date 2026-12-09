import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.rotary_embeddings import compute_rope_rotations
from lib.embeddings import TimestepEmbedder
from tv_audioremover.neural_blocks import MLP, ChannelLastConv1d, ConvMLP
from tv_audioremover.attention_layers import FinalBlock, JointBlock, MMDitSingleBlock

log = logging.getLogger()


@dataclass
class PreprocessedConditions:
    clip_features: torch.Tensor
    sync_features: torch.Tensor
    text_features: torch.Tensor
    clip_condition: torch.Tensor
    text_condition: torch.Tensor
    audio_condition: torch.Tensor


class TVAudioRemover(nn.Module):
    """Flow network conditioned on video, T5 instructions, and mixed-audio latents."""

    def __init__(self,
                 *,
                 latent_dim: int,
                 clip_dim: int,
                 sync_dim: int,
                 text_dim: int,
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 clip_seq_len: int,
                 sync_seq_len: int,
                 text_seq_len: int = 77,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 empty_string_feat: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError('hidden_dim must be positive and divisible by num_heads')
        if not 0 <= fused_depth < depth:
            raise ValueError('fused_depth must be smaller than depth and non-negative')

        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._clip_seq_len = clip_seq_len
        self._sync_seq_len = sync_seq_len
        self._text_seq_len = text_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self._initialize_input_projections(latent_dim, clip_dim, sync_dim, text_dim, hidden_dim)
        self._initialize_output_layers(hidden_dim, latent_dim)
        self._initialize_transformer_blocks(hidden_dim, num_heads, depth, fused_depth, mlp_ratio)

        if latent_mean is None:
            assert latent_std is None
            latent_mean = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
            latent_std = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
        else:
            assert latent_std is not None
            assert latent_mean.numel() == latent_dim, f'{latent_mean.numel()=} != {latent_dim=}'
        if empty_string_feat is None:
            empty_string_feat = torch.zeros((text_seq_len, text_dim))

        self.latent_mean = nn.Parameter(latent_mean.view(1, 1, -1), requires_grad=False)
        self.latent_std = nn.Parameter(latent_std.view(1, 1, -1), requires_grad=False)
        self.empty_string_feat = nn.Parameter(empty_string_feat, requires_grad=False)
        self.empty_clip_feat = nn.Parameter(torch.zeros(1, clip_dim), requires_grad=True)
        self.empty_sync_feat = nn.Parameter(torch.zeros(1, sync_dim), requires_grad=True)

        self.initialize_weights()
        self.initialize_rotations()

    def _initialize_input_projections(self, latent_dim: int, clip_dim: int, sync_dim: int,
                                      text_dim: int, hidden_dim: int) -> None:
        """Build modality projections without changing checkpoint parameter names."""
        self.audio_input_proj = nn.Sequential(
            ChannelLastConv1d(latent_dim * 2, hidden_dim, kernel_size=7, padding=3),
            nn.SELU(),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7, padding=3),
        )

        self.clip_input_proj = nn.Sequential(
            nn.Linear(clip_dim, hidden_dim),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
        )

        self.sync_input_proj = nn.Sequential(
            ChannelLastConv1d(sync_dim, hidden_dim, kernel_size=7, padding=3),
            nn.SELU(),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
        )

        self.text_input_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            MLP(hidden_dim, hidden_dim * 4),
        )

        self.clip_cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.text_cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.visual_cond_mlp = MLP(hidden_dim, hidden_dim * 4)
        self.text_cond_mlp = MLP(hidden_dim, hidden_dim * 4)
        # each synchformer output segment has 8 feature frames
        self.sync_pos_emb = nn.Parameter(torch.zeros((1, 1, 8, sync_dim)))

    def _initialize_output_layers(self, hidden_dim: int, latent_dim: int) -> None:
        """Initialize the output projection and timestep embedding."""
        self.final_layer = FinalBlock(hidden_dim, latent_dim)

        self.t_embed = TimestepEmbedder(hidden_dim,
                                        frequency_embedding_size=256,
                                        max_period=10000)

    def _initialize_transformer_blocks(self, hidden_dim: int, num_heads: int, depth: int,
                                       fused_depth: int, mlp_ratio: float) -> None:
        """Build joint multimodal blocks followed by fused audio blocks."""
        self.joint_blocks = nn.ModuleList([
            JointBlock(hidden_dim,
                       num_heads,
                       mlp_ratio=mlp_ratio,
                       pre_only=(block_index == depth - fused_depth - 1))
            for block_index in range(depth - fused_depth)
        ])

        self.fused_blocks = nn.ModuleList([
            MMDitSingleBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=3, padding=1)
            for block_index in range(fused_depth)
        ])

    def initialize_rotations(self):
        base_freq = 1.0
        latent_rot = compute_rope_rotations(self._latent_seq_len,
                                            self.hidden_dim // self.num_heads,
                                            10000,
                                            freq_scaling=base_freq,
                                            device=self.device)
        clip_rot = compute_rope_rotations(self._clip_seq_len,
                                          self.hidden_dim // self.num_heads,
                                          10000,
                                          freq_scaling=base_freq * self._latent_seq_len /
                                          self._clip_seq_len,
                                          device=self.device)

        self.latent_rot = nn.Buffer(latent_rot, persistent=False)
        self.clip_rot = nn.Buffer(clip_rot, persistent=False)

    def update_seq_lengths(self, latent_seq_len: int, clip_seq_len: int, sync_seq_len: int) -> None:
        if min(latent_seq_len, clip_seq_len, sync_seq_len) <= 0 or sync_seq_len % 8:
            raise ValueError('Sequence lengths must be positive and sync_seq_len divisible by 8')
        self._latent_seq_len = latent_seq_len
        self._clip_seq_len = clip_seq_len
        self._sync_seq_len = sync_seq_len
        self.initialize_rotations()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.clip_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.clip_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

        nn.init.constant_(self.sync_pos_emb, 0)
        nn.init.constant_(self.empty_clip_feat, 0)
        nn.init.constant_(self.empty_sync_feat, 0)

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        return latents.sub_(self.latent_mean).div_(self.latent_std)

    def unnormalize(self, latents: torch.Tensor) -> torch.Tensor:
        return latents.mul_(self.latent_std).add_(self.latent_mean)

    def preprocess_conditions(self, clip_features: torch.Tensor, sync_features: torch.Tensor,
                              text_features: torch.Tensor, audio_condition: torch.Tensor) -> PreprocessedConditions:
        """Project each modality and align temporal features with the audio latent sequence."""
        batch_size = audio_condition.shape[0]
        for name, features, sequence_length in (
            ('CLIP', clip_features, self._clip_seq_len),
            ('Synchformer', sync_features, self._sync_seq_len),
            ('T5', text_features, self._text_seq_len),
        ):
            if features.ndim != 3 or features.shape[:2] != (batch_size, sequence_length):
                raise ValueError(f'{name} features must have shape (B, {sequence_length}, D)')
        if audio_condition.shape != (batch_size, self._latent_seq_len, self.latent_dim):
            raise ValueError('Mixed-audio latents do not match the current sequence configuration')

        batch_size = clip_features.shape[0]

        # B * num_segments (24) * 8 * 768
        num_sync_segments = self._sync_seq_len // 8
        sync_features = sync_features.view(batch_size, num_sync_segments, 8, -1) + self.sync_pos_emb
        sync_features = sync_features.flatten(1, 2)  # (B, VN, D)

        clip_features = self.clip_input_proj(clip_features)   # (B, VN, D)
        sync_features = self.sync_input_proj(sync_features)   # (B, VN, D)
        text_features = self.text_input_proj(text_features)   # (B, VN, D)

        # upsample sync features to match audio length
        sync_features = sync_features.transpose(1, 2)  # (B, D, VN)
        sync_features = F.interpolate(sync_features, size=self._latent_seq_len, mode='nearest-exact')
        sync_features = sync_features.transpose(1, 2)  # (B, N, D)

        clip_condition = self.clip_cond_proj(clip_features.mean(dim=1))  # (B, D)
        text_condition = self.text_cond_proj(text_features.mean(dim=1))  # (B, D)

        return PreprocessedConditions(clip_features=clip_features,
                                      sync_features=sync_features,
                                      text_features=text_features,
                                      clip_condition=clip_condition,
                                      text_condition=text_condition,
                                      audio_condition=audio_condition)

    def predict_flow(self, latent: torch.Tensor, timesteps: torch.Tensor,
                     conditions: PreprocessedConditions) -> torch.Tensor:
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'

        clip_features = conditions.clip_features
        sync_features = conditions.sync_features
        text_features = conditions.text_features
        clip_condition = conditions.clip_condition
        text_condition = conditions.text_condition
        audio_condition = conditions.audio_condition

        latent = torch.cat([latent, audio_condition], dim=2)
        latent = self.audio_input_proj(latent)   # (B, N, D)
        visual_condition = self.visual_cond_mlp(clip_condition)
        text_global_condition = self.text_cond_mlp(text_condition)

        global_condition = self.t_embed(timesteps).unsqueeze(1) + visual_condition.unsqueeze(1)
        temporal_condition = global_condition + sync_features

        for block in self.joint_blocks:
            latent, clip_features, text_features = block(latent, clip_features, text_features, global_condition,
                                           text_global_condition.unsqueeze(1), temporal_condition,
                                           self.latent_rot, self.clip_rot)

        for block in self.fused_blocks:
            latent = block(latent, temporal_condition, self.latent_rot)

        # Preserve global conditioning here for compatibility with released weights.
        flow = self.final_layer(latent, global_condition)
        return flow

    def forward(self, latent: torch.Tensor, clip_features: torch.Tensor, sync_features: torch.Tensor,
                text_features: torch.Tensor, audio_condition: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        conditions = self.preprocess_conditions(clip_features, sync_features, text_features, audio_condition)
        return self.predict_flow(latent, timesteps, conditions)

    def get_empty_string_sequence(self, batch_size: int) -> torch.Tensor:
        return self.empty_string_feat.unsqueeze(0).expand(batch_size, -1, -1)

    def get_empty_clip_sequence(self, batch_size: int) -> torch.Tensor:
        return self.empty_clip_feat.unsqueeze(0).expand(batch_size, self._clip_seq_len, -1)

    def get_empty_sync_sequence(self, batch_size: int) -> torch.Tensor:
        return self.empty_sync_feat.unsqueeze(0).expand(batch_size, self._sync_seq_len, -1)

    def get_empty_conditions(
            self,
            batch_size: int,
            audio_condition: torch.Tensor) -> PreprocessedConditions:
        conditions = self.preprocess_conditions(
            self.get_empty_clip_sequence(batch_size),
            self.get_empty_sync_sequence(batch_size),
            self.get_empty_string_sequence(batch_size),
            audio_condition,
        )
        return conditions

    def ode_wrapper(self, timesteps: torch.Tensor, latent: torch.Tensor,
                    conditions: PreprocessedConditions,
                    empty_conditions: PreprocessedConditions,
                    cfg_strength: float) -> torch.Tensor:
        timesteps = timesteps * torch.ones(len(latent), device=latent.device, dtype=latent.dtype)
        if cfg_strength < 1.0:
            return self.predict_flow(latent, timesteps, conditions)
        return (cfg_strength * self.predict_flow(latent, timesteps, conditions) +
                (1 - cfg_strength) * self.predict_flow(latent, timesteps, empty_conditions))

    def load_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        state_dict = dict(state_dict)
        for key in ('t_embed.freqs', 'latent_rot', 'clip_rot'):
            state_dict.pop(key, None)
        self.load_state_dict(state_dict, strict=True)

    @property
    def device(self) -> torch.device:
        return self.latent_mean.device

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len

    @property
    def clip_seq_len(self) -> int:
        return self._clip_seq_len

    @property
    def sync_seq_len(self) -> int:
        return self._sync_seq_len


def _lite_44k(**kwargs) -> TVAudioRemover:
    num_heads = 7
    return TVAudioRemover(latent_dim=40,
                          clip_dim=1024,
                          sync_dim=768,
                          text_dim=1024,
                          hidden_dim=64 * num_heads,
                          depth=12,
                          fused_depth=8,
                          num_heads=num_heads,
                          latent_seq_len=345,
                          clip_seq_len=64,
                          sync_seq_len=192,
                          **kwargs)


def create_tv_audioremover(name: str, **kwargs) -> TVAudioRemover:
    if name == 'tv-audioremover-lite':
        return _lite_44k(**kwargs)
    raise ValueError(f'Unknown model name: {name}')
