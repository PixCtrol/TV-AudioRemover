from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

from lib.rotary_embeddings import apply_rope
from tv_audioremover.neural_blocks import MLP, ChannelLastConv1d, ConvMLP


def modulate(inputs: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return inputs * (1 + scale) + shift


def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Compute joint attention with contiguous tensors for cuDNN compatibility."""
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    output = F.scaled_dot_product_attention(query, key, value)
    output = rearrange(output, 'b h n d -> b n (h d)').contiguous()
    return output


class SelfAttention(nn.Module):
    """Self-attention module with rotary position embeddings"""

    def __init__(self, dim: int, nheads: int):
        """
        Initialize self-attention module

        Args:
            dim: Dimension of input features
            nheads: Number of attention heads
        """
        super().__init__()

        # Validate inputs
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if nheads <= 0:
            raise ValueError(f"nheads must be positive, got {nheads}")
        if dim % nheads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by nheads ({nheads})")

        self.dim = dim
        self.nheads = nheads
        self.head_dim = dim // nheads

        # Initialize components
        self._initialize_components()

    def _initialize_components(self):
        """Initialize all components of the self-attention module"""
        # QKV projection layer
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)

        # Normalization layers for query and key
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

        # Rearrange layer for splitting QKV into heads
        self.split_into_heads = Rearrange(
            'b n (h d j) -> b h n d j',
            h=self.nheads,
            d=self.head_dim,
            j=3
        )

    def _project_qkv(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Project input to query, key, and value

        Args:
            inputs: Input tensor of shape (B, N, D)

        Returns:
            Tuple of (query, key, value) tensors each of shape (B, H, N, D_head)
        """
        # Project to QKV
        qkv = self.qkv(inputs)

        # Split into Q, K, V and reshape for multi-head attention
        qkv_split = self.split_into_heads(qkv)

        # Separate Q, K, V
        query, key, value = qkv_split.chunk(3, dim=-1)

        # Remove last dimension
        query = query.squeeze(-1)
        key = key.squeeze(-1)
        value = value.squeeze(-1)

        return query, key, value

    def _normalize_qk(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RMS normalization to query and key

        Args:
            query: Query tensor
            key: Key tensor

        Returns:
            Normalized query and key tensors
        """
        normalized_query = self.q_norm(query)
        normalized_key = self.k_norm(key)

        return normalized_query, normalized_key

    def _apply_rotary_embeddings(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        rot: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embeddings to query and key

        Args:
            query: Query tensor
            key: Key tensor
            rot: Rotary embedding tensor (optional)

        Returns:
            Query and key tensors with rotary embeddings applied
        """
        if rot is not None:
            rotated_query = apply_rope(query, rot)
            rotated_key = apply_rope(key, rot)
            return rotated_query, rotated_key

        return query, key

    def pre_attention(
        self,
        inputs: torch.Tensor,
        rot: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pre-attention processing: project, normalize, and apply rotary embeddings

        Args:
            inputs: Input tensor of shape (B, N, D)
            rot: Rotary embedding tensor (optional)

        Returns:
            Tuple of (query, key, value) tensors
        """
        # Project to QKV
        query, key, value = self._project_qkv(inputs)

        # Normalize Q and K
        query, key = self._normalize_qk(query, key)

        # Apply rotary embeddings
        query, key = self._apply_rotary_embeddings(query, key, rot)

        return query, key, value

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of self-attention

        Args:
            inputs: Input tensor of shape (B, N, D)

        Returns:
            Output tensor of shape (B, N, D)
        """
        # Pre-attention processing
        query, key, value = self.pre_attention(inputs, rot=None)

        # Compute attention
        output = attention(query, key, value)

        return output


class MMDitSingleBlock(nn.Module):
    """Single block of MMDiT with optional pre-only mode"""

    def __init__(
        self,
        dim: int,
        nhead: int,
        mlp_ratio: float = 4.0,
        pre_only: bool = False,
        kernel_size: int = 7,
        padding: int = 3
    ):
        """
        Initialize MMDit single block

        Args:
            dim: Dimension of input features
            nhead: Number of attention heads
            mlp_ratio: Ratio for MLP hidden dimension
            pre_only: If True, only pre-attention components are created
            kernel_size: Kernel size for convolution layers
            padding: Padding for convolution layers
        """
        super().__init__()

        # Validate inputs
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if nhead <= 0:
            raise ValueError(f"nhead must be positive, got {nhead}")
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")

        self.pre_only = pre_only
        self.dim = dim
        self.nhead = nhead
        self.mlp_ratio = mlp_ratio
        self.kernel_size = kernel_size
        self.padding = padding

        # Initialize components
        self._initialize_components()

    def _initialize_components(self):
        """Initialize all components based on pre_only flag"""
        # Normalization layer
        self.norm1 = nn.LayerNorm(self.dim, elementwise_affine=False)

        # Self-attention module
        self.attn = SelfAttention(self.dim, self.nhead)

        # Modulation layer
        self._initialize_modulation()

        # Additional components for full mode
        if not self.pre_only:
            self._initialize_full_mode_components()

    def _initialize_modulation(self):
        """Initialize modulation layer"""
        if self.pre_only:
            # Pre-only mode: shift and scale for attention only
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.dim, 2 * self.dim, bias=True)
            )
        else:
            # Full mode: shift, scale, and gate for attention and MLP
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.dim, 6 * self.dim, bias=True)
            )

    def _initialize_full_mode_components(self):
        """Initialize components for full mode (not pre-only)"""
        # Linear or convolutional layer for attention output
        if self.kernel_size == 1:
            self.linear1 = nn.Linear(self.dim, self.dim)
        else:
            self.linear1 = ChannelLastConv1d(
                self.dim,
                self.dim,
                kernel_size=self.kernel_size,
                padding=self.padding
            )

        # Second normalization layer
        self.norm2 = nn.LayerNorm(self.dim, elementwise_affine=False)

        # MLP layer
        if self.kernel_size == 1:
            self.ffn = MLP(self.dim, int(self.dim * self.mlp_ratio))
        else:
            self.ffn = ConvMLP(
                self.dim,
                int(self.dim * self.mlp_ratio),
                kernel_size=self.kernel_size,
                padding=self.padding
            )

    def _compute_modulation(self, conditioning: torch.Tensor) -> tuple:
        """
        Compute modulation parameters from condition

        Args:
            conditioning: Condition tensor of shape (B, D)

        Returns:
            Tuple of modulation parameters
        """
        modulation = self.adaLN_modulation(conditioning)

        if self.pre_only:
            # Pre-only mode: shift and scale for attention
            shift_msa, scale_msa = modulation.chunk(2, dim=-1)
            gate_msa = shift_mlp = scale_mlp = gate_mlp = None
        else:
            # Full mode: all modulation parameters
            (shift_msa, scale_msa, gate_msa,
             shift_mlp, scale_mlp, gate_mlp) = modulation.chunk(6, dim=-1)

        return (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def pre_attention(
        self,
        inputs: torch.Tensor,
        conditioning: torch.Tensor,
        rot: Optional[torch.Tensor]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple]:
        """
        Pre-attention processing

        Args:
            inputs: Input tensor of shape (B, N, D)
            conditioning: Condition tensor of shape (B, D)
            rot: Rotary embedding tensor (optional)

        Returns:
            Tuple of (QKV tensors, modulation parameters)
        """
        # Compute modulation parameters
        modulation_parameters = self._compute_modulation(conditioning)

        if self.pre_only:
            shift_msa, scale_msa = modulation_parameters[0], modulation_parameters[1]
            gate_msa = shift_mlp = scale_mlp = gate_mlp = None
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation_parameters

        # Apply modulation to input
        modulated_inputs = modulate(self.norm1(inputs), shift_msa, scale_msa)

        # Pre-attention processing
        query, key, value = self.attn.pre_attention(modulated_inputs, rot)

        return (query, key, value), (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attention(
        self,
        inputs: torch.Tensor,
        attention_output: torch.Tensor,
        conditioning: tuple[torch.Tensor]
    ) -> torch.Tensor:
        """
        Post-attention processing

        Args:
            inputs: Input tensor
            attention_output: Attention output
            conditioning: Modulation parameters

        Returns:
            Output tensor
        """
        # Return early if pre-only mode
        if self.pre_only:
            return inputs

        # Unpack modulation parameters
        gate_msa, shift_mlp, scale_mlp, gate_mlp = conditioning

        # Apply attention output with gate
        inputs = inputs + self.linear1(attention_output) * gate_msa

        # Apply modulation and MLP
        residual = modulate(self.norm2(inputs), shift_mlp, scale_mlp)
        inputs = inputs + self.ffn(residual) * gate_mlp

        return inputs

    def forward(
        self,
        inputs: torch.Tensor,
        cond: torch.Tensor,
        rot: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Forward pass of MMDit single block

        Args:
            inputs: Input tensor of shape (B, N, D)
            cond: Condition tensor of shape (B, D)
            rot: Rotary embedding tensor (optional)

        Returns:
            Output tensor of shape (B, N, D)
        """
        # Pre-attention processing
        input_qkv, input_conditions = self.pre_attention(inputs, cond, rot)

        # Compute attention
        attention_output = attention(*input_qkv)

        # Post-attention processing
        inputs = self.post_attention(inputs, attention_output, input_conditions)

        return inputs


class JointBlock(nn.Module):
    """Joint attention over audio latents, CLIP frames, and T5 instruction tokens."""

    def __init__(self, dim: int, nhead: int, mlp_ratio: float = 4.0,
                 pre_only: bool = False) -> None:
        super().__init__()
        self.pre_only = pre_only
        self._initialize_modality_blocks(dim, nhead, mlp_ratio)

    def _initialize_modality_blocks(self, dim: int, nhead: int, mlp_ratio: float) -> None:
        """Preserve the three-stream TV-AudioRemover architecture and weight names."""
        self.latent_block = MMDitSingleBlock(dim, nhead, mlp_ratio=mlp_ratio,
                                            kernel_size=3, padding=1)
        self.clip_block = MMDitSingleBlock(dim, nhead, mlp_ratio=mlp_ratio,
                                          pre_only=self.pre_only, kernel_size=3, padding=1)
        self.text_block = MMDitSingleBlock(dim, nhead, mlp_ratio=mlp_ratio,
                                          pre_only=self.pre_only, kernel_size=1, padding=0)

    @staticmethod
    def _concatenate_qkv(latent_qkv: tuple, clip_qkv: tuple, text_qkv: tuple) -> tuple:
        return tuple(torch.cat(modality_tensors, dim=2)
                     for modality_tensors in zip(latent_qkv, clip_qkv, text_qkv))

    @staticmethod
    def _split_attention_output(output: torch.Tensor, latent_length: int,
                                 clip_length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (output[:, :latent_length],
                output[:, latent_length:latent_length + clip_length],
                output[:, latent_length + clip_length:])

    def forward(self, latent: torch.Tensor, clip_features: torch.Tensor, text_features: torch.Tensor,
                global_condition: torch.Tensor, text_condition: torch.Tensor,
                temporal_condition: torch.Tensor, latent_rot: torch.Tensor,
                clip_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent_qkv, latent_modulation = self.latent_block.pre_attention(
            latent, temporal_condition, latent_rot)
        clip_qkv, clip_modulation = self.clip_block.pre_attention(
            clip_features, global_condition, clip_rot)
        text_qkv, text_modulation = self.text_block.pre_attention(
            text_features, text_condition, rot=None)
        output = attention(*self._concatenate_qkv(latent_qkv, clip_qkv, text_qkv))
        latent_output, clip_output, text_output = self._split_attention_output(
            output, latent.shape[1], clip_features.shape[1])
        latent = self.latent_block.post_attention(latent, latent_output, latent_modulation)
        if not self.pre_only:
            clip_features = self.clip_block.post_attention(clip_features, clip_output, clip_modulation)
            text_features = self.text_block.post_attention(text_features, text_output, text_modulation)
        return latent, clip_features, text_features


class FinalBlock(nn.Module):
    """Final block for output generation"""

    def __init__(self, dim: int, out_dim: int):
        """
        Initialize final block

        Args:
            dim: Dimension of input features
            out_dim: Dimension of output features
        """
        super().__init__()

        # Validate inputs
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if out_dim <= 0:
            raise ValueError(f"out_dim must be positive, got {out_dim}")

        self.dim = dim
        self.out_dim = out_dim

        # Initialize components
        self._initialize_components()

    def _initialize_components(self):
        """Initialize all components of the final block"""
        # Modulation layer
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.dim, 2 * self.dim, bias=True)
        )

        # Normalization layer
        self.norm = nn.LayerNorm(self.dim, elementwise_affine=False)

        # Convolutional layer
        self.conv = ChannelLastConv1d(self.dim, self.out_dim, kernel_size=7, padding=3)

    def _compute_modulation(self, conditioning: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute modulation parameters from condition

        Args:
            conditioning: Condition tensor of shape (B, D)

        Returns:
            Tuple of (shift, scale) tensors
        """
        modulation = self.adaLN_modulation(conditioning)
        shift, scale = modulation.chunk(2, dim=-1)
        return shift, scale

    def forward(self, latent: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of final block

        Args:
            latent: Input tensor of shape (B, N, D)
            conditioning: Condition tensor of shape (B, D)

        Returns:
            Output tensor of shape (B, N, out_dim)
        """
        # Compute modulation parameters
        shift, scale = self._compute_modulation(conditioning)

        # Apply modulation to latent
        latent_modulated = modulate(self.norm(latent), shift, scale)

        # Apply convolution
        output = self.conv(latent_modulated)

        return output


