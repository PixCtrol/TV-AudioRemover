import torch
from torch import nn
from torch.nn import functional as F


class ChannelLastConv1d(nn.Conv1d):
    """1D convolution with channel-last format for better memory efficiency"""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Validate input shape
        if inputs.dim() != 3:
            raise ValueError(f'Expected 3D tensor (B, T, C), got shape {inputs.shape}')

        # Permute from (B, T, C) to (B, C, T) for Conv1d
        x_transposed = inputs.permute(0, 2, 1)

        # Apply convolution
        x_conv = super().forward(x_transposed)

        # Permute back to (B, T, C)
        x_output = x_conv.permute(0, 2, 1)

        return x_output


class MLP(nn.Module):
    """
    FeedForward module with SwiGLU activation
    Reference: https://github.com/Stability-AI/sd3-ref
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int = 256,
    ):
        """
        Initialize the FeedForward module.

        Args:
            dim (int): Input dimension.
            hidden_dim (int): Hidden dimension of the feedforward layer.
            multiple_of (int): Value to ensure hidden dimension is a multiple of this value.
        """
        super().__init__()

        # Validate inputs
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if multiple_of <= 0:
            raise ValueError(f"multiple_of must be positive, got {multiple_of}")

        # Calculate adjusted hidden dimension
        self.hidden_dim = self._calculate_hidden_dim(hidden_dim, multiple_of)

        # Initialize linear layers
        self._initialize_layers(dim)

    def _calculate_hidden_dim(self, hidden_dim: int, multiple_of: int) -> int:
        """Calculate hidden dimension adjusted to be a multiple of multiple_of"""
        adjusted_dim = int(2 * hidden_dim / 3)
        adjusted_dim = multiple_of * ((adjusted_dim + multiple_of - 1) // multiple_of)
        return adjusted_dim

    def _initialize_layers(self, dim: int):
        """Initialize the three linear layers"""
        self.w1 = nn.Linear(dim, self.hidden_dim, bias=False)
        self.w2 = nn.Linear(self.hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, self.hidden_dim, bias=False)

    def _apply_swiglu(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU activation: SiLU(w1(x)) * w3(x)"""
        return F.silu(self.w1(inputs)) * self.w3(inputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with SwiGLU activation

        Args:
            inputs: Input tensor

        Returns:
            Output tensor after SwiGLU transformation
        """
        # Apply SwiGLU activation
        activated = self._apply_swiglu(inputs)

        # Apply final linear transformation
        output = self.w2(activated)

        return output


class ConvMLP(nn.Module):
    """
    Convolutional FeedForward module with SwiGLU activation
    Uses ChannelLastConv1d for efficient computation
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int = 256,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        """
        Initialize the Convolutional FeedForward module.

        Args:
            dim (int): Input dimension.
            hidden_dim (int): Hidden dimension of the feedforward layer.
            multiple_of (int): Value to ensure hidden dimension is a multiple of this value.
            kernel_size (int): Kernel size for convolution layers.
            padding (int): Padding for convolution layers.
        """
        super().__init__()

        # Validate inputs
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if multiple_of <= 0:
            raise ValueError(f"multiple_of must be positive, got {multiple_of}")
        if kernel_size <= 0:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}")

        # Calculate adjusted hidden dimension
        self.hidden_dim = self._calculate_hidden_dim(hidden_dim, multiple_of)

        # Store convolution parameters
        self.kernel_size = kernel_size
        self.padding = padding

        # Initialize convolutional layers
        self._initialize_conv_layers(dim)

    def _calculate_hidden_dim(self, hidden_dim: int, multiple_of: int) -> int:
        """Calculate hidden dimension adjusted to be a multiple of multiple_of"""
        adjusted_dim = int(2 * hidden_dim / 3)
        adjusted_dim = multiple_of * ((adjusted_dim + multiple_of - 1) // multiple_of)
        return adjusted_dim

    def _initialize_conv_layers(self, dim: int):
        """Initialize the three convolutional layers"""
        self.w1 = ChannelLastConv1d(
            dim,
            self.hidden_dim,
            bias=False,
            kernel_size=self.kernel_size,
            padding=self.padding
        )
        self.w2 = ChannelLastConv1d(
            self.hidden_dim,
            dim,
            bias=False,
            kernel_size=self.kernel_size,
            padding=self.padding
        )
        self.w3 = ChannelLastConv1d(
            dim,
            self.hidden_dim,
            bias=False,
            kernel_size=self.kernel_size,
            padding=self.padding
        )

    def _apply_swiglu(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU activation: SiLU(w1(x)) * w3(x)"""
        return F.silu(self.w1(inputs)) * self.w3(inputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with convolutional SwiGLU activation

        Args:
            x: Input tensor

        Returns:
            Output tensor after convolutional SwiGLU transformation
        """
        # Apply SwiGLU activation with convolutions
        activated = self._apply_swiglu(inputs)

        # Apply final convolutional transformation
        output = self.w2(activated)

        return output
