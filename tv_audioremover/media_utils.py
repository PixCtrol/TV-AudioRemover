import os
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional
import av
import numpy as np
import torch
import torchaudio
from av import AudioFrame


@dataclass
class MediaClipData:
    """Sampled visual conditions and optional original frames."""
    total_duration: float
    frame_rate: Fraction
    clip_embeddings: torch.Tensor
    sync_embeddings: torch.Tensor
    frame_sequence: Optional[list[np.ndarray]]

    @property
    def frame_height(self) -> int:
        if not self.frame_sequence:
            raise ValueError('No original video frames are available')
        return self.frame_sequence[0].shape[0]

    @property
    def frame_width(self) -> int:
        if not self.frame_sequence:
            raise ValueError('No original video frames are available')
        return self.frame_sequence[0].shape[1]

    @classmethod
    def create_from_image_data(cls, image_data: 'ImageData', total_duration: float,
                               frame_rate: Fraction) -> 'MediaClipData':
        num_frames = int(total_duration * frame_rate)
        frame_sequence = [image_data.original_frame] * num_frames
        return cls(total_duration=total_duration,
                   frame_rate=frame_rate,
                   clip_embeddings=image_data.clip_embeddings,
                   sync_embeddings=image_data.sync_embeddings,
                   frame_sequence=frame_sequence)


@dataclass
class ImageData:
    """Single-image conditions for repeated-frame separation."""
    clip_embeddings: torch.Tensor
    sync_embeddings: torch.Tensor
    original_frame: Optional[np.ndarray]

    @property
    def frame_height(self) -> int:
        if self.original_frame is None:
            raise ValueError('No original image is available')
        return self.original_frame.shape[0]

    @property
    def frame_width(self) -> int:
        if self.original_frame is None:
            raise ValueError('No original image is available')
        return self.original_frame.shape[1]

def extract_video_segments(video_path: Path, frame_rate_transforms: list[tuple[float, Callable]],
                           start_time: float, end_time: float,
                           extract_all_frames: bool) -> tuple[list[torch.Tensor], list[np.ndarray], Fraction]:
    """Sample and transform frames while retaining originals only when requested."""
    if not frame_rate_transforms or any(rate <= 0 for rate, _ in frame_rate_transforms):
        raise ValueError('At least one positive target frame rate is required')
    if start_time < 0 or end_time <= start_time:
        raise ValueError('Invalid video extraction time range')
    sampled_frames = [[] for _ in frame_rate_transforms]
    next_frame_time_for_each_fps = [start_time for _ in frame_rate_transforms]
    time_delta_for_each_fps = [1 / frame_rate for frame_rate, _ in frame_rate_transforms]
    frame_sequence = []
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        frame_rate = stream.average_rate or stream.guessed_rate
        stream.thread_type = 'AUTO'
        for packet in container.demux(stream):
            for frame in packet.decode():
                frame_time = frame.time
                if frame_time < start_time:
                    continue
                if frame_time > end_time:
                    break

                frame_array = None
                if extract_all_frames:
                    frame_array = frame.to_ndarray(format='rgb24')
                    frame_sequence.append(frame_array)
                # transform image for CLIP/SyncFormer to reduce CPU RAM usage
                for frame_index, (_, frame_transform) in enumerate(frame_rate_transforms):
                    this_time = frame_time
                    while this_time >= next_frame_time_for_each_fps[frame_index]:
                        if frame_array is None:
                            frame_array = frame.to_ndarray(format='rgb24')
                        frame_tensor = torch.from_numpy(frame_array).permute(2, 0, 1)
                        transformed_frame = frame_transform(frame_tensor)
                        sampled_frames[frame_index].append(transformed_frame)
                        next_frame_time_for_each_fps[frame_index] += time_delta_for_each_fps[frame_index]

    if any(not frames for frames in sampled_frames):
        raise ValueError(f'No video frames decoded from {video_path}')
    sampled_frames = [torch.stack(frames) for frames in sampled_frames]
    return sampled_frames, frame_sequence, frame_rate

# original
def encode_media_with_sound(media_data: MediaClipData, output_path: Path, audio: torch.Tensor,
                        sampling_rate: int):
    frame_rate = Fraction(media_data.frame_rate).limit_denominator(60000)
    if frame_rate <= 0:
        raise ValueError(f'Invalid frame rate: {frame_rate}')

    # mp4 muxer 友好的 timescale；常见 fps 都能整除（24→3750, 25→3600, 30→3000, 60→1500）
    video_timescale = 90000
    frame_tick_fraction = Fraction(video_timescale) * Fraction(frame_rate.denominator, frame_rate.numerator)
    if frame_tick_fraction.denominator != 1:
        # 23.976 / 29.97 等非整数 fps：用 1/fps 作 stream time_base
        video_timescale = frame_rate.numerator
        stream_time_base = Fraction(1, video_timescale)
        ticks_per_frame = frame_rate.denominator
    else:
        stream_time_base = Fraction(1, video_timescale)
        ticks_per_frame = int(frame_tick_fraction)

    container = av.open(output_path, 'w')
    try:
        output_video_stream = container.add_stream('h264')
        output_video_stream.width = media_data.frame_width
        output_video_stream.height = media_data.frame_height
        output_video_stream.pix_fmt = 'yuv420p'
        output_video_stream.time_base = stream_time_base
        output_video_stream.codec_context.framerate = frame_rate
        output_video_stream.codec_context.time_base = stream_time_base
        output_video_stream.codec_context.bit_rate = int(10 * 1e6)  # 10 Mbps

        output_audio_stream = container.add_stream('aac', sampling_rate)

        # encode video — 每帧显式给 pts，单位 = stream timescale
        for frame_index, image in enumerate(media_data.frame_sequence):
            av_frame = av.VideoFrame.from_ndarray(image, format='rgb24')
            av_frame.pts = frame_index * ticks_per_frame
            av_frame.time_base = stream_time_base
            for packet in output_video_stream.encode(av_frame):
                container.mux(packet)
        for packet in output_video_stream.encode():
            container.mux(packet)

        # convert float tensor audio to numpy array
        audio_array = audio.numpy().astype(np.float32)
        if audio_array.shape[0] == 2:  # stereo
            audio_frame = AudioFrame.from_ndarray(audio_array, format='fltp', layout='stereo')
        else:
            audio_frame = AudioFrame.from_ndarray(audio_array, format='fltp', layout='mono')
        audio_frame.sample_rate = sampling_rate

        for packet in output_audio_stream.encode(audio_frame):
            container.mux(packet)
        for packet in output_audio_stream.encode():
            container.mux(packet)
    finally:
        container.close()

def remux_media_with_sound(video_path: Path, audio: torch.Tensor,
                               output_path: Path, sampling_rate: int):
    """用 ffmpeg CLI 做 packet remux：原视频零损拷贝 + 新音轨。

    PyAV 14.x 上 packet remux H.264 mp4 不可靠（add_stream_from_template
    会破坏 packet 数据），所以走系统 ffmpeg。
    """
    total_duration = audio.shape[-1] / sampling_rate

    audio_to_save = audio.detach().cpu()
    if audio_to_save.dim() == 1:
        audio_to_save = audio_to_save.unsqueeze(0)

    temporary_descriptor, temporary_audio_path = tempfile.mkstemp(suffix='.wav')
    os.close(temporary_descriptor)
    try:
        torchaudio.save(temporary_audio_path, audio_to_save.float(), sampling_rate)

        command = [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-i', str(video_path),
            '-i', temporary_audio_path,
            '-map', '0:v:0', '-map', '1:a:0',
            '-c:v', 'copy',
            '-c:a', 'aac', '-b:a', '192k',
            '-t', f'{total_duration:.6f}',
            '-movflags', '+faststart',
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg remux failed (exit {result.returncode}):\n{result.stderr}"
            )
    finally:
        if os.path.exists(temporary_audio_path):
            os.unlink(temporary_audio_path)
