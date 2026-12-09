import dataclasses
import logging
import math
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch
import torchaudio

from lib.flow_matching import FlowMatching
from tv_audioremover.audio_model import create_tv_audioremover
from tv_audioremover.feature_extractor import FeaturesUtils
from tv_audioremover.inference_utils import (all_model_cfg, load_video, prepare_audio_mixture,
                                            make_video_from_video_and_audio, separate,
                                            setup_eval_logging)


log = logging.getLogger(__name__)


def parse_arguments() -> Namespace:
    """Parse a single-sample sound-removal request."""
    parser = ArgumentParser(description='TV-AudioRemover sound separation on a single sample.')
    parser.add_argument('--variant', default='tv-audioremover-lite', choices=all_model_cfg)
    parser.add_argument('--video', type=Path, help='Optional conditioning video')
    parser.add_argument('--audio', type=Path, required=True, help='Mixed audio to separate')
    parser.add_argument('--prompt', required=True, help='Sound removal instruction')
    parser.add_argument('--duration', type=float, default=None,
                        help='Processing duration in seconds; defaults to the input audio duration')
    parser.add_argument('--cfg_strength', type=float, default=4.5)
    parser.add_argument('--num_steps', type=int, default=25)
    parser.add_argument('--output', type=Path, default=Path('./output'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--weights', type=Path, help='Override checkpoint path')
    parser.add_argument('--skip_video_composite', action='store_true')
    parser.add_argument('--full_precision', action='store_true')
    arguments = parser.parse_args()
    if (arguments.duration is not None and
            (not math.isfinite(arguments.duration) or arguments.duration <= 0)) or arguments.num_steps <= 0:
        parser.error('--duration and --num_steps must be positive')
    return arguments


def select_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    log.warning('CUDA/MPS are not available, running on CPU')
    return 'cpu'


@torch.inference_mode()
def main() -> None:
    setup_eval_logging()
    arguments = parse_arguments()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model_config = dataclasses.replace(all_model_cfg[arguments.variant])
    if arguments.weights is not None:
        model_config.model_path = arguments.weights.expanduser()
    video_path = arguments.video.expanduser() if arguments.video is not None else None
    audio_path = arguments.audio.expanduser()
    log.info('Using audio %s', audio_path)
    source_audio, source_sample_rate = torchaudio.load(str(audio_path))
    if source_sample_rate <= 0 or source_audio.shape[-1] == 0:
        raise ValueError('Input audio must have a positive sample rate and contain samples')
    audio_duration = source_audio.shape[-1] / source_sample_rate
    duration = audio_duration if arguments.duration is None else arguments.duration
    sequence_config = dataclasses.replace(model_config.seq_cfg, total_time_seconds=duration)
    log.info('Input audio duration: %.6fs; processing duration: %.6fs', audio_duration, duration)
    if duration < audio_duration:
        log.info('Truncating the input audio to the requested duration')
    elif duration > audio_duration:
        log.info('Padding the input audio with silence to the requested duration')
    output_directory = arguments.output.expanduser()
    output_directory.mkdir(parents=True, exist_ok=True)
    device = select_device()
    dtype = torch.float32 if arguments.full_precision else torch.bfloat16

    network = create_tv_audioremover(model_config.model_name).to(device, dtype).eval()
    network.load_weights(torch.load(model_config.model_path, map_location=device, weights_only=True))
    log.info('Loaded weights from %s', model_config.model_path)
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=model_config.vae_path, synchformer_ckpt=model_config.synchformer_ckpt,
        mode=model_config.mode, t5_model_name='google/flan-t5-large', need_vae_encoder=True)
    feature_utils = feature_utils.to(device, dtype).eval()

    clip_frames = sync_frames = None
    if video_path is not None:
        log.info('Using video %s', video_path)
        media_data = load_video(video_path, sequence_config.total_time_seconds, load_all_frames=False)
        clip_frames = media_data.clip_embeddings.unsqueeze(0)
        sync_frames = media_data.sync_embeddings.unsqueeze(0)
    else:
        log.info('No video provided -- text-guided audio separation')
    network.update_seq_lengths(sequence_config.latent_sequence_length,
                               sequence_config.clip_sequence_length, sequence_config.sync_sequence_length)
    audio_mixture = prepare_audio_mixture(source_audio, source_sample_rate,
                                          sequence_config=sequence_config, device=device, dtype=dtype)
    generator = torch.Generator(device=device).manual_seed(arguments.seed)
    flow_matching = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=arguments.num_steps)

    log.info('Prompt: %s', arguments.prompt)
    if device == 'cuda':
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    separated_audio = separate(
        clip_frames, sync_frames, [arguments.prompt], audio_mixture,
        feature_utils=feature_utils, net=network,
        fm=flow_matching, rng=generator, cfg_strength=arguments.cfg_strength)
    if device == 'cuda':
        torch.cuda.synchronize()
    log.info('Inference time: %.2fs', time.perf_counter() - start_time)

    target = separated_audio.float().cpu()[0, ..., :sequence_config.output_audio_sample_count]
    stem = video_path.stem if video_path is not None else audio_path.stem
    output_path = output_directory / f'{stem}.flac'
    torchaudio.save(str(output_path), target, sequence_config.audio_sample_rate)
    log.info('Target audio saved to %s', output_path)
    if video_path is not None and not arguments.skip_video_composite:
        output_path = output_directory / f'{stem}.mp4'
        make_video_from_video_and_audio(video_path, output_path, target,
                                        sampling_rate=sequence_config.audio_sample_rate)
        log.info('Video saved to %s', output_path)
    if device == 'cuda':
        log.info('Memory usage: %.2f GB', torch.cuda.max_memory_allocated() / 2**30)


if __name__ == '__main__':
    main()
