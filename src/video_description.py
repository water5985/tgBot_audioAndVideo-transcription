"""Bounded local frame sampling and offline CPU vision inference."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


MODEL_ID = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
MAX_FILE_BYTES = 20_000_000
MAX_FRAME_BYTES = 2_000_000
PROMPT = ('Describe only what is visibly happening in these chronological video frames '
          'in 1–3 short English sentences. Mention uncertainty when the view is unclear. '
          'Do not invent actions between frames.')
IN_WORKER = True


class BenchmarkError(Exception):
    """Safe, actionable benchmark failure without media content or credentials."""

    def __init__(self, message: str, *, reason: str = 'invalid_input', stage: str = 'setup'):
        super().__init__(message)
        self.reason = reason if reason in {
            'invalid_input', 'invalid_metadata', 'empty_frames', 'invalid_output',
            'model_failed', 'timeout', 'command_failed', 'setup_failed'} else 'setup_failed'
        self.stage = stage if stage in {'setup', 'probe', 'frames', 'model', 'worker'} else 'setup'


def worker_environment() -> dict[str, str]:
    env = {key: os.environ[key] for key in ('PATH', 'SYSTEMROOT', 'WINDIR') if key in os.environ}
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', LANG='C.UTF-8', PYTHONIOENCODING='utf-8')
    return env


def terminate_group(process: subprocess.Popen) -> None:
    if sys.platform == 'linux' and not IN_WORKER:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.kill()
    process.wait()


def run_bounded(argv: list[str], timeout: float, output_limit: int = 65_536,
                *, stage: str = 'worker') -> bytes:
    if timeout <= 0:
        raise BenchmarkError('Processing deadline exceeded.', reason='timeout', stage=stage)
    try:
        with tempfile.TemporaryFile() as output:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=subprocess.DEVNULL, env=worker_environment(),
                                       start_new_session=sys.platform == 'linux' and not IN_WORKER)
            try:
                code = process.wait(timeout=timeout)
            except BaseException:
                terminate_group(process)
                raise
            if code:
                terminate_group(process)
            output.seek(0)
            result = output.read(output_limit + 1)
            if len(result) > output_limit:
                raise BenchmarkError('Worker output exceeded its limit.', reason='invalid_output', stage=stage)
            if code:
                # Only the internal worker's allowlisted codes cross this boundary.
                details = {}
                if stage == 'worker':
                    try:
                        payload = json.loads(result)
                        if isinstance(payload, dict) and payload.get('status') == 'failed':
                            details = payload
                    except (ValueError, UnicodeError):
                        pass
                raise BenchmarkError('Worker or decoder failed.',
                                     reason=details.get('reason', 'command_failed'),
                                     stage=details.get('stage', stage))
            return result
    except subprocess.TimeoutExpired:
        raise BenchmarkError('Processing deadline exceeded.', reason='timeout', stage=stage) from None
    except OSError:
        raise BenchmarkError('Could not start the local worker or decoder.',
                             reason='command_failed', stage=stage) from None


def sample_frames(source: Path, output_dir: Path, *, ffmpeg: str = 'ffmpeg',
                  ffprobe: str = 'ffprobe', frame_count: int = 4) -> list[Path]:
    if frame_count not in (4, 8):
        raise BenchmarkError('Choose 4 or 8 sampled frames.')
    if not source.is_file() or not 0 < source.stat().st_size <= MAX_FILE_BYTES:
        raise BenchmarkError('Input must be a local file between 1 and 20,000,000 bytes.')
    raw = run_bounded([ffprobe, '-v', 'error', '-protocol_whitelist', 'file,pipe',
                       '-select_streams', 'v:0', '-show_entries',
                       'stream=width,height:format=duration', '-of', 'json',
                       str(source.resolve())], 30, stage='probe')
    try:
        metadata = json.loads(raw)
        stream = metadata['streams'][0]
        duration = float(metadata['format']['duration'])
        if not math.isfinite(duration) or not 0 < duration <= 600:
            raise ValueError
        if any(not 0 < int(stream[key]) <= 4096 for key in ('width', 'height')):
            raise ValueError
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        raise BenchmarkError('Video metadata is missing, invalid or exceeds the limits.',
                             reason='invalid_metadata', stage='probe') from None
    deadline = time.monotonic() + 60
    frames = []
    for index in range(frame_count):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BenchmarkError('Frame extraction deadline exceeded.', reason='timeout', stage='frames')
        destination = output_dir / f'frame-{index}.png'
        run_bounded([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
                     '-protocol_whitelist', 'file,pipe', '-threads', '2',
                     '-ss', str(duration * (index + 0.5) / frame_count), '-i', str(source.resolve()),
                     '-map', '0:v:0', '-an', '-sn', '-dn', '-frames:v', '1',
                     '-vf', "scale=w='min(512,iw)':h='min(512,ih)':force_original_aspect_ratio=decrease",
                     '-threads', '2', '-filter_threads', '1', '-fs', str(MAX_FRAME_BYTES),
                     '-y', str(destination.resolve())], remaining, stage='frames')
        if destination.is_file() and destination.stat().st_size:
            if destination.stat().st_size > MAX_FRAME_BYTES:
                raise BenchmarkError('Extracted frame exceeded its limit.', reason='invalid_output', stage='frames')
            frames.append(destination)
    if not frames:
        raise BenchmarkError('No video frames could be decoded.', reason='empty_frames', stage='frames')
    return frames


def load_runtime(model_dir: Path, threads: int):
    # Lazy imports let --help and validation run without installing model libraries.
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True,
                                             trust_remote_code=False, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, attn_implementation='eager').to('cpu')
    model.eval()
    return torch, processor, model


def describe_frames(frames: list[Path], model_dir: Path, *, threads: int = 2,
                    max_new_tokens: int = 128, runtime=None) -> str:
    if not 1 <= len(frames) <= 8 or not 1 <= threads <= 2 or not 1 <= max_new_tokens <= 128:
        raise BenchmarkError('Use 1–8 frames, 1–2 threads and 1–128 output tokens.')
    if not model_dir.is_dir() or any(not p.is_file() for p in frames):
        raise BenchmarkError('Local model directory or sampled frames are missing.')
    from PIL import Image
    torch, processor, model = runtime if runtime is not None else load_runtime(model_dir, threads)
    with ExitStack() as stack:
        images = []
        for path in frames:
            original = stack.enter_context(Image.open(path))
            if max(original.size) > 512 or min(original.size) <= 0:
                raise BenchmarkError('Sampled image dimensions exceed the limit.')
            image = original.convert('RGB')
            stack.callback(image.close)
            images.append(image)
        content = [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': PROMPT}]
        prompt = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                               add_generation_prompt=True, tokenize=False)
        inputs = processor(text=prompt, images=images, return_tensors='pt', do_resize=False)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        generated = output[:, inputs['input_ids'].shape[1]:]
        text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    if not text or len(text.encode('utf-8')) > 8192:
        raise BenchmarkError('Model returned empty or oversized output.', reason='invalid_output', stage='model')
    return text


MODEL_REVISION = '070aa5f844120e9c1e96a3617d56c1a3a441a075'
