"""Private pipe worker. Receives media bytes, never host filenames or credentials."""
import argparse
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

from src.video_description import load_runtime, sample_frames, describe_frames


def read_exact(stream, size):
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.read(size - len(chunks))
        if not part:
            raise EOFError('Truncated packet.')
        chunks.extend(part)
    return bytes(chunks)


def read_packet(stream, limit):
    header = stream.read(4)
    if not header:
        return None
    if len(header) < 4:
        header += read_exact(stream, 4 - len(header))
    size = struct.unpack('!I', header)[0]
    if not 0 < size <= limit:
        raise ValueError('Invalid packet size.')
    return read_exact(stream, size)


def serve(source, destination, model_dir):
    runtime = None
    while True:
        media = read_packet(source, 20_000_016)
        if media is None:
            return
        if len(media) <= 16:
            raise ValueError('Missing video payload.')
        request_id, media = media[:16].hex(), media[16:]
        with tempfile.TemporaryDirectory(prefix='vision-request-') as directory:
            root = Path(directory)
            clip = root / 'video.mp4'
            clip.write_bytes(media)
            del media
            frames = sample_frames(clip, root, frame_count=8)
            if runtime is None:
                runtime = load_runtime(model_dir, 2)
            description = describe_frames(frames, model_dir, runtime=runtime)
            if not isinstance(description, str) or not description.strip() or len(description.encode('utf-8')) > 8192:
                raise ValueError('Invalid model output.')
        payload = json.dumps({'status': 'ok', 'request_id': request_id, 'description': description}, ensure_ascii=True).encode()
        if len(payload) > 16384:
            raise ValueError('Response too large.')
        destination.write(struct.pack('!I', len(payload)) + payload)
        destination.flush()
        del description, payload, frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, default=Path('/model'))
    args = parser.parse_args()
    # Keep a private protocol descriptor; suppress library/C-level stdout and stderr.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
    with open(os.devnull, 'wb') as sink:
        os.dup2(sink.fileno(), sys.stdout.fileno())
        os.dup2(sink.fileno(), sys.stderr.fileno())
    try:
        serve(sys.stdin.buffer, protocol, args.model_dir)
        return 0
    except Exception:
        return 1
    finally:
        protocol.close()


if __name__ == '__main__':
    raise SystemExit(main())
