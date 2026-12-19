"""Probe video inside the audio sandbox; no untrusted decoding in the bot."""
import json
import math
from pathlib import Path
import subprocess
import tempfile
from src.processes import ProcessingError


def video_has_audio(source: Path) -> bool:
    try:
        with tempfile.TemporaryFile() as output:
            subprocess.run(['/usr/bin/ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
                '-show_entries', 'stream=codec_type,width,height:format=duration', '-of', 'json', str(source)],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.DEVNULL, check=True, timeout=30)
            output.seek(0)
            raw = output.read(65537)
        if len(raw) > 65536:
            raise ValueError()
        metadata = json.loads(raw)
        duration = float(metadata['format']['duration'])
        videos = [s for s in metadata['streams'] if s.get('codec_type') == 'video']
        if (not math.isfinite(duration) or not 0 < duration <= 600 or not videos
                or any(not 0 < int(videos[0][key]) <= 4096 for key in ('width', 'height'))):
            raise ValueError()
        # Decode the entire bounded video stream strictly, including audio-bearing
        # clips. A valid header/first frame cannot establish later frames are intact.
        with tempfile.TemporaryFile() as output:
            subprocess.run(['/usr/bin/ffmpeg', '-nostdin', '-v', 'error', '-xerror',
                '-err_detect', 'explode', '-protocol_whitelist', 'file,pipe', '-threads', '2',
                '-i', str(source), '-map', '0:v:0', '-an', '-sn', '-dn', '-t', '601',
                '-threads', '2', '-progress', 'pipe:1', '-stats_period', '60',
                '-f', 'null', '/dev/null'], stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.DEVNULL, check=True, timeout=60)
            output.seek(0)
            progress = output.read(65537)
        if len(progress) > 65536:
            raise ValueError()
        values = dict(line.split('=', 1) for line in progress.decode('ascii').splitlines() if '=' in line)
        if values.get('progress') != 'end' or int(values.get('frame', '0')) <= 0:
            raise ValueError()
        return any(s.get('codec_type') == 'audio' for s in metadata['streams'])
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError):
        raise ProcessingError('Video validation failed.') from None
