import argparse
import json
import sys
from pathlib import Path

from src.processes import ProcessingError, NoSpeechError
from src.media_validation import video_has_audio
from src.transcription import transcribe, transcribe_result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--language', choices=['auto', 'uk', 'en', 'pl', 'ru'], required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--timeout', type=int, required=True)
    parser.add_argument('--structured', action='store_true')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if args.threads < 1 or args.timeout < 1:
        return 1
    try:
        if args.video and not video_has_audio(Path('/input.ogg')):
            raise NoSpeechError('Video has no audio stream.')
        recognize = transcribe_result if args.structured else transcribe
        result = recognize(
            Path('/input.ogg'), Path('/model.bin'), ffmpeg='/usr/bin/ffmpeg',
            whisper='/runtime/bin/whisper-cli', language=args.language,
            threads=args.threads, timeout=args.timeout,
        )
        text = (json.dumps({'text': result.text, 'language': result.language}, ensure_ascii=False)
                if args.structured else result)
        sys.stdout.buffer.write(text.encode('utf-8'))
        return 0
    except NoSpeechError:
        sys.stdout.buffer.write(b'NO_SPEECH')
        return 20
    except ProcessingError:
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
