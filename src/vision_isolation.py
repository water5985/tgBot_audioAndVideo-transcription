"""Manage a reusable, network-isolated CPU vision subprocess."""
import json
import os
from pathlib import Path, PurePosixPath
import select
import secrets
import signal
import struct
import subprocess
import sys
import time

from src.processes import ProcessingError
from src.video_description import MODEL_REVISION
from src.translation_isolation import require_root_owned, validate_runtime_contents

MODEL_FILES = ('config.json', 'generation_config.json', 'model.safetensors',
               'processor_config.json', 'preprocessor_config.json', 'chat_template.json',
               'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
               'added_tokens.json', 'vocab.json', 'merges.txt', 'revision.txt')


def validate_resource_locations(model_dir, runtime):
    model, environment = PurePosixPath(str(model_dir)), PurePosixPath(str(runtime))
    if (model.parent != PurePosixPath('/var/lib/vision-models') or model.name in ('', '.', '..')
            or environment.parent != PurePosixPath('/opt')
            or not (environment.name == 'vision-runtime' or environment.name.startswith('vision-runtime-'))):
        raise ProcessingError('Vision requires dedicated installation directories.')


def validate_vision_installation(model_dir, runtime):
    if sys.platform != 'linux':
        raise ProcessingError('Vision isolation requires Linux.')
    validate_resource_locations(model_dir, runtime)
    try:
        for directory in (model_dir, runtime):
            if not directory.is_dir() or directory.resolve(strict=True) != directory:
                raise ProcessingError('Invalid vision installation directory.')
            for ancestor in (directory, *directory.parents):
                require_root_owned(ancestor)
        for name in MODEL_FILES:
            path = model_dir / name
            if not path.is_file() or path.is_symlink():
                raise ProcessingError('Missing or redirected vision model file.')
            require_root_owned(path)
        if (model_dir / 'revision.txt').read_text(encoding='ascii').strip() != MODEL_REVISION:
            raise ProcessingError('Unexpected vision model revision.')
        if not (runtime / 'bin/python').is_file() or not (runtime / 'pyvenv.cfg').is_file():
            raise ProcessingError('Vision runtime missing.')
        validate_runtime_contents(runtime)
        if not all(Path(p).is_file() for p in ('/usr/bin/bwrap', '/usr/bin/prlimit', '/usr/bin/ffmpeg', '/usr/bin/ffprobe')):
            raise ProcessingError('Vision sandbox tools missing.')
    except (OSError, ValueError, RuntimeError):
        raise ProcessingError('Vision installation is unavailable.') from None


def vision_sandbox_command(model_dir, runtime):
    code = Path(__file__).resolve().parent
    command = ['/usr/bin/prlimit', '--fsize=33554432', '--core=0', '--',
               '/usr/bin/bwrap', '--unshare-all', '--unshare-user', '--unshare-net',
               '--unshare-pid', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
               '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
               '--setenv', 'LANG', 'C.UTF-8', '--setenv', 'HOME', '/tmp',
               '--setenv', 'HF_HUB_OFFLINE', '1', '--setenv', 'TRANSFORMERS_OFFLINE', '1',
               '--setenv', 'HF_HUB_DISABLE_TELEMETRY', '1', '--setenv', 'TOKENIZERS_PARALLELISM', 'false',
               '--setenv', 'OMP_NUM_THREADS', '2', '--setenv', 'MKL_NUM_THREADS', '2',
               '--setenv', 'OPENBLAS_NUM_THREADS', '2',
               '--ro-bind', '/usr', '/usr', '--ro-bind', '/etc/ld.so.cache', '/etc/ld.so.cache',
               '--ro-bind', '/etc/alternatives', '/etc/alternatives',
               '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/sbin', '/sbin',
               '--symlink', 'usr/lib', '/lib', '--proc', '/proc', '--dev', '/dev',
               '--tmpfs', '/tmp', '--dir', '/worker', '--dir', '/worker/src',
               '--ro-bind', str(runtime), str(runtime), '--dir', '/model']
    if Path('/usr/lib64').exists():
        command += ['--symlink', 'usr/lib64', '/lib64']
    for name in MODEL_FILES:
        command += ['--ro-bind', str(model_dir / name), '/model/' + name]
    for name in ('__init__.py', 'video_description.py', 'vision_worker.py'):
        command += ['--ro-bind', str(code / name), '/worker/src/' + name]
    return command + ['--chdir', '/worker', '--', str(runtime / 'bin/python'), '-B',
                      '-m', 'src.vision_worker', '--model-dir', '/model']


class VideoDescriptionRuntime:
    def __init__(self, model_dir, runtime):
        self.model_dir, self.runtime = Path(model_dir), Path(runtime)
        self.process = None

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        validate_vision_installation(self.model_dir, self.runtime)
        self.process = subprocess.Popen(vision_sandbox_command(self.model_dir, self.runtime),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}, close_fds=True,
            start_new_session=True, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        finally:
            process.stdin.close()
            process.stdout.close()

    def _transfer(self, data, size, deadline):
        writing = data is not None
        fd = (self.process.stdin if writing else self.process.stdout).fileno()
        offset, result = 0, bytearray()
        while offset < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Vision deadline exceeded.')
            ready = select.select([] if writing else [fd], [fd] if writing else [], [], remaining)
            if not ready[0] and not ready[1]:
                raise TimeoutError('Vision deadline exceeded.')
            try:
                if writing:
                    count = os.write(fd, memoryview(data)[offset:offset + 65536])
                else:
                    chunk = os.read(fd, min(size - offset, 65536))
                    count = len(chunk)
                    result.extend(chunk)
            except BlockingIOError:
                continue
            if not count:
                raise EOFError('Vision worker closed the pipe.')
            offset += count
        return bytes(result)

    def _exchange(self, source, deadline, request_id):
        with source.open('rb') as stream:
            data = stream.read(20_000_001)
        if not 0 < len(data) <= 20_000_000:
            raise ProcessingError('Invalid video size.')
        self._transfer(struct.pack('!I', len(data) + 16), 4, deadline)
        self._transfer(bytes.fromhex(request_id), 16, deadline)
        self._transfer(data, len(data), deadline)
        del data
        size = struct.unpack('!I', self._transfer(None, 4, deadline))[0]
        if not 0 < size <= 16384:
            raise ProcessingError('Invalid vision response size.')
        return self._transfer(None, size, deadline)

    def describe(self, source, timeout=180):
        source = Path(source)
        try:
            if not 0 < timeout <= 180 or not source.is_file() or not 0 < source.stat().st_size <= 20_000_000:
                raise ProcessingError('Invalid video input or deadline.')
            deadline = time.monotonic() + timeout
            self._start()
            request_id = secrets.token_hex(16)
            result = json.loads(self._exchange(source, deadline, request_id))
            text = result.get('description')
            if (result.get('request_id') != request_id or result.get('status') != 'ok' or not isinstance(text, str) or not text.strip()
                    or len(text.encode('utf-8')) > 8192):
                raise ProcessingError('Invalid vision response.')
            return text.strip()
        except BaseException as error:
            self.close()
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            raise ProcessingError('Video description could not be completed.') from None
