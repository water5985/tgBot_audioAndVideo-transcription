"""Owner-run offline checks. Does not read bot configuration or contact Telegram."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from src.processes import ProcessingError
from src.vision_isolation import (MODEL_FILES, VideoDescriptionRuntime,
                                  validate_vision_installation, vision_sandbox_command)


def check_inside(host_net, host_pid, private, runtime):
    if any(key in os.environ for key in ('BOT_TOKEN', 'HF_TOKEN', 'ISOLATION_MARKER')):
        raise ValueError('Unexpected environment.')
    if os.readlink('/proc/self/ns/net') == host_net or os.readlink('/proc/self/ns/pid') == host_pid:
        raise ValueError('Shared namespace.')
    if any(path.exists() for path in (private, Path('/home'), Path('/etc/telegram-transcriber.env'),
                                     Path('/opt/telegram-transcriber'))):
        raise ValueError('Host configuration visible.')
    if any(os.access(path, os.W_OK) for path in [runtime, Path('/usr')] + [Path('/model') / n for n in MODEL_FILES]):
        raise ValueError('Writable runtime.')
    from src.video_description import load_runtime
    load_runtime(Path('/model'), 2)


def run_check(command):
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.DEVNULL, env={'PATH':'/usr/bin:/bin', 'LANG':'C.UTF-8', 'ISOLATION_MARKER':'synthetic'},
            close_fds=True, start_new_session=True)
        try:
            if process.wait(timeout=180):
                raise ValueError('Sandbox verifier failed.')
            output.seek(0)
            result = output.read(1025)
            if len(result) > 1024:
                raise ValueError('Unexpected verifier output.')
            return result
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def check_isolation(model, runtime):
    validate_vision_installation(model, runtime)
    with tempfile.TemporaryDirectory(prefix='vision-check-') as directory:
        private = Path(directory) / 'private'
        private.write_bytes(b'synthetic sentinel')
        command = vision_sandbox_command(model, runtime)
        separator = max(i for i, item in enumerate(command) if item == '--')
        command = command[:separator] + [
            '--ro-bind', str(Path(__file__).resolve()), '/worker/verify_vision_isolation.py',
            '--ro-bind', str(Path(__file__).resolve().parent / 'src/vision_isolation.py'), '/worker/src/vision_isolation.py',
            '--ro-bind', str(Path(__file__).resolve().parent / 'src/processes.py'), '/worker/src/processes.py',
            '--ro-bind', str(Path(__file__).resolve().parent / 'src/translation_isolation.py'), '/worker/src/translation_isolation.py',
            '--ro-bind', str(Path(__file__).resolve().parent / 'src/translation.py'), '/worker/src/translation.py',
            '--', str(runtime / 'bin/python'), '-B', '/worker/verify_vision_isolation.py',
            '--inside', '--host-net', os.readlink('/proc/self/ns/net'), '--host-pid', os.readlink('/proc/self/ns/pid'),
            '--private-marker', str(private), '--runtime', str(runtime)]
        if run_check(command).strip() != b'VISION_ISOLATION_OK':
            raise ValueError('Unexpected verifier result.')


def process_details(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
        if fields[0] == 'Z':
            return None
        return int(fields[1]), fields[19], int(fields[21]) * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, IndexError):
        return None


def process_identity(pid):
    details = process_details(pid)
    return (details[1], details[2]) if details else None


def process_snapshot(root_pid):
    processes = {}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            details = process_details(int(path.name))
            if details is not None:
                processes[int(path.name)] = details
    descendants = {root_pid}
    while True:
        expanded = descendants | {pid for pid, row in processes.items() if row[0] in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    return {pid:(row[1],row[2]) for pid,row in processes.items() if pid in descendants}


def memory_snapshot():
    relative = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    return {'cgroup_current_bytes':int((group / 'memory.current').read_text()),
            'cgroup_peak_bytes':int((group / 'memory.peak').read_text())}


def assert_terminated(snapshot):
    deadline = time.monotonic() + 2
    while True:
        remaining = {pid for pid,row in snapshot.items()
                     if (current := process_identity(pid)) is not None and current[0] == row[0]}
        if not remaining:
            return
        if time.monotonic() >= deadline:
            raise ValueError('Observed worker descendants survived termination.')
        time.sleep(0.01)


class ObservedRuntime(VideoDescriptionRuntime):
    def close(self):
        snapshot = process_snapshot(self.process.pid) if self.process is not None else {}
        super().close()
        assert_terminated(snapshot)


def exercise(model, runtime, runs):
    backend = ObservedRuntime(model, runtime)
    warm_identity = None
    snapshot = {}
    try:
        with tempfile.TemporaryDirectory(prefix='vision-synthetic-') as directory:
            source = Path(directory) / 'sample.mp4'
            subprocess.run(['/usr/bin/ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi',
                '-i', 'color=c=blue:s=320x240:r=10', '-t', '1', '-c:v', 'mpeg4', str(source)],
                stdin=subprocess.DEVNULL, check=True, timeout=30)
            for index in range(runs):
                started = time.monotonic()
                backend.describe(source)
                snapshot = process_snapshot(backend.process.pid)
                identity = {pid:row[0] for pid,row in snapshot.items()}
                if not identity or (warm_identity is not None and identity != warm_identity):
                    raise ValueError('Warm worker reuse was not preserved.')
                warm_identity = identity
                print(json.dumps({'run':index + 1, 'seconds':round(time.monotonic() - started,3),
                    'worker_identity':identity, 'process_rss_sum_bytes':sum(row[1] for row in snapshot.values()),
                    **memory_snapshot()}), flush=True)
            invalid = Path(directory) / 'corrupt.mp4'
            invalid.write_bytes(b'not a video')
            try:
                backend.describe(invalid)
            except ProcessingError:
                pass
            else:
                raise ValueError('Corrupt input accepted.')
            assert_terminated(snapshot)
            if backend.process is not None:
                raise ValueError('Failed worker retained.')
            backend.describe(source)
            snapshot = process_snapshot(backend.process.pid)
            try:
                backend.describe(source, timeout=0.001)
            except ProcessingError:
                pass
            else:
                raise ValueError('Deadline not enforced.')
            assert_terminated(snapshot)
            if backend.process is not None:
                raise ValueError('Timed-out worker retained.')
            backend.describe(source)
    finally:
        backend.close()
    print('VISION_RECOVERY_OK', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=Path('/var/lib/vision-models/smolvlm2-500m'))
    parser.add_argument('--runtime', type=Path, default=Path('/opt/vision-runtime'))
    parser.add_argument('--exercise', action='store_true')
    parser.add_argument('--runs', type=int, choices=range(1,11), default=2)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--host-net')
    parser.add_argument('--host-pid')
    parser.add_argument('--private-marker', type=Path)
    args = parser.parse_args(argv)
    try:
        if sys.platform != 'linux':
            raise ValueError('Linux required.')
        if args.inside:
            if not all((args.host_net, args.host_pid, args.private_marker)):
                raise ValueError('Incomplete namespace check.')
            check_inside(args.host_net, args.host_pid, args.private_marker, args.runtime)
        else:
            check_isolation(args.model_dir, args.runtime)
            if args.exercise:
                exercise(args.model_dir, args.runtime, args.runs)
        print('VISION_ISOLATION_OK', flush=True)
        return 0
    except (ProcessingError, OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        print('Vision verification failed; keep descriptions disabled.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
