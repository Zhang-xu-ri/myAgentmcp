"""Bound a single native question client; never retry or accept partial output."""
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

MAX_CLIENT_LOG_BYTES = 32 * 1024 * 1024


class _WindowsJob:
    """Own even children surviving a short-lived Windows launcher."""
    def __init__(self):
        import ctypes
        from ctypes import wintypes
        class Basic(ctypes.Structure):
            _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                        ('flags', wintypes.DWORD), ('min_working', ctypes.c_size_t),
                        ('max_working', ctypes.c_size_t), ('active', wintypes.DWORD),
                        ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                        ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.api.CreateJobObjectW.restype = wintypes.HANDLE
        self.api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            code = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(code)

    def assign(self, process):
        import ctypes
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def stop_client(process, job=None):
    if job is not None:
        job.close()
    elif os.name == 'nt':
        taskkill = Path(os.environ.get('SYSTEMROOT', r'C:\Windows')) / 'System32/taskkill.exe'
        subprocess.run([str(taskkill), '/PID', str(process.pid), '/T', '/F'],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=5, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


def run_client(argv, request, workspace, environment, output, diagnostics, *, timeout_seconds):
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 3600):
        raise ValueError('Question client timeout must be between 1 and 3600 seconds')
    start = time.monotonic()
    job = _WindowsJob() if os.name == 'nt' else None
    try:
        process = subprocess.Popen(argv, cwd=workspace, env=environment, stdin=subprocess.PIPE,
            stdout=output, stderr=diagnostics, shell=False,
            **({'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
               if os.name == 'nt' else {'start_new_session': True}))
    except BaseException:
        if job:
            job.close()
        raise
    try:
        if job:
            job.assign(process)
    except BaseException:
        stop_client(process)
        job.close()
        raise
    errors = []
    def write_input():
        try:
            process.stdin.write(request)
            process.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass  # Preserve the client's actual exit status.
        except OSError as exc:
            errors.append(exc)
    writer = threading.Thread(target=write_input, name='myagent-question-input', daemon=True)
    writer.start()
    reason = None
    try:
        while True:
            if os.fstat(output.fileno()).st_size + os.fstat(diagnostics.fileno()).st_size > MAX_CLIENT_LOG_BYTES:
                reason = 'output_limit'
                break
            remaining = timeout_seconds - (time.monotonic() - start)
            if remaining <= 0:
                reason = 'timeout'
                break
            try:
                process.wait(timeout=min(0.25, remaining))
            except subprocess.TimeoutExpired:
                continue
            if writer.is_alive():
                writer.join(timeout=min(0.05, remaining))
                if writer.is_alive():
                    continue
            if os.fstat(output.fileno()).st_size + os.fstat(diagnostics.fileno()).st_size > MAX_CLIENT_LOG_BYTES:
                reason = 'output_limit'
            break
    except BaseException:
        stop_client(process, job)
        raise
    finally:
        # Successful client exit must not leave an MCP/reader child alive.
        if job:
            job.close()
        elif process.poll() is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if reason:
        stop_client(process, job)
    writer.join(timeout=5)
    if writer.is_alive():
        raise RuntimeError('Question client input did not close after cancellation')
    if errors:
        raise errors[0]
    return {'exit_code': process.returncode, 'reason': reason,
            'elapsed_seconds': round(time.monotonic() - start, 3)}
