"""Resolve an already-open Windows file without opening it a second time."""
from __future__ import annotations

import ntpath
import os
import threading

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _final_path = ctypes.WinDLL('kernel32', use_last_error=True).GetFinalPathNameByHandleW
    _final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    _final_path.restype = wintypes.DWORD
    _buffers = threading.local()


def normalized_path(path: str) -> str:
    if path[:8].casefold() == '\\\\?\\unc\\':
        path = '\\\\' + path[8:]
    elif path.startswith('\\\\?\\'):
        path = path[4:]
    return ntpath.normcase(ntpath.normpath(path))


def opened_file_path(descriptor: int) -> str:
    if os.name != 'nt':
        raise OSError('Windows file handles are unavailable')
    if not hasattr(_buffers, 'path'):
        _buffers.path = ctypes.create_unicode_buffer(512)
    handle = msvcrt.get_osfhandle(descriptor)
    while True:
        buffer = _buffers.path
        # Zero requests the normalized final name with a DOS volume path.
        length = _final_path(handle, buffer, len(buffer), 0)
        if length == 0:
            raise ctypes.WinError(ctypes.get_last_error())
        if length < len(buffer):
            return normalized_path(buffer.value)
        if length > 32768:
            raise OSError('Resolved Windows file path exceeds supported length')
        _buffers.path = ctypes.create_unicode_buffer(length + 1)
