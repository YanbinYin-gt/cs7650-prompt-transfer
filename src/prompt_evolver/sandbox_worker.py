"""Isolated worker; no project imports, credentials, network or host-file access.

Everything needed is preloaded before installing a kernel syscall allowlist.
The generated program sees a virtual filesystem, committed by the parent only
after validating its output. This deliberately needs no user namespaces/GPU.
"""
import base64
import collections
import ctypes
import datetime
import difflib
import errno
import functools
import hashlib
import heapq
import io
import itertools
import json
import math
import os
import pathlib
import random
import re
import resource
import socket
import statistics
import string
import sys
import time
import traceback
import typing


class MemoryFS:
    def __init__(self, files, evidence):
        self.files = dict(files)
        self.evidence = dict(evidence)

    @staticmethod
    def check(path):
        p = pathlib.PurePosixPath(path)
        if p.is_absolute() or '..' in p.parts or str(p) in ('', '.'):
            raise ValueError('Unsafe virtual path')
        return str(p)

    def read_text(self, path):
        p = self.check(path)
        if p.startswith('memory/'):
            return self.files[p[7:]]
        if p.startswith('evidence/'):
            return self.evidence[p[9:]]
        raise PermissionError('Use memory/ or evidence/')

    def write_text(self, path, text):
        p = self.check(path)
        if not p.startswith('memory/') or not isinstance(text, str):
            raise PermissionError('Only text writes under memory/ permitted')
        self.check(p[7:])
        self.files[p[7:]] = text

    def list_files(self, prefix=''):
        return sorted(p for p in ([f'memory/{p}' for p in self.files] +
                                 [f'evidence/{p}' for p in self.evidence]) if p.startswith(prefix))

    def exists(self, path):
        return path in self.list_files()

    def delete(self, path):
        p = self.check(path)
        if not p.startswith('memory/'):
            raise PermissionError('Evidence is immutable')
        self.files.pop(p[7:], None)


def restrict():
    # libseccomp works on aarch64 and x86_64; fail closed if unavailable.
    sec = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    deny = 0x00050000 | errno.EPERM
    allow = 0x7fff0000
    ctx = sec.seccomp_init(deny)
    if not ctx:
        raise RuntimeError('seccomp initialization failed')
    allowed = ('read', 'write', 'close', 'fstat', 'lseek', 'brk', 'mmap', 'mprotect',
               'munmap', 'mremap', 'madvise', 'futex', 'clock_gettime', 'gettimeofday',
               'getrandom', 'rt_sigaction', 'rt_sigprocmask', 'rt_sigreturn',
               'sigaltstack', 'getpid', 'gettid', 'exit', 'exit_group', 'restart_syscall')
    for name in allowed:
        num = sec.seccomp_syscall_resolve_name(name.encode())
        if num >= 0 and sec.seccomp_rule_add(ctx, allow, num, 0) != 0:
            raise RuntimeError('seccomp rule failed')
    if sec.seccomp_load(ctx) != 0:
        raise RuntimeError('seccomp installation failed')
    sec.seccomp_release(ctx)


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (512*1024*1024,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4*1024*1024,)*2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    request = json.load(sys.stdin)
    code = compile(request['code'], '<generated-memory>', 'exec')
    os.environ.clear()
    fs = MemoryFS(request['files'], request['evidence'])
    original_evidence = dict(fs.evidence)
    restrict()
    namespace = {'__name__': 'generated_memory'}
    try:
        exec(code, namespace)
        result = namespace['handle'](request['request'], fs)
        if not isinstance(result, dict):
            raise TypeError('handle must return a JSON object')
        if fs.evidence != original_evidence:
            raise PermissionError('Attempt to mutate evidence')
        print(json.dumps({'result': result, 'files': fs.files}, ensure_ascii=False))
    except BaseException as exc:
        print(json.dumps({'error': type(exc).__name__, 'detail': str(exc)[:2000]}))
        sys.exit(1)


if __name__ == '__main__':
    main()
