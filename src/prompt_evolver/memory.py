from __future__ import annotations

import ast
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile

from .storage import atomic_json, digest, encode, immutable, read_json

MEMORY_CONTRACT = '''Design your own experience-memory algorithm and schema; no taxonomy is prescribed.
Return JSON {"design": "your design description", "code": "complete Python module"}.
The module MUST define handle(request: dict, fs) -> dict.
request contains operation (initialize/store/retrieve/consolidate) and payload (dict).
The caller invokes store with a new experience, retrieve with query and domain, consolidate
after each iteration. Decide how to represent, index, rank, summarize and consolidate.
fs is a controlled virtual filesystem with read_text(path), write_text(path,text),
list_files(prefix=""), exists(path), delete(path). Paths begin memory/ (read/write)
or evidence/ (immutable read-only). Use these interfaces, NOT open(), pathlib I/O or os I/O.
Only memory/ files persist. You can freely choose their names, contents and organization.
Evidence contains only opt trajectories and opt-based attempt metadata. Validation/test tasks, labels, predictions and selection scores are not visible.
Retrieval must return a JSON object containing the useful information you choose.
Imports available: json, re, math, collections, statistics, hashlib, heapq, itertools,
datetime, difflib, functools, base64, string, typing, random, time, pathlib (pure paths only).
No network, subprocess, native host-filesystem access, credential access, pip, threads or processes.
Limits: CPU 10s, wall 20s, RAM 512MiB, output 4MiB, persistent memory 2MiB/128 files.
Code changes must tolerate existing persisted files, including rollback and older schemas.
Do not put task prompts in memory or retrieve old task prompt text; learn transferable rules.
The host provides persistence, isolation, immutable evidence, versioning and rollback only.
'''


def validate_code(code):
    tree = ast.parse(code)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'handle']
    if len(funcs) != 1 or len(funcs[0].args.args) != 2:
        raise ValueError('Generated memory must define handle(request, fs)')


class Memory:
    def __init__(self, state_dir, evidence_dir, activity_dir):
        self.state = Path(state_dir)
        self.evidence = Path(evidence_dir)
        self.activity = Path(activity_dir)

    def call(self, operation, payload, call_id):
        receipt = self.activity / (call_id + '.json')
        state_file = self.state/'memory_state.json'
        before = read_json(state_file) if state_file.exists() else {}
        code = (self.state/'memory.py').read_text()
        validate_code(code)
        evidence = {str(p.relative_to(self.evidence)): p.read_text()
                    for p in sorted(self.evidence.rglob('*')) if p.is_file()}
        identity = digest({'operation': operation, 'payload': payload, 'code': code})
        if receipt.exists():
            cached = read_json(receipt)
            if cached['identity'] != identity:
                raise RuntimeError('Memory call identity changed during resume')
            # Replay the durable transaction after an interrupted state commit.
            atomic_json(state_file, cached['files'])
            return cached['result']
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            req = encode({'code': code, 'files': before, 'evidence': evidence,
                          'request': {'operation': operation, 'payload': payload}})
            p = subprocess.run([sys.executable, '-I', '-S', str(Path(__file__).with_name('sandbox_worker.py'))],
                    input=req.encode(), stdout=stdout, stderr=stderr, timeout=20,
                    env={'LANG':'C.UTF-8', 'PYTHONHASHSEED':'0'}, close_fds=True, cwd='/')
            stdout.seek(0)
            output = stdout.read(4*1024*1024+1)
            stderr.seek(0)
            err = stderr.read(4000).decode(errors='replace')
        if p.returncode != 0:
            raise RuntimeError(f'Sandbox failure {p.returncode}: {output[:2000].decode(errors="replace")} {err}')
        result = json.loads(output)
        if result['result'].get('ok') is False:
            raise ValueError('Generated memory reported failure: '+encode(result['result'])[:2000])
        files = result['files']
        if not isinstance(files, dict) or len(files) > 128:
            raise ValueError('Invalid/excessive memory files')
        for name, content in files.items():
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or str(path) in ('', '.') or not isinstance(content, str):
                raise ValueError('Invalid generated memory path/content')
        if len(encode(files).encode()) > 2*1024*1024:
            raise ValueError('Memory storage exceeds budget')
        immutable(receipt, {'identity': identity, 'operation': operation,
                           'evidence_hash': digest(evidence),
                           'payload': payload, 'before_hash': digest(before),
                           'result': result['result'], 'files': files})
        atomic_json(state_file, files)
        return result['result']
