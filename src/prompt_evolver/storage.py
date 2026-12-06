from __future__ import annotations

import hashlib
import json
import os
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def digest(obj):
    return hashlib.sha256((obj if isinstance(obj, bytes) else encode(obj).encode())).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    """Exclusive evidence creation; idempotent only for identical bytes."""
    path = Path(path)
    data = value if isinstance(value, str) else encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp,0o400)
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.read_text() != data:
                raise RuntimeError(f"Refusing to overwrite evidence: {path}")
        dfd = os.open(path.parent,os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        os.unlink(tmp)


def snapshot(source,target,transform=None):
    """Publish a directory only after the complete copy and edits are ready."""
    target = Path(target)
    if target.exists():
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.snapshot-',dir=target.parent))
    try:
        shutil.copytree(source,staging,dirs_exist_ok=True)
        if transform is not None:
            transform(staging)
        os.rename(staging,target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(encode(obj))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_env(path='.env'):
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def safe_relative(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError('Path escapes permitted evidence root')
    return target
