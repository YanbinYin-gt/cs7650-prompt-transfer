"""Seal the append-only source evidence available at each training checkpoint."""
from pathlib import Path
import re
from .storage import immutable,digest


def checkpoint_evidence(source,target,iteration):
    source,target=Path(source),Path(target)
    hashes={}
    for path in sorted(source.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(source)
        if relative.parts[0] not in ('opt','attempts','baseline.json'):continue
        stages=[int(m[1]) for part in relative.parts if (m:=re.search(r'iteration_(\d+)',part))]
        if any(i>iteration for i in stages):continue
        content=path.read_text();immutable(target/relative,content)
        hashes[str(relative)]=digest(content.encode())
    # Fail closed if a previous deployment somehow included additional evidence.
    actual={str(p.relative_to(target)) for p in target.rglob('*') if p.is_file()}
    if actual!=set(hashes):raise RuntimeError('Checkpoint evidence contains unexpected files')
    return hashes
