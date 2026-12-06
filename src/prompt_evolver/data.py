from __future__ import annotations

import hashlib
import json
from pathlib import Path

DOMAINS = ('books', 'movies', 'electronics', 'kitchen')
LABELS = ('positive', 'neutral', 'negative')
DESCRIPTIONS = {
    'books': 'Customer reviews of books and reading experiences.',
    'movies': 'Customer reviews of movies, television and viewing experiences.',
    'electronics': 'Customer reviews of electronic products and their use.',
    'kitchen': 'Customer reviews of home and kitchen products and their use.',
}


class Dataset:
    def __init__(self, root):
        self.root = Path(root)

    def load(self, domain, split):
        if domain not in DOMAINS or split not in ('opt', 'val', 'test'):
            raise ValueError('Only opt, val, test in the four domains are permitted')
        rows = [json.loads(line) for line in (self.root/domain/(split+'.jsonl')).open()]
        expected = {'opt': 210, 'val': 99, 'test': 600}[split]
        if len(rows) != expected:
            raise ValueError(f'{domain}/{split}: expected {expected}, got {len(rows)}; no subsampling allowed')
        for r in rows:
            if r['domain'] != domain or r['split'] != split or r['label'] not in LABELS:
                raise ValueError('Dataset metadata mismatch')
            if r['label'] != {1:'negative', 2:'negative', 3:'neutral', 4:'positive', 5:'positive'}[r['rating']]:
                raise ValueError('Invalid rating/label mapping')
        return rows

    def fingerprints(self):
        return {f'{d}/{s}': hashlib.sha256((self.root/d/(s+'.jsonl')).read_bytes()).hexdigest()
                for d in DOMAINS for s in ('opt', 'val', 'test')}

    def audit(self):
        summary = {}
        for d in DOMAINS:
            groups = {}
            for s in ('opt', 'val', 'test'):
                rows = self.load(d,s)
                groups[s] = {r['group_id'] for r in rows}
                summary[f'{d}/{s}'] = len(rows)
            for a,b in (('opt','val'), ('opt','test'), ('val','test')):
                if groups[a] & groups[b]:
                    raise ValueError(f'Group leakage: {d} {a}/{b}')
        return summary
