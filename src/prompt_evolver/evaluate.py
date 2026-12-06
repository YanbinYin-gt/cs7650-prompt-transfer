from __future__ import annotations

from collections import Counter
from pathlib import Path

from .prompts import solver_instruction
from .data import LABELS
from .storage import digest, encode, immutable, now, read_json


def parse_label(raw):
    # Strict output contract: explanations/multiple labels are invalid, scored wrong.
    text = raw.strip()
    return text if text in LABELS else None


def aggregate(scores):
    return {'accuracy_by_domain':scores,'mean_accuracy':sum(scores.values())/len(scores)}


class Evaluator:
    def __init__(self, dataset, solver, private_root, evidence_root, max_validation_queries, test_gate=None, test_key=None, protected_output=False, solver_config=None):
        self.data,self.solver = dataset,solver
        self.private,self.evidence = Path(private_root),Path(evidence_root)
        self.max_queries = max_validation_queries
        self.test_gate = Path(test_gate) if test_gate else None
        self.test_key = test_key
        self.protected_output = protected_output
        self.solver_config = solver_config

    def evaluate(self, prompts, split, stage, held_out):
        if split in ('opt','val') and held_out in prompts:
            raise ValueError('Held-out examples are sealed during evolution')
        if split not in ('opt','val','test'):
            raise ValueError('Invalid evaluation split')
        out = self.private/'metrics'/stage/(split+'.json')
        identity = digest({'prompts':prompts,'output_contract':'strict_label_v1'}) if self.protected_output else digest(prompts)
        if split == 'test':
            if not (self.private.parent/'frozen.json').exists():
                raise ValueError('Test access requires a frozen agent')
            if self.test_gate is not None:
                if not self.test_gate.exists():
                    raise ValueError('All training and final prompts must be frozen before test')
                gate=read_json(self.test_gate)
                allowed=gate['allowed_prompts'][self.test_key][stage]
                if 'solver_config_hash' in gate and digest(self.solver_config)!=gate['solver_config_hash']:
                    raise ValueError('Solver settings changed after global freeze')
                if 'source_hashes' in gate:
                    current={p.name:digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))}
                    if current!=gate['source_hashes']:raise ValueError('Runtime source changed after global freeze')
                if 'allowed_system_prompts' in gate:
                    systems={d:digest(solver_instruction(p,self.protected_output).encode()) for d,p in prompts.items()}
                    if systems!=gate['allowed_system_prompts'][self.test_key][stage]:
                        raise ValueError('Protected solver instruction changed after global freeze')
                if {d:digest(p.encode()) for d,p in prompts.items()} != allowed:
                    raise ValueError('Test prompt differs from the globally frozen manifest')
        if out.exists():
            record = read_json(out)
            if record['prompt_hash'] != identity:
                raise ValueError('Evaluation identity changed')
            return record['metrics']
        if split == 'val':
            ledger = self.private/'validation_queries'
            entry = ledger/(stage+'.json')
            if not entry.exists():
                if len(list(ledger.glob('*.json'))) >= self.max_queries:
                    raise RuntimeError('Validation query budget exhausted')
                immutable(entry,{'time':now(),'stage':stage,'prompt_hash':identity,'domains':sorted(prompts)})
            elif read_json(entry)['prompt_hash'] != identity:
                raise RuntimeError('Validation query changed on resume')
        scores = {}
        for domain,prompt in prompts.items():
            domain_score = self.private/'validation_aggregates'/stage/(domain+'.json')
            if split == 'val' and domain_score.exists():
                saved = read_json(domain_score)
                if saved['prompt_hash'] != digest(prompt.encode()):
                    raise RuntimeError('Validation aggregate prompt changed')
                scores[domain] = saved['accuracy']
                continue
            rows = self.data.load(domain,split)
            requests = [([{'role':'system','content':solver_instruction(prompt,self.protected_output)},
                          {'role':'user','content':r['text']}],
                        f'{stage}/{split}/{domain}/{r["id"]}',split != 'opt') for r in rows]
            raw = self.solver.infer_many(requests)
            predictions = [parse_label(x) for x in raw]
            correct = sum(pred == r['label'] for pred,r in zip(predictions,rows))
            scores[domain] = correct/len(rows)
            if split == 'val':
                immutable(domain_score,{'prompt_hash':digest(prompt.encode()),
                    'accuracy':scores[domain],'n':len(rows)})
            if split == 'opt':
                trajectories = [{'id':r['id'],'domain':domain,'input':r['text'],'gold':r['label'],
                    'prediction':pred,'correct':pred == r['label'],'raw_output':text,
                    'prompt_hash':digest(prompt.encode()),'group_id':r['group_id']}
                    for r,pred,text in zip(rows,predictions,raw)]
                immutable(self.evidence/'opt'/stage/(domain+'.jsonl'),
                          ''.join(encode(t).replace('\n','')+'\n' for t in trajectories))
            print(f'{stage} {split} {domain}: {correct}/{len(rows)} = {scores[domain]:.4f}',flush=True)
        metrics = aggregate(scores)
        immutable(out,{'prompt_hash':identity,'metrics':metrics})
        # Only this aggregate object crosses the evaluator-to-agent interface.
        return metrics

    def opt_summary(self, stage):
        import json
        summary = {}
        for file in sorted((self.evidence/'opt'/stage).glob('*.jsonl')):
            rows = [json.loads(x) for x in file.read_text().splitlines()]
            confusion = Counter((r['gold'],r['prediction'] or 'invalid') for r in rows)
            summary[file.stem] = {'n':len(rows),'accuracy':sum(r['correct'] for r in rows)/len(rows),
                'confusion':{f'{a}->{b}':n for (a,b),n in confusion.items()},
                'invalid_outputs':sum(r['prediction'] is None for r in rows),
                'invalid_output_examples':[r for r in rows if r['prediction'] is None][:12],
                'error_examples':[r for r in rows if not r['correct']][:12],
                'full_trajectory_path':str(file.relative_to(self.evidence))}
        return summary


def opt_format_valid(summary):
    """Opt-only gate. Missing/empty evidence is never treated as format success."""
    return bool(summary) and all(x['n'] > 0 and x.get('invalid_outputs', 0) == 0
                                 for x in summary.values())
