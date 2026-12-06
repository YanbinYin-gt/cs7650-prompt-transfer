"""Audit final v2 checkpoints, privacy, prompt identity, and delayed test execution."""
import json
import re
from pathlib import Path
from prompt_evolver.conditioning import opt_inputs
from prompt_evolver.data import Dataset,DOMAINS
from prompt_evolver.evaluate import parse_label
from prompt_evolver.prompts import validate_output_contract
from prompt_evolver.storage import read_json,digest,atomic_json

c=read_json('configs/study_v2.json');root=Path(c['run_dir']);gate=read_json(c['test_gate']);audit={}
assert gate['all_training_complete'] and not gate['target_prompts_visible_to_learner']
for d in DOMAINS:
    fold=root/('fold_'+d);s=read_json(fold/'state.json');frozen=read_json(fold/'frozen.json')
    assert s['status']=='evolution_complete' and len(s['history'])==10
    assert read_json(fold/'dataset_fingerprints.json')==Dataset(c['data_dir']).fingerprints()
    assert all(h['candidate_validation'] is not None for h in s['history'])
    # Source histories must show a real code/skill edit, even if host keeps incumbent.
    for h in s['history']:
        old,new=(fold/'versions'/h[k] for k in ('previous','candidate'))
        assert any((old/f).read_bytes()!=(new/f).read_bytes() for f in ('skill.md','memory.py'))
    assert not list((fold/'private/solver').glob('*/val/*/*/response.json'))
    for p in (fold/'private/solver_usage').rglob('*.json'):
        assert set(read_json(p))=={'time','sample_invocations','prompt_tokens','completion_tokens','batch_seconds'}
    scores={};invalid={}
    for i in c['checkpoint_iterations']:
        stage=f'checkpoint_{i:03}';policy=fold/'frozen_checkpoints'/f'round_{i:03}'
        for f,sha in frozen['checkpoints'][str(i)].items():assert digest((policy/f).read_bytes())==sha
        manifest=read_json(fold/'private/deployment/evidence_manifests'/f'round_{i:03}.json')
        sealed=fold/'private/deployment/evidence'/f'round_{i:03}'
        assert {str(p.relative_to(sealed)) for p in sealed.rglob('*') if p.is_file()}==set(manifest)
        for name,sha in manifest.items():
            assert digest((sealed/name).read_bytes())==sha==digest((fold/'evidence'/name).read_bytes())
            assert all(int(m[1])<=i for part in Path(name).parts if (m:=re.search(r'iteration_(\d+)',part)))
        prompt=(fold/'private/deployment/prompts'/stage/(d+'.md')).read_text();validate_output_contract(prompt)
        assert digest(prompt.encode())==gate['allowed_prompts']['fold_'+d][stage][d]
        examples=read_json(fold/'private/deployment/prompts'/stage/(d+'.opt_examples.json'))
        assert examples==opt_inputs(c,d) and len(examples)==3
        assert all(set(x)=={'id','input'} for x in examples)
        assert not (fold/'prompts'/stage).exists()
        assert all(stage not in str(p.relative_to(fold/'evidence')) for p in (fold/'evidence').rglob('*'))
        rows=Dataset(c['data_dir']).load(d,'test');predictions=[]
        for row in rows:
            response=read_json(fold/'private/solver'/stage/'test'/d/row['id']/'response.json')
            assert response['time']>=gate['time']>=frozen['time']
            predictions.append(parse_label(response['output']))
        score=sum(p==r['label'] for p,r in zip(predictions,rows))/len(rows)
        assert score==read_json(fold/'checkpoint_test_results.json')[str(i)]['accuracy_by_domain'][d]
        scores[str(i)]=score;invalid[str(i)]=sum(x is None for x in predictions)
    audit[d]={'passed':True,'test_accuracy':scores,'invalid_test_outputs':invalid,'counted_rounds':10}
atomic_json(Path('reports/rsi/2026-11-11-cross-domain/rounds/0002/evidence/integrity.json'),audit)
print('V2 audit passed: 4 folds, 24 checkpoints, delayed test, private deployment, strict scores.')
