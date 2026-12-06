"""Audit primary held-out results, data isolation, frozen state and query budgets."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from prompt_evolver.data import Dataset, DOMAINS
from prompt_evolver.conditioning import opt_inputs
from prompt_evolver.evaluate import parse_label
from prompt_evolver.storage import read_json, digest, atomic_json

methods=('ours','evoprompt','gepa','promptbreeder')
data=Dataset('data');fingerprints=data.fingerprints()
report=Path('reports/rsi/2026-11-11-cross-domain')

def check(item):
    method,domain=item
    root=Path('runs/study_20261111_strict') if method=='ours' else Path('runs/study_20261111_strict')/method
    fold=root/('fold_'+domain)
    if not (fold/'final_results.json').exists():return {'method':method,'domain':domain,'status':'pending'}
    assert read_json(fold/'dataset_fingerprints.json')==fingerprints
    config=read_json(fold/'config.json');assert config['held_out']==domain
    assert config['iterations']==5
    entries=list((fold/'private/validation_queries').glob('*.json'))
    assert len(entries)<=6
    for p in entries:
        assert set(read_json(p)['domains'])==set(DOMAINS)-{domain}
    for stage in (fold/'private/solver').iterdir():
        if stage.is_dir():
            assert not (stage/'opt'/domain).exists()
            assert not (stage/'val').exists()
    frozen=read_json(fold/'frozen.json')
    if method=='ours':
        state=read_json(fold/'state.json');assert state['status']=='evolution_complete'
        assert len(state['history'])==5
        assert state['active']==frozen['version']
        for filename,key in [('skill.md','skill_hash'),('memory.py','memory_code_hash')]:
            assert digest((fold/'frozen_agent'/filename).read_bytes())==frozen[key]
        assert digest(read_json(fold/'frozen_agent/memory_state.json'))==frozen['memory_state_hash']
        stage='test_final_regenerated'
    else:
        assert digest((fold/'final_prompt.md').read_bytes())==frozen['prompt_hash']
        stage='final'
    predictions=[];truth=data.load(domain,'test')
    gate=read_json(config['test_gate'])
    assert gate['all_training_complete']
    freeze_time=max(datetime.fromisoformat(frozen['time']),datetime.fromisoformat(gate['time']))
    examples=(fold/'prompts/test_final_regenerated'/(domain+'.opt_examples.json')) if method=='ours' else fold/'final_opt_examples.json'
    assert read_json(examples)==opt_inputs(config,domain)
    assert len(read_json(examples))==3
    assert all(set(e)=={'id','input'} for e in read_json(examples))
    allowed_usage={'time','sample_invocations','prompt_tokens','completion_tokens','batch_seconds'}
    for usage in (fold/'private/solver_usage').rglob('*.json'):
        assert set(read_json(usage))==allowed_usage
    for row in truth:
        response=read_json(fold/'private/solver'/stage/'test'/domain/row['id']/'response.json')
        assert datetime.fromisoformat(response['time'])>=freeze_time
        predictions.append(parse_label(response['output']))
    correct=sum(p==r['label'] for p,r in zip(predictions,truth))
    final=read_json(fold/'final_results.json')
    score=final['final']['held_out_accuracy'] if method=='ours' else final['held_out_accuracy']
    assert abs(score-correct/600)<1e-12
    return {'method':method,'domain':domain,'status':'passed','correct':correct,'n':600,
            'invalid_outputs':sum(p is None for p in predictions),'validation_queries':len(entries)}

with ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(check,[(m,d) for m in methods for d in DOMAINS]))
passed=sum(r['status']=='passed' for r in results)
atomic_json(report/'rounds/0001/evidence/integrity.json',{'passed':passed,'expected':16,'results':results})
print(f'Integrity checks passed for {passed}/16 completed folds')
