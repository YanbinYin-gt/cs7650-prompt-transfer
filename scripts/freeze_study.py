import os
import argparse
"""Freeze every policy, condition on 3 unlabelled target-opt inputs, seal all prompts.

No solver is loaded or evaluated. Refuse until all 16 source searches complete.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from prompt_evolver.baselines import BaselineExperiment
from prompt_evolver.controller import Experiment
from prompt_evolver.data import DOMAINS
from prompt_evolver.storage import read_json, immutable, digest, load_env, now

parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/study_strict.json');args=parser.parse_args()
load_env();config=read_json(args.config);root=Path(config['run_dir'])
os.environ.setdefault('PROMPT_EVOLVER_API_LOCK',str(root/'api_transport.lock'))
methods=('ours','evoprompt','gepa','promptbreeder')
for method in methods:
    for domain in DOMAINS:
        folder=(root if method=='ours' else root/method)/('fold_'+domain)
        if method=='ours':
            state=read_json(folder/'state.json')
            if state['status']!='evolution_complete' or len(state['history'])!=config['iterations']:
                raise RuntimeError(f'Training incomplete: {method}/{domain}')
        else:
            complete=read_json(folder/'search_complete.json')
            if complete['iterations']!=config['iterations']:
                raise RuntimeError(f'Training incomplete: {method}/{domain}')

def freeze(item):
    method,domain=item
    if method=='ours':
        exp=Experiment(config,domain);initial,final=exp.freeze_prompts()
        prompts={'test_initial_shared':initial,'test_final_regenerated':final}
        key='fold_'+domain
    else:
        exp=BaselineExperiment(config,method,domain)
        prompt=exp.freeze_prompt();prompts={'final':{domain:prompt}}
        key=method+'/fold_'+domain
    return key,{stage:{d:digest(text.encode()) for d,text in values.items()} for stage,values in prompts.items()}

with ThreadPoolExecutor(max_workers=4) as pool:
    allowed=dict(pool.map(freeze,[(m,d) for m in methods for d in DOMAINS]))
marker=Path(config['test_gate'])
if not marker.exists():
    immutable(marker,{'time':now(),'config_hash':digest(config),'all_training_complete':True,
        'target_opt_inputs_per_domain':3,'labels_in_target_inputs':False,'allowed_prompts':allowed})
else:
    if read_json(marker)['allowed_prompts']!=allowed:raise RuntimeError('Frozen prompt manifest changed')
print('All 16 policies and final prompts frozen. Test is now permitted.',flush=True)
