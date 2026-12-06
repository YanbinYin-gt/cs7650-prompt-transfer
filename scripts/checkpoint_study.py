"""V2: train source-only, freeze agents, privately deploy, then evaluate all snapshots."""
import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from prompt_evolver.controller import Experiment,fold_lock
from prompt_evolver.checkpointing import checkpoint_evidence
from prompt_evolver.data import DOMAINS
from prompt_evolver.prompts import solver_instruction
from prompt_evolver.storage import read_json,immutable,digest,snapshot,load_env,now


def load(config_path):
    config=read_json(config_path)
    os.environ.setdefault('PROMPT_EVOLVER_API_LOCK',str(Path(config['run_dir'])/'api_transport.lock'))
    return config


def freeze(config):
    root=Path(config['run_dir']);checkpoint_ids=config['checkpoint_iterations']
    # Every fold must finish learning before ANY target opt conditioning/deployment.
    for domain in DOMAINS:
        fold=root/('fold_'+domain);state=read_json(fold/'state.json')
        if state['status']!='evolution_complete' or len(state['history'])!=config['iterations']:
            raise RuntimeError('Finish all ten source rounds in all four folds before deployment')
        if any(h['candidate_validation'] is None for h in state['history']):
            raise RuntimeError('Every counted round must have a completed candidate validation')
        for iteration in checkpoint_ids:
            if not (fold/'checkpoints'/f'round_{iteration:03}/state.json').exists():
                raise RuntimeError('Missing source agent checkpoint')
    def one(domain):
        exp=Experiment(config,domain)
        with fold_lock(exp.fold):
            exp.prepare()
            stages={};system_stages={}
            frozen_record={'time':now(),'training_iterations':config['iterations'],
                           'kind':'agents_frozen_before_private_target_deployment','checkpoints':{}}
            # Seal every checkpoint's full skill/code/state before target examples.
            for iteration in checkpoint_ids:
                source=exp.fold/'checkpoints'/f'round_{iteration:03}'
                dst=exp.fold/'frozen_checkpoints'/f'round_{iteration:03}'
                snapshot(source/'agent',dst)
                frozen_record['checkpoints'][str(iteration)]={p:digest((dst/p).read_bytes()) for p in ('skill.md','memory.py','memory_state.json')}
                hashes=checkpoint_evidence(exp.fold/'evidence',exp.fold/'private/deployment/evidence'/f'round_{iteration:03}',iteration)
                immutable(exp.fold/'private/deployment/evidence_manifests'/f'round_{iteration:03}.json',hashes)
            if not (exp.fold/'frozen.json').exists():immutable(exp.fold/'frozen.json',frozen_record)
            elif read_json(exp.fold/'frozen.json')['checkpoints']!=frozen_record['checkpoints']:
                raise RuntimeError('Checkpoint policy changed after freeze')
            for iteration in checkpoint_ids:
                state=read_json(exp.fold/'checkpoints'/f'round_{iteration:03}/state.json')
                stage=f'checkpoint_{iteration:03}'
                dst=exp.fold/'frozen_checkpoints'/f'round_{iteration:03}'
                # Retrieval uses an isolated clone; deployment cannot update frozen memory.
                prompts=exp.agent.generate(state['active'],[domain],stage,dst,
                    frozen_evidence=exp.fold/'private/deployment/evidence'/f'round_{iteration:03}')
                stages[stage]={d:digest(p.encode()) for d,p in prompts.items()}
                system_stages[stage]={d:digest(solver_instruction(p,config['protected_output']).encode()) for d,p in prompts.items()}
            return 'fold_'+domain,stages,system_stages
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(one,DOMAINS))
        allowed={key:stages for key,stages,systems in records}
        systems={key:systems for key,stages,systems in records}
    marker=Path(config['test_gate'])
    record={'time':now(),'all_training_complete':True,'training_iterations':config['iterations'],
            'checkpoint_iterations':checkpoint_ids,'config_hash':digest(config),
            'target_opt_inputs_per_domain':config['target_opt_examples'],
            'target_prompts_visible_to_learner':False,'allowed_prompts':allowed,
            'allowed_system_prompts':systems,'solver_config_hash':digest(config['solver']),
            'source_hashes':{p.name:digest(p.read_bytes()) for p in sorted(Path('src/prompt_evolver').glob('*.py'))}}
    if marker.exists():
        if read_json(marker)['allowed_prompts']!=allowed:raise RuntimeError('Deployment prompt manifest changed')
    else:immutable(marker,record)
    print('All source agents frozen, 24 private deployment prompts fixed; test enabled.',flush=True)


def test(config,domain):
    exp=Experiment(config,domain)
    with fold_lock(exp.fold):
        if not Path(config['test_gate']).exists():raise RuntimeError('Complete global private deployment before test')
        exp.prepare();results={}
        for iteration in config['checkpoint_iterations']:
            stage=f'checkpoint_{iteration:03}'
            path=exp.fold/'private/deployment/prompts'/stage/(domain+'.md')
            metrics=exp.evaluator.evaluate({domain:path.read_text()},'test',stage,domain)
            results[str(iteration)]=metrics
        immutable(exp.fold/'checkpoint_test_results.json',results)
        print(results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['train','freeze','test']);p.add_argument('--config',default='configs/study_v2.json');p.add_argument('--task',type=int)
    a=p.parse_args();load_env();config=load(a.config)
    if a.phase=='freeze':freeze(config)
    else:
        if a.task is None or not 0<=a.task<4:raise ValueError('task must be 0..3')
        domain=DOMAINS[a.task]
        if a.phase=='train':print(Experiment(config,domain).run(),flush=True)
        else:test(config,domain)
