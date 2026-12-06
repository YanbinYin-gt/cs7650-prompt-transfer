import os
"""One independent fold/method per Slurm array task; no inter-fold experience."""
import argparse
from pathlib import Path
from prompt_evolver.baselines import BaselineExperiment
from prompt_evolver.controller import Experiment
from prompt_evolver.data import DOMAINS
from prompt_evolver.storage import load_env, read_json
p=argparse.ArgumentParser();p.add_argument('task',type=int);p.add_argument('--test',action='store_true');p.add_argument('--config',default='configs/study_strict.json');a=p.parse_args()
methods=('ours','evoprompt','gepa','promptbreeder')
if not 0<=a.task<16:raise ValueError('task must be 0..15')
method=methods[a.task//4];fold=DOMAINS[a.task%4]
load_env();c=read_json(a.config)
os.environ.setdefault('PROMPT_EVOLVER_API_LOCK',str(Path(c['run_dir'])/'api_transport.lock'))
print(f'Starting {method} held-out {fold}',flush=True)
if method=='ours':
    e=Experiment(c,fold)
    print(e.finalize() if a.test else e.run(),flush=True)
else:print(BaselineExperiment(c,method,fold).run(finalize=a.test),flush=True)
