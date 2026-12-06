from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .controller import Experiment
from .data import Dataset, DOMAINS
from .initialization import GeneralPromptStore
from .storage import atomic_json,encode,load_env,read_json


def main():
    parser = argparse.ArgumentParser(description='Genuine DeepSeek self-evolution with frozen Llama')
    parser.add_argument('command',choices=['audit','init-general','init','run','finalize','all-folds','export','download'])
    parser.add_argument('--config',default='configs/study_strict.json')
    parser.add_argument('--fold',choices=DOMAINS)
    parser.add_argument('--finalize',action='store_true',help='For all-folds, also freeze and run final test')
    args = parser.parse_args()
    load_env()
    config = read_json(args.config)
    if args.command == 'init-general':
        text,metadata = GeneralPromptStore().initialize(config['generator'])
        print(encode({'artifact':str(GeneralPromptStore().path),'manifest':metadata}))
        return
    if args.command == 'download':
        from huggingface_hub import snapshot_download
        c = config['solver']
        print(snapshot_download(c['model'],revision=c['revision'],
            cache_dir=c.get('cache_dir') or os.environ.get('PROMPT_EVOLVER_HF_CACHE'),
            allow_patterns=['*.json','*.safetensors','tokenizer.model','*.txt'],max_workers=4))
        return
    if args.command == 'audit':
        print(encode(Dataset(config['data_dir']).audit()))
        return
    folds = DOMAINS if args.command == 'all-folds' else [args.fold or config['held_out']]
    for fold in folds:
        exp = Experiment(config,fold)
        if args.command == 'init':
            exp.initialize()
            print('Fold skill and memory initialized; Iteration 0 loaded the shared project General Prompt.')
        elif args.command in ('run','all-folds'):
            result = exp.run()
            if args.command == 'all-folds' and args.finalize:
                result = exp.finalize()
            print(encode(result))
        elif args.command == 'finalize':
            print(encode(exp.finalize()))
        elif args.command == 'export':
            print(encode(exp.export()))
        # Reclaim local weights between independent folds; only the frozen solver
        # implementation is shared, never an evolving agent or its experience.
        if args.command == 'all-folds':
            del exp
            import gc
            gc.collect()
            if config['solver'].get('backend') == 'transformers':
                import torch
                torch.cuda.empty_cache()
    if args.command == 'all-folds' and args.finalize:
        results = [read_json(Path(config['run_dir'])/('fold_'+d)/'final_results.json') for d in DOMAINS]
        mean = {arm:{k:(sum(r[arm][k] for r in results)/4 if all(r[arm][k] is not None for r in results) else None)
                    for k in ('seen_accuracy','held_out_accuracy','mean_accuracy')}
                for arm in ('initial','final','improvement')}
        atomic_json(Path(config['run_dir'])/'cross_fold_results.json',{'folds':results,'mean':mean})


if __name__ == '__main__':
    main()
