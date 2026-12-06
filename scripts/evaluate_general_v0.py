"""Evaluate the sealed shared General Prompt only; no generator or learning calls."""
import argparse
from pathlib import Path

from prompt_evolver.controller import fold_lock
from prompt_evolver.data import Dataset, DOMAINS
from prompt_evolver.evaluate import Evaluator
from prompt_evolver.initialization import GeneralPromptStore
from prompt_evolver.solver import make_solver
from prompt_evolver.storage import immutable, load_env, now, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/smoke.json')
    parser.add_argument('--run-dir',default='runs/general_prompt_v0_test')
    args = parser.parse_args()
    load_env()
    config = read_json(args.config)
    root = Path(args.run_dir)
    prompt,metadata = GeneralPromptStore().load()
    data = Dataset(config['data_dir'])
    with fold_lock(root):
        immutable(root/'config.json',{'solver':config['solver'],'seed':config['seed'],
            'data_dir':config['data_dir'],'prompt_source':str(GeneralPromptStore().path),
            'prompt_sha256':metadata['prompt_sha256'],'domains':list(DOMAINS),
            'split':'test','samples_per_domain':600,'learning':False})
        immutable(root/'dataset_fingerprints.json',data.fingerprints())
        if not (root/'frozen.json').exists():
            immutable(root/'frozen.json',{'time':now(),'prompt_sha256':metadata['prompt_sha256'],
                'scope':'Fixed project General Prompt only; no skill/memory evolution or feedback'})
        solver = make_solver(config['solver'],root/'private/solver',config['seed'])
        evaluator = Evaluator(data,solver,root/'private',root/'evidence',0)
        metrics = evaluator.evaluate({d:prompt for d in DOMAINS},'test','general_prompt_v0',None)
        if GeneralPromptStore().load()[1]['prompt_sha256'] != metadata['prompt_sha256']:
            raise RuntimeError('Canonical prompt changed during evaluation')
        results = {'prompt_sha256':metadata['prompt_sha256'],'solver':config['solver']['model'],
            'solver_revision':config['solver']['revision'],'seed':config['seed'],
            'split':'test','samples_per_domain':600,'total_samples':2400,
            'correct_by_domain':{d:round(metrics['accuracy_by_domain'][d]*600) for d in DOMAINS},
            **metrics}
        results['total_correct'] = sum(results['correct_by_domain'].values())
        immutable(root/'results.json',results)
        lines = ['# Shared initial General Prompt: fixed test evaluation','',
                 f'Prompt SHA-256: `{metadata["prompt_sha256"]}`. Frozen local Llama, seed {config["seed"]}.',
                 '', '| Domain | Correct / total | Accuracy |','|---|---:|---:|']
        for d in DOMAINS:
            lines.append(f'| {d} | {results["correct_by_domain"][d]} / 600 | {metrics["accuracy_by_domain"][d]:.2%} |')
        lines.append(f'| **Overall** | **{results["total_correct"]} / 2400** | **{metrics["mean_accuracy"]:.2%}** |')
        lines += ['', 'No DeepSeek calls, prompt regeneration, memory writes or self-improvement were performed.']
        immutable(root/'RESULTS.md','\n'.join(lines)+'\n')
        print(results,flush=True)


if __name__=='__main__':
    main()
