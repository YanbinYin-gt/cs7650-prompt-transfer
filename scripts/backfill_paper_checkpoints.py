"""Reconstruct v2 rounds 0–4 from the historical memory transaction receipts."""

import argparse
from pathlib import Path

from prompt_evolver.checkpointing import checkpoint_evidence
from prompt_evolver.data import DOMAINS, Dataset
from prompt_evolver.storage import digest, immutable, load_env, read_json

from checkpoint_study import freeze, load


def recover_memory(fold, iteration, version, previous):
    activity = fold / 'memory_activity' / version
    tag = f'iteration_{iteration:03}'
    if iteration == 0:
        receipts = sorted(activity.glob('baseline_memory_operation_*.json'))
    else:
        if version == previous:
            receipts = sorted(activity.glob(f'{tag}_attempt_*.json'))
        else:
            receipts = [activity / 'candidate_retrieve_check.json']
        receipts += sorted(activity.glob(f'{tag}_outcome_operation_*.json'))
        receipts += [fold / 'memory_encodings' / f'{tag}_outcome' / 'commit.json',
                     activity / f'{tag}_consolidate.json']

    following = sorted(activity.glob(f'iteration_{iteration + 1:03}_attempt_*_reflection_retrieve.json'))[0]
    expected = read_json(following)['before_hash']
    for receipt in reversed(receipts):
        if receipt.is_file():
            files = read_json(receipt)['files']
            if digest(files) == expected:
                return receipt, files, following
    if iteration == 0:
        initial = fold / 'initial_snapshot' / 'memory_state.json'
        files = read_json(initial)
        if digest(files) == expected:
            return initial, files, following
    raise ValueError(f'Cannot verify pre-round memory for {fold.name}, round {iteration}')


def prepare(source_config, output):
    config = read_json(source_config)
    source = Path(config['run_dir'])
    if output.resolve() == source.resolve():
        raise ValueError('Use a separate directory for the paper backfill')
    original_gate = read_json(config['test_gate'])
    runtime = Path(__file__).resolve().parents[1] / 'src' / 'prompt_evolver'
    assert original_gate['source_hashes'] == {
        path.name: digest(path.read_bytes()) for path in sorted(runtime.glob('*.py'))
    }
    assert original_gate['solver_config_hash'] == digest(config['solver'])
    fingerprints = Dataset(config['data_dir']).fingerprints()
    config.update(run_dir=str(output), test_gate=str(output / 'all_prompts_frozen.json'),
                  checkpoint_iterations=list(range(5)))
    provenance = {}

    for domain in DOMAINS:
        original = source / f'fold_{domain}'
        target = output / original.name
        finished = read_json(original / 'state.json')
        assert read_json(original / 'dataset_fingerprints.json') == fingerprints
        assert finished['status'] == 'evolution_complete'
        history = finished['history']
        assert len(history) == config['iterations']
        immutable(target / 'state.json', finished)
        provenance[domain] = {}
        for iteration in range(6):
            decision = history[iteration - 1] if iteration else None
            previous = decision['previous'] if decision else 'v000'
            version = decision['candidate'] if decision and decision['accepted'] else previous
            receipt, files, following = recover_memory(original, iteration, version, previous)
            if iteration == 5:
                # Independent positive control against the first saved checkpoint.
                saved = original / 'checkpoints' / 'round_005' / 'agent'
                assert digest(files) == digest(read_json(saved / 'memory_state.json'))
                for name in ('skill.md', 'memory.py'):
                    assert (saved / name).read_bytes() == (original / 'versions' / version / name).read_bytes()
                continue

            snapshot = target / 'checkpoints' / f'round_{iteration:03}'
            immutable(snapshot / 'state.json', {'active': version})
            agent = snapshot / 'agent'
            version_dir = original / 'versions' / version
            for name in ('skill.md', 'memory.py'):
                immutable(agent / name, (version_dir / name).read_text())
            immutable(agent / 'memory_state.json', files)
            provenance[domain][iteration] = {
                'version': version,
                'memory_receipt': str(receipt.relative_to(source)),
                'next_round_receipt': str(following.relative_to(source)),
                'agent_hashes': {path.name: digest(path.read_bytes()) for path in sorted(agent.iterdir())},
            }
        checkpoint_evidence(original / 'evidence', target / 'evidence', max(config['checkpoint_iterations']))

    immutable(output / 'reconstruction.json', provenance)
    immutable(output / 'config.json', config)
    print(f'Verified 20 reconstructed fold states against subsequent receipts: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'freeze'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-config', type=Path, default=Path('configs/study_v2.json'))
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args.source_config, args.output)
    else:
        load_env()
        freeze(load(args.output / 'config.json'))
