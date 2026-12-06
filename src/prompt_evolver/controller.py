from __future__ import annotations

import contextlib
import fcntl
import json
from pathlib import Path
import shutil
import time
import traceback

from .agent import Agent
from .api import APITransportError
from .data import Dataset, DOMAINS
from .evaluate import Evaluator, opt_format_valid
from .solver import make_solver
from .initialization import GeneralPromptStore, PROTOCOL
from .storage import atomic_json, digest, encode, immutable, now, read_json, snapshot


def accepts(current, candidate, min_delta):
    return current is None or candidate['mean_accuracy'] > current['mean_accuracy'] + min_delta + 1e-12


@contextlib.contextmanager
def fold_lock(fold):
    fold.mkdir(parents=True,exist_ok=True)
    with (fold/'.lock').open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another controller is using this fold') from None
        yield


class Experiment:
    def __init__(self, config, held_out=None):
        self.config = dict(config)
        self.held_out = held_out or config['held_out']
        if self.held_out not in DOMAINS:
            raise ValueError('Unknown held-out domain')
        self.config['held_out'] = self.held_out
        if config['iterations'] < 0 or config['max_validation_queries'] < config['iterations']+1:
            raise ValueError('Invalid iteration/validation budget')
        self.fold = Path(config['run_dir'])/('fold_'+self.held_out)
        self.seen = [d for d in DOMAINS if d != self.held_out]
        self.data = Dataset(config['data_dir'])
        self.agent = Agent(self.fold,self.config)
        self.solver = make_solver(config['solver'],self.fold/'private'/'solver',config['seed'])
        self.evaluator = Evaluator(self.data,self.solver,self.fold/'private',self.fold/'evidence',config['max_validation_queries'],
            config.get('test_gate'),'fold_'+self.held_out,config.get('protected_output',False),config['solver'])

    def prepare(self):
        path = self.fold/'config.json'
        protocol_file = self.fold/'protocol.json'
        if path.exists() and not protocol_file.exists():
            raise RuntimeError('This is a preserved legacy experiment with per-domain initialization. '
                               'Use a new run_dir for the corrected shared-general protocol; old artifacts will not be migrated.')
        _,metadata = GeneralPromptStore().load()  # Read-only; never initializes.
        immutable(protocol_file,{'protocol':PROTOCOL+'-opt-only-v2','initial_general_sha256':metadata['prompt_sha256']})
        if path.exists() and read_json(path) != self.config:
            raise ValueError('Run configuration changed. Use a new run_dir for a different configuration.')
        immutable(path,self.config)
        immutable(self.fold/'dataset_fingerprints.json',self.data.fingerprints())
        immutable(self.fold/'data_audit.json',self.data.audit())
        code = {p.name:digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))}
        immutable(self.fold/'runtime_revisions'/(digest(code)+'.json'),{'source_hashes':code})
        if not (self.fold/'started.json').exists():
            immutable(self.fold/'started.json',{'time':now()})

    def initialize(self):
        with fold_lock(self.fold):
            self.prepare()
            self.agent.initialize(self.seen)
            return self.agent.baseline_prompts(self.seen)

    def run(self):
        with fold_lock(self.fold):
            self.prepare()
            self.agent.initialize(self.seen)
            state_file = self.fold/'state.json'
            if state_file.exists():
                state = read_json(state_file)
            else:
                initial_stage = 'initial_agent' if self.config.get('evaluate_initial_agent') else 'baseline'
                prompts = (self.agent.generate('v000',self.seen,initial_stage)
                           if self.config.get('evaluate_initial_agent') else self.agent.baseline_prompts(self.seen))
                self.evaluator.evaluate(prompts,'opt',initial_stage,self.held_out)
                if self.config.get('opt_format_gate') and not opt_format_valid(self.evaluator.opt_summary(initial_stage)):
                    # Keep opt failures available for repair, but never treat this
                    # unevaluated initial writer as a deployable incumbent.
                    val = None
                else:
                    val = self.evaluator.evaluate(prompts,'val',initial_stage,self.held_out)
                immutable(self.fold/'evidence'/'baseline.json',{
                    'prompt_source':'initial_agent' if self.config.get('evaluate_initial_agent') else 'project_shared_general',
                    'initial_general_sha256':GeneralPromptStore().load()[1]['prompt_sha256']})
                try:
                    self.agent.remember('v000', {'stage':'baseline',
                        'optimization':self.evaluator.opt_summary(initial_stage)},'baseline_memory')
                except APITransportError:
                    raise
                except Exception as exc:
                    # An invalid autonomous store request must not abort the fold.
                    immutable(self.fold/'private/failures/baseline_memory.json',
                              {'error_type':type(exc).__name__,'message':str(exc)[:2000]})
                state = {'active':'v000','next_iteration':1,'validation':val,'baseline_validation':val,
                         'history':[],'status':'running','feedback_stage':initial_stage}
                atomic_json(state_file,state)
            for iteration in range(state['next_iteration'],self.config['iterations']+1):
                if (self.fold/'frozen.json').exists():
                    raise RuntimeError('Frozen agent cannot resume self-improvement')
                state = (self.iteration_v2(state,iteration) if self.config.get('complete_rounds_only')
                         else self.iteration(state,iteration))
                atomic_json(state_file,state)
                self.export()
            state['status'] = 'evolution_complete'
            atomic_json(state_file,state)
            self.export()
            return state

    def iteration(self,state,iteration):
        tag = f'iteration_{iteration:03}'
        report = self.fold/'rounds'/tag
        report.mkdir(parents=True,exist_ok=True)
        if not (report/'plan.json').exists():
            immutable(report/'plan.json',{'time':now(),'active':state['active'],
                'criterion':f'candidate mean validation accuracy strictly greater than active + {self.config["acceptance_min_delta"]}',
                'scope':'API-generated skill and memory code only; regenerate all domain prompts',
                'validation_budget':self.config['max_validation_queries']})
        decision_file = report/'decision.json'
        # A decision is durable before state-pointer activation; replay after crash.
        if decision_file.exists():
            decision = read_json(decision_file)
        else:
            print(f'=== {tag}: active {state["active"]} ===',flush=True)
            # Reflect/evolve FIRST. Iteration 1 starts from shared-baseline feedback;
            # later rounds use the last accepted candidate's complete opt trajectories.
            current_stage = state['feedback_stage']
            summary = self.evaluator.opt_summary(current_stage)
            if self.config.get('direct_rejected_opt_feedback'):
                latest = state.get('latest_opt_stage', current_stage)
                summary = {'active_stage':current_stage,'active_optimization':summary,
                           'latest_attempt_stage':latest,
                           'latest_attempt_optimization':self.evaluator.opt_summary(latest)}
            reflection_failure = None
            try:
                proposal = self.agent.propose(state['active'],iteration,summary)
            except APITransportError:
                raise
            except Exception as exc:
                # Malformed/unsafe proposals consume this attempt, just like
                # candidate failures; preserve raw API evidence and retain state.
                reflection_failure = {'time':now(),'error_type':type(exc).__name__,
                                      'message':str(exc)[:5000]}
                immutable(report/'reflection_failure.json',reflection_failure)
                proposal = {'rationale':'Reflection failed; original API evidence retained',
                            'expected_improvement':'No candidate evaluated',
                            'skill':None,'memory_code':None}
            immutable(report/'reflection.json',proposal)
            decision = {'iteration':iteration,'previous':state['active'],'candidate':f'v{iteration:03}',
                        'accepted':False,'current_validation':state['validation'],'candidate_validation':None,
                        'feedback_stage':current_stage,
                        'rationale':proposal['rationale'],'expected_improvement':proposal['expected_improvement']}
            if reflection_failure is not None:
                decision['reason'] = 'Reflection failed; rollback without additional validation query'
                decision['failure'] = reflection_failure
            elif proposal['skill'] is None and proposal['memory_code'] is None:
                decision['reason'] = 'Agent chose no modification; no additional validation query'
            else:
                try:
                    candidate = self.agent.candidate(state['active'],iteration,proposal)
                    candidate_stage = tag+'_candidate'
                    fresh = self.agent.generate(candidate,self.seen,candidate_stage)
                    self.evaluator.evaluate(fresh,'opt',candidate_stage,self.held_out)
                    if self.config.get('opt_format_gate') and not opt_format_valid(self.evaluator.opt_summary(candidate_stage)):
                        decision['reason'] = 'Opt output contract failed; no validation query'
                        decision['skip_code'] = 'opt_format_failure'
                    else:
                        val = self.evaluator.evaluate(fresh,'val',candidate_stage,self.held_out)
                        decision['candidate_validation'] = val
                        decision['accepted'] = accepts(state['validation'],val,self.config['acceptance_min_delta'])
                        decision['reason'] = 'Validation improvement' if decision['accepted'] else 'Validation criterion not met; rollback'
                except APITransportError:
                    raise
                except Exception as exc:
                    # Failed attempts are immutable evidence and never activated.
                    failure = {'time':now(),'error_type':type(exc).__name__,'message':str(exc)[:5000]}
                    attempts = list((report/'failures').glob('*.json'))
                    immutable(report/'failures'/f'{len(attempts):03}.json',failure)
                    decision['reason'] = 'Candidate execution failed; rollback'
                    decision['failure'] = failure
            decision['time'] = now()
            immutable(decision_file,decision)
        # Selection scores remain in host records only; memory sees opt evidence.
        visible = {k:decision[k] for k in ('iteration','previous','candidate','feedback_stage',
                                         'rationale','expected_improvement')}
        if 'failure' in decision:
            visible['execution_failure_type'] = decision['failure']['error_type']
        immutable(self.fold/'evidence'/'attempts'/(tag+'.json'),visible)
        target = decision['candidate'] if decision['accepted'] else state['active']
        # Whether accepted or rejected, preserve the attempt in the retained memory.
        # Plugin failures here remain visible and do not corrupt existing memory files.
        try:
            opt_stage = tag+'_candidate' if (self.fold/'evidence/opt'/(tag+'_candidate')).exists() else state['feedback_stage']
            self.agent.remember(target,{'stage':tag,'attempt':visible,
                'optimization':self.evaluator.opt_summary(opt_stage)},tag+'_outcome')
            self.agent.memory(target).call('consolidate',{'iteration':iteration},tag+'_consolidate')
        except APITransportError:
            raise
        except Exception as exc:
            immutable(report/'memory_maintenance_failure.json',{'type':type(exc).__name__,'message':str(exc)[:4000]})
        result = dict(state)
        result['active'] = target
        if self.config.get('direct_rejected_opt_feedback'):
            stage = tag+'_candidate'
            if set(self.evaluator.opt_summary(stage)) == set(self.seen):
                result['latest_opt_stage'] = stage
        if decision['accepted']:
            result['validation'] = decision['candidate_validation']
            result['feedback_stage'] = tag+'_candidate'
        result['next_iteration'] = iteration+1
        result['history'] = state['history']+[decision]
        immutable(report/'report.md',f'# {tag}\n\nActive before: {decision["previous"]}; candidate: {decision["candidate"]}.\n\n'
            f'Generator-authored rationale (unverified claims): {decision["rationale"]}\n\n'
            f'Generator expectation (hypothesis): {decision["expected_improvement"]}\n\n'
            f'Decision: {"keep" if decision["accepted"] else "revert"}. {decision["reason"]}.\n\n'
            'The complete validation aggregates and failure records are in decision.json; '
            'generated skill and code diffs are under ../../diffs/. Raw opt evidence is retained.\n')
        return result

    def iteration_v2(self, state, iteration):
        """Only an evaluated modification completes a round; failures are attempts."""
        tag = f'iteration_{iteration:03}'
        report = self.fold/'rounds'/tag
        decision_file = report/'decision.json'
        if decision_file.exists():
            decision = read_json(decision_file)
        else:
            immutable(report/'plan.json',{'iteration':iteration,'active':state['active'],
                'criterion':'actual skill/memory edit, valid source opt outputs, then host-only val selection',
                'max_attempts':self.config.get('max_round_attempts',3)})
            decision = None
            feedback_stage = state.get('latest_opt_stage',state['feedback_stage'])
            for attempt in range(self.config.get('max_round_attempts',3)):
                attempt_tag = tag+f'_attempt_{attempt:03}'
                attempt_dir = report/'attempts'/f'{attempt:03}'
                failure_file = attempt_dir/'failure.json'
                if failure_file.exists():
                    previous = read_json(failure_file)
                    if previous.get('opt_stage'):
                        feedback_stage = previous['opt_stage']
                    continue
                summary = {'active_stage':state['feedback_stage'],
                           'active_optimization':self.evaluator.opt_summary(state['feedback_stage']),
                           'latest_attempt_stage':feedback_stage,
                           'latest_attempt_optimization':self.evaluator.opt_summary(feedback_stage)}
                failures = [read_json(p) for p in sorted((report/'attempts').glob('*/failure.json'))]
                # Execution errors and opt outcomes only, never selection scores.
                summary['execution_failures'] = [{k:r[k] for k in ('error_type','message','opt_stage') if k in r} for r in failures]
                candidate_stage = attempt_tag+'_candidate'
                try:
                    proposal = self.agent.propose(state['active'],iteration,summary,attempt=attempt)
                    immutable(attempt_dir/'proposal.json',proposal)
                    candidate = self.agent.candidate(state['active'],iteration,proposal,
                                                     name=f'v{iteration:03}_a{attempt:03}')
                    prompts = self.agent.generate(candidate,self.seen,candidate_stage)
                    self.evaluator.evaluate(prompts,'opt',candidate_stage,self.held_out)
                    feedback_stage = candidate_stage
                    if not opt_format_valid(self.evaluator.opt_summary(candidate_stage)):
                        raise ValueError('Source opt output contract failed; repair required before round can complete')
                    val = self.evaluator.evaluate(prompts,'val',candidate_stage,self.held_out)
                    decision = {'iteration':iteration,'attempt':attempt,'previous':state['active'],
                        'candidate':candidate,'current_validation':state['validation'],'candidate_validation':val,
                        'accepted':accepts(state['validation'],val,self.config['acceptance_min_delta']),
                        'feedback_stage':candidate_stage,'rationale':proposal['rationale'],
                        'expected_improvement':proposal['expected_improvement']}
                    decision['reason'] = 'Validation improvement' if decision['accepted'] else 'Evaluated modification; incumbent retained by validation'
                    immutable(decision_file,decision)
                    break
                except APITransportError:
                    # Retry exact pending request after infrastructure recovery.
                    raise
                except Exception as exc:
                    failure = {'time':now(),'error_type':type(exc).__name__,'message':str(exc)[:2000]}
                    if set(self.evaluator.opt_summary(candidate_stage)) == set(self.seen):
                        failure['opt_stage'] = candidate_stage
                    immutable(failure_file,failure)
            if decision is None:
                raise RuntimeError(f'{tag} exhausted repair attempts; paused without completing or counting this round. See {report}/attempts')
        visible = {k:decision[k] for k in ('iteration','attempt','previous','candidate','feedback_stage','rationale','expected_improvement')}
        immutable(self.fold/'evidence/attempts'/(tag+'.json'),visible)
        target = decision['candidate'] if decision['accepted'] else state['active']
        try:
            self.agent.remember(target,{'attempt':visible,
                'optimization':self.evaluator.opt_summary(decision['feedback_stage'])},tag+'_outcome')
            self.agent.memory(target).call('consolidate',{'iteration':iteration},tag+'_consolidate')
        except APITransportError:
            raise
        except Exception as exc:
            immutable(report/'memory_maintenance_failure.json',{'type':type(exc).__name__,'message':str(exc)[:2000]})
        result = dict(state,active=target,next_iteration=iteration+1,
                      latest_opt_stage=decision['feedback_stage'],history=state['history']+[decision])
        if decision['accepted']:
            result.update(validation=decision['candidate_validation'],feedback_stage=decision['feedback_stage'])
        if iteration in self.config.get('checkpoint_iterations',[]):
            directory = self.fold/'checkpoints'/f'round_{iteration:03}'
            snapshot(self.fold/'versions'/target,directory/'agent')
            immutable(directory/'state.json',result)
        immutable(report/'report.md',f'# {tag}\n\nCompleted evaluated modification at attempt {decision["attempt"]}. '
                  f'Accepted: {decision["accepted"]}. {decision["reason"]}.\n'
                  'Failed attempts are separate records and do not count as completed evolution rounds.\n')
        return result

    def _freeze_prompts(self,state):
        if self.config.get('evaluate_initial_agent'):
            if state['validation'] is None or state['feedback_stage'] == 'baseline':
                raise RuntimeError('Cannot freeze a writer that has never generated an evaluated prompt')
            if not opt_format_valid(self.evaluator.opt_summary(state['feedback_stage'])):
                raise RuntimeError('Cannot freeze an agent with invalid source opt outputs')
        frozen = self.fold/'frozen_agent'
        if not frozen.exists():
            snapshot(self.fold/'versions'/state['active'],frozen)
        marker = self.fold/'frozen.json'
        if not marker.exists():
            immutable(marker,{'time':now(),'version':state['active'],
                'skill_hash':digest((frozen/'skill.md').read_bytes()),
                'memory_code_hash':digest((frozen/'memory.py').read_bytes()),
                'memory_state_hash':digest(read_json(frozen/'memory_state.json'))})
        # The initial control stays the SAME project General Prompt, including on
        # held-out data. Final-state prompts all have two mandatory components.
        initial_prompts = self.agent.baseline_prompts([self.held_out],'test_initial_shared')
        final_prompts = self.agent.generate(state['active'],[self.held_out],'test_final_regenerated',frozen)
        return initial_prompts,final_prompts

    def freeze_prompts(self):
        with fold_lock(self.fold):
            self.prepare()
            state=read_json(self.fold/'state.json')
            if state['status']!='evolution_complete':
                raise RuntimeError('Complete all rounds before freezing')
            return self._freeze_prompts(state)

    def finalize(self):
        with fold_lock(self.fold):
            self.prepare()
            state = read_json(self.fold/'state.json')
            if state['status'] != 'evolution_complete':
                raise RuntimeError('Exhaust the configured iteration budget before final test')
            final_file = self.fold/'final_results.json'
            if final_file.exists():
                return read_json(final_file)
            initial_prompts,final_prompts = self._freeze_prompts(state)
            initial = self.evaluator.evaluate(initial_prompts,'test','test_initial_shared',self.held_out)
            final = self.evaluator.evaluate(final_prompts,'test','test_final_regenerated',self.held_out)
            def arm(metrics):
                scores = metrics['accuracy_by_domain']
                return {'seen_accuracy':None,
                        'held_out_accuracy':scores[self.held_out],'mean_accuracy':metrics['mean_accuracy'],
                        'accuracy_by_domain':scores}
            result = {'held_out':self.held_out,'initial':arm(initial),'final':arm(final)}
            result['improvement'] = {k:result['final'][k]-result['initial'][k] if result['final'][k] is not None else None
                                     for k in ('seen_accuracy','held_out_accuracy','mean_accuracy')}
            immutable(final_file,result)
            self.export()
            return result

    def export(self):
        state_file = self.fold/'state.json'
        state = read_json(state_file) if state_file.exists() else {}
        calls = []
        for p in (self.fold/'generator_api').rglob('attempt_*.json'):
            calls.append(read_json(p))
        api_roots = [(self.fold/'generator_api',self.config['generator'])]
        if self.config['solver'].get('backend','api') == 'api':
            api_roots.append((self.fold/'private'/'solver',self.config['solver']))
            for p in (self.fold/'private'/'solver').rglob('attempt_*.json'):
                calls.append(read_json(p))
        tokens_in,tokens_out,successful = 0,0,0
        costs = []
        request_times = []
        for root,cfg in api_roots:
            for p in root.rglob('response.json'):
                response = read_json(p)['response'];successful += 1
                usage = response.get('usage',{})
                ti,to = usage.get('prompt_tokens',0),usage.get('completion_tokens',0)
                tokens_in += ti;tokens_out += to
                ip,op = cfg.get('input_price_per_million'),cfg.get('output_price_per_million')
                costs.append(None if ip is None or op is None else (ti*ip+to*op)/1e6)
            request_times += [read_json(p)['time'] for p in root.rglob('request.json')]
        local_files = list((self.fold/'private'/'solver').glob('**/response.json')) if self.config['solver'].get('backend') == 'transformers' else []
        validation_usage = [read_json(p) for p in (self.fold/'private/solver_usage').rglob('*.json')]
        transient_invocations = sum(r.get('sample_invocations',0) for r in validation_usage)
        from datetime import datetime
        started = self.fold/'started.json'
        if started.exists():
            request_times.append(read_json(started)['time'])
        runtime = None if not request_times else (datetime.fromisoformat(now())-min(map(datetime.fromisoformat,request_times))).total_seconds()
        export = {'held_out':self.held_out,'state':state,'api_attempts':len(calls),
            'api_successful_calls':successful,
            'generator_and_api_solver_prompt_tokens':tokens_in,'generator_and_api_solver_completion_tokens':tokens_out,
            'api_cost_usd':sum(costs) if costs and all(c is not None for c in costs) else None,
            'pricing_note':'Unknown when prices are not configured; local GPU compute cost is not priced.',
            'llama_sample_invocations':len(local_files)+transient_invocations,
            'validation_queries':len(list((self.fold/'private'/'validation_queries').glob('*.json'))),
            'wall_runtime_seconds':runtime}
        if (self.fold/'protocol.json').exists():
            export['protocol'] = read_json(self.fold/'protocol.json')
            # Initialization is paid exactly once project-wide, not charged per fold.
            shared = GeneralPromptStore().load()[1]
            export['shared_general_initialization'] = {
                'prompt_sha256':shared['prompt_sha256'],'model':shared['model'],
                'usage':shared['usage'],'accounting_scope':'one project-wide API call; excluded from per-fold totals'}
        if (self.fold/'final_results.json').exists():
            export['final_results'] = read_json(self.fold/'final_results.json')
        atomic_json(self.fold/'export.json',export)
        lines = ['# Experiment results','',f'Held out: {self.held_out}. Status: {state.get("status","initialization")}.',
                 '',f'API tokens: input {tokens_in}, output {tokens_out}. Cost: {export["api_cost_usd"]} USD (null = unknown).',
                 '',f'Local Llama sample invocations: {len(local_files)+transient_invocations}; validation queries: {export["validation_queries"]}.','',
                 '| Iteration | Active before | Candidate ID (may not exist) | Mean val | Accepted | Reason |',
                 '|---|---|---|---:|---|---|' ]
        for h in state.get('history',[]):
            m = h.get('candidate_validation')
            lines.append(f'| {h["iteration"]} | {h["previous"]} | {h["candidate"]} | {m["mean_accuracy"] if m else "not queried (see reason)"} | {h["accepted"]} | {h.get("reason", "unspecified")} |')
        if 'final_results' in export:
            lines += ['', '```json',encode(export['final_results']),'```']
        # Summary is a replaceable view; immutable evidence and reports are separate.
        (self.fold/'RESULTS.md').write_text('\n'.join(lines)+'\n')
        return export
