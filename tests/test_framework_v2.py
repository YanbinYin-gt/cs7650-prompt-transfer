"""Synthetic regression checks; no external API, GPU, or real data access."""
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

from test_prompt_protocol import ProjectFixture, FixtureData, MEMORY_CODE, complete
from prompt_evolver.agent import Agent
from prompt_evolver.api import APIClient, APITransportError
from prompt_evolver.controller import Experiment
from prompt_evolver.evaluate import parse_label
from prompt_evolver.prompts import OUTPUT_CONTRACT
from prompt_evolver.storage import read_json


class V2Tests(ProjectFixture):
    def setup_run(self, initial_bad=False, first_bad=False, repair=False):
        self.initialized()
        self.calls=[];self.requests=[]
        def api(client,messages,call_id,private=False,**kw):
            self.calls.append((call_id,messages))
            if call_id=='init_skill':return '# Unit skill'
            if call_id=='init_memory':return json.dumps({'design':'unit','code':MEMORY_CODE})
            if call_id.endswith('encode_experience'):return '{"operations":[]}'
            if '/reflect_' in call_id:
                if repair and '_repair_' not in call_id:return '{"wrong":"schema"}'
                return json.dumps({'action':'propose','rationale':'unit', 'expected_improvement':'unit',
                                   'skill':'# Unit revised' if ('001/' in call_id or repair) else None,'memory_code':None})
            return complete(call_id.rsplit('/',1)[-1])
        owner=self
        class Solver:
            def infer_many(self,items):
                owner.requests.extend(items)
                result=[]
                for messages,call_id,_ in items:
                    label=messages[-1]['content'].split()[-1]
                    if (initial_bad and call_id.startswith('initial_agent/')) or (first_bad and call_id.startswith('iteration_001_candidate/')):
                        label='Label: '+label
                    result.append(label)
                return result
        c=self.config(self.project/'v2',iterations=2)
        c.update(protected_output=True,evaluate_initial_agent=True,opt_format_gate=True,
                 direct_rejected_opt_feedback=True,reflection_repair_attempts=2,reflection_schema=2)
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(APIClient,'call',new=api))
        stack.enter_context(patch('prompt_evolver.controller.Dataset',FixtureData))
        stack.enter_context(patch('prompt_evolver.controller.make_solver',return_value=Solver()))
        return Experiment(c)

    def test_invalid_candidate_skips_val_and_rejected_opt_is_direct_feedback(self):
        e=self.setup_run(first_bad=True);state=e.run()
        self.assertEqual(state['active'],'v000')
        self.assertEqual(state['feedback_stage'],'initial_agent')
        self.assertEqual(state['latest_opt_stage'],'iteration_001_candidate')
        self.assertEqual(state['history'][0]['skip_code'],'opt_format_failure')
        self.assertIsNone(state['history'][0]['candidate_validation'])
        self.assertEqual(len(list((e.fold/'private/validation_queries').glob('*.json'))),1)
        msg=next(m for cid,m in self.calls if cid=='iteration_002/reflect_00')[1]['content']
        self.assertIn('latest_attempt_optimization',msg)
        self.assertIn('Label: ',msg)
        self.assertIn('invalid_outputs',msg)
        self.assertIn('initial_agent',msg)
        self.assertFalse(any('/val/' in cid and cid.startswith('iteration_001') for _,cid,_ in self.requests))
        self.assertNotIn('FIXTURE_VAL_',json.dumps(self.calls))
        self.assertNotIn('candidate_validation',json.dumps(self.calls))
        self.assertTrue(all(m[0]['content'].startswith(OUTPUT_CONTRACT) and m[0]['content'].endswith(OUTPUT_CONTRACT) for m,_,_ in self.requests))
        self.assertIsNone(parse_label('Label: positive'))
        e.freeze_prompts()  # Evaluated, valid initial writer may be retained after rejection.
        counts=(len(self.calls),len(self.requests));e.run()
        self.assertEqual(counts,(len(self.calls),len(self.requests)))

    def test_invalid_initial_writer_can_learn_from_opt_then_validate(self):
        e=self.setup_run(initial_bad=True);state=e.run()
        self.assertIsNone(state['baseline_validation'])
        self.assertEqual(state['active'],'v001')
        self.assertTrue(state['history'][0]['accepted'])
        self.assertFalse(any('/val/' in cid and cid.startswith('initial_agent') for _,cid,_ in self.requests))
        e.freeze_prompts()

    def test_invalid_initial_and_candidates_cannot_freeze(self):
        e=self.setup_run(initial_bad=True,first_bad=True);state=e.run()
        self.assertIsNone(state['validation'])
        with self.assertRaisesRegex(RuntimeError,'never generated an evaluated'):
            e.freeze_prompts()
        self.assertFalse((e.fold/'frozen.json').exists())
        self.assertFalse(any('/test/' in cid for _,cid,_ in self.requests))

    def test_schema_repair_does_not_consume_extra_evolution_round(self):
        e=self.setup_run(repair=True);state=e.run()
        self.assertEqual(len(state['history']),2)
        self.assertTrue(all('failure' not in h for h in state['history']))
        self.assertTrue(any('_repair_01' in cid for cid,_ in self.calls))
        self.assertTrue((e.fold/'tool_activity/iteration_001/00_repair_00.json').exists())
        table=(e.fold/'RESULTS.md').read_text()
        self.assertIn('Reason',table)

    def test_completion_failure_preserves_round_and_records_finish_reason(self):
        response={'choices':[{'message':{'content':'partial'},'finish_reason':'length'}],
                  'usage':{'prompt_tokens':7,'completion_tokens':10}}
        with tempfile.TemporaryDirectory() as root,patch.dict('os.environ',{'UNIT_KEY':'unit'}),patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())):
            client=APIClient(dict(self.cfg,retries=0),root,'unit')
            with self.assertRaises(APITransportError):client.call([{'role':'user','content':'unit'}],'reflect')
            record=read_json(Path(root)/'reflect/attempt_000.json')
            self.assertEqual(record['completion_error'],'truncated_completion')
            self.assertEqual(record['finish_reason'],'length')
            self.assertEqual(record['usage']['completion_tokens'],10)
            self.assertFalse((Path(root)/'reflect/response.json').exists())

    def test_counted_round_retries_invalid_opt_then_completes_and_snapshots(self):
        e=self.setup_run();e.config.update(complete_rounds_only=True,require_modification=True,
            max_round_attempts=3,checkpoint_iterations=[1],iterations=1,max_validation_queries=2)
        original=e.agent.api.call
        def api(messages,cid,**kw):
            if '/reflect_' in cid:
                return json.dumps({'action':'propose','rationale':'unit opt feedback','expected_improvement':'unit',
                                   'skill':'# revised '+cid,'memory_code':None})
            return original(messages,cid,**kw)
        infer=e.solver.infer_many
        def inference(items):
            rows=infer(items)
            return ['Label: '+r if cid.startswith('iteration_001_attempt_000') else r for r,(_,cid,_) in zip(rows,items)]
        with patch.object(e.agent.api,'call',side_effect=api),patch.object(e.solver,'infer_many',side_effect=inference):
            state=e.run()
        self.assertEqual(len(state['history']),1)
        self.assertEqual(state['history'][0]['attempt'],1)
        self.assertIsNotNone(state['history'][0]['candidate_validation'])
        self.assertTrue((e.fold/'rounds/iteration_001/attempts/000/failure.json').exists())
        self.assertTrue((e.fold/'checkpoints/round_001/agent/skill.md').exists())
        self.assertEqual(len(list((e.fold/'private/validation_queries').glob('*.json'))),2)
        self.assertNotIn('not queried',(e.fold/'RESULTS.md').read_text())
        count=len(self.requests);e.run();self.assertEqual(len(self.requests),count)

    def test_private_deployment_prompts_are_not_in_learning_evidence_or_memory(self):
        e=self.setup_run();state=e.run()
        from prompt_evolver.storage import immutable,snapshot
        frozen=e.fold/'frozen_agent';snapshot(e.fold/'versions'/state['active'],frozen)
        immutable(e.fold/'frozen.json',{'fixture':True})
        e.agent.config['private_target_prompts']=True
        before=(frozen/'memory_state.json').read_bytes()
        e.agent.generate(state['active'],['books'],'checkpoint_005',frozen,frozen_evidence=e.agent.evidence)
        self.assertTrue((e.fold/'private/deployment/prompts/checkpoint_005/books.md').exists())
        self.assertFalse((e.fold/'prompts/checkpoint_005').exists())
        self.assertEqual((frozen/'memory_state.json').read_bytes(),before)
        self.assertFalse(any('checkpoint_005' in str(p) for p in e.agent.evidence.rglob('*')))

    def test_conflicting_label_template_is_rejected_before_execution(self):
        from prompt_evolver.prompts import validate_output_contract
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            validate_output_contract('Return `Label: <positive|neutral|negative>`')
        validate_output_contract('Return exactly positive, neutral, or negative.')

    def test_checkpoint_deployment_waits_for_all_folds_and_runs_after_learning(self):
        import importlib.util
        from prompt_evolver.data import DOMAINS
        spec=importlib.util.spec_from_file_location('checkpoint_study',Path(__file__).resolve().parents[1]/'scripts/checkpoint_study.py')
        study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
        exp=self.setup_run()
        config=dict(exp.config,complete_rounds_only=True,require_modification=True,
                    max_round_attempts=2,checkpoint_iterations=[1,2],private_target_prompts=True,
                    test_gate=str(self.project/'v2/gate.json'))
        def api(client,messages,cid,private=False,**kw):
            self.calls.append((cid,messages))
            if cid=='init_skill':return '# unit skill'
            if cid=='init_memory':return json.dumps({'code':MEMORY_CODE,'design':'unit'})
            if cid.endswith('encode_experience'):return '{"operations":[]}'
            if '/reflect_' in cid:return json.dumps({'action':'propose','rationale':'unit','expected_improvement':'unit',
                                                     'skill':'# revised '+cid,'memory_code':None})
            return complete(cid.rsplit('/',1)[-1])
        with patch.object(APIClient,'call',new=api):
            Experiment(config,DOMAINS[0]).run()
            with self.assertRaises((RuntimeError,FileNotFoundError)):study.freeze(config)
            self.assertFalse(any('checkpoint_' in cid for cid,_ in self.calls))
            for domain in DOMAINS[1:]:Experiment(config,domain).run()
            count_before=len(self.calls)
            study.freeze(config)
            manifest=read_json(config['test_gate'])
            self.assertTrue(manifest['all_training_complete'])
            self.assertFalse(manifest['target_prompts_visible_to_learner'])
            self.assertTrue(all('checkpoint_' in cid for cid,_ in self.calls[count_before:]))
            study.test(config,DOMAINS[0])
            count=len(self.calls);study.test(config,DOMAINS[0]);self.assertEqual(len(self.calls),count)
            with patch('prompt_evolver.evaluate.solver_instruction',return_value='tampered interface'):
                with self.assertRaisesRegex(ValueError,'Protected solver instruction'):
                    study.test(config,DOMAINS[0])

    def test_undefined_initial_memory_helper_is_repaired_before_publication(self):
        e=self.setup_run();e.config['complete_rounds_only']=True
        original=e.agent.api.call
        broken='def handle(request, fs):\n    return undefined_helper()\n'
        def api(messages,cid,**kw):
            if cid=='init_memory':return json.dumps({'code':broken,'design':'broken fixture'})
            if cid=='init_memory_repair_001':return json.dumps({'code':MEMORY_CODE,'design':'repaired fixture'})
            return original(messages,cid,**kw)
        with patch.object(e.agent.api,'call',side_effect=api):e.initialize()
        self.assertTrue((e.fold/'initialization_attempts/000/failure.json').exists())
        self.assertEqual((e.fold/'versions/v000/memory.py').read_text(),MEMORY_CODE)
        self.assertTrue((e.fold/'initial_snapshot/memory_state.json').exists())

    def test_checkpoint_five_cannot_retrieve_round_six_evidence(self):
        from prompt_evolver.checkpointing import checkpoint_evidence
        source=self.project/'evidence';target=self.project/'cutoff'
        for path,text in [('opt/iteration_005_attempt_000_candidate/books.jsonl','past'),
                          ('opt/iteration_006_attempt_000_candidate/books.jsonl','FUTURE'),
                          ('attempts/iteration_006.json','FUTURE'),('opt/initial_agent/books.jsonl','initial')]:
            p=source/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
        hashes=checkpoint_evidence(source,target,5)
        self.assertEqual(len(hashes),2)
        self.assertNotIn('FUTURE',''.join(p.read_text() for p in target.rglob('*') if p.is_file()))

    def test_excess_memory_operations_are_repaired_and_committed_once(self):
        e=self.setup_run();e.config['complete_rounds_only']=True;e.initialize()
        ops={'operations':[{'operation':'store','payload':{'stage':'unit','lesson':'unit'}}]*25}
        fixed={'operations':[{'operation':'store','payload':{'stage':'unit','lesson':'unit'}}]}
        with patch.object(e.agent.api,'call',side_effect=[json.dumps(ops),json.dumps(fixed)]):
            e.agent.remember('v000',{'optimization':{}},'unit_memory')
        commit=read_json(e.fold/'memory_encodings/unit_memory/commit.json')
        self.assertEqual(len(commit['encoding']['operations']),1)
        self.assertEqual(read_json(e.fold/'versions/v000/memory_state.json'),commit['files'])
        self.assertTrue((e.fold/'memory_encodings/unit_memory/attempt_000/failure.json').exists())

    def test_partial_failed_memory_sequence_never_mutates_live_state(self):
        from prompt_evolver.memory import Memory
        e=self.setup_run();e.config['complete_rounds_only']=True;e.initialize()
        live=e.fold/'versions/v000/memory_state.json';before=live.read_bytes()
        first={'operations':[{'operation':'store','payload':{'stage':'first'}},
                             {'operation':'store','payload':{'bad':True}}]}
        actual_call=Memory.call
        def call(memory,operation,payload,call_id):
            if payload.get('bad'):
                self.assertEqual(live.read_bytes(),before)
                raise ValueError('second operation fails')
            return actual_call(memory,operation,payload,call_id)
        with patch.object(e.agent.api,'call',side_effect=[json.dumps(first),'{"operations":[]}']),patch.object(Memory,'call',new=call):
            e.agent.remember('v000',{},'transaction_test')
        self.assertEqual(live.read_bytes(),before)
        work=e.fold/'memory_encodings/transaction_test/attempt_000/state/memory_state.json'
        self.assertNotEqual(work.read_bytes(),before)
