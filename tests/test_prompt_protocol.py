"""Protocol regression tests. All model/solver fixtures below are synthetic, not experiments."""
import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from prompt_evolver.agent import Agent
from prompt_evolver.api import APIClient
from prompt_evolver.controller import Experiment
from prompt_evolver.data import DOMAINS
from prompt_evolver.initialization import GeneralPromptStore, InitializationRequired
from prompt_evolver.prompts import validate_complete_prompt, validate_initial_general
from prompt_evolver.storage import digest, read_json

GENERAL = '## General Part\nSynthetic unit fixture: classify sentiment and return one lowercase label.'


def complete(domain):
    return f'## General Part\nSynthetic reusable rules chosen independently for {domain}.\n\n## Dataset-Specific Part\nSynthetic tailored guidance for {domain}.'


class PromptContractTests(unittest.TestCase):
    def test_different_general_parts_are_allowed(self):
        self.assertNotEqual(validate_complete_prompt(complete('books'))['general'],
                            validate_complete_prompt(complete('movies'))['general'])

    def test_missing_empty_duplicate_and_extra_parts_are_rejected(self):
        invalid = [GENERAL,
            '## General Part\n\n## Dataset-Specific Part\nTailored rules.',
            GENERAL+'\n## Dataset-Specific Part\n',
            GENERAL+'\n## Dataset-Specific Part\n<!-- empty -->\n### Empty heading',
            GENERAL+'\n## Dataset-Specific Part\n```json\n```',
            complete('books')+'\n## Dataset-Specific Part\nDuplicate.',
            complete('books')+'\n## Extra\nThird component.',
            'Preamble\n'+complete('books'),
            'General Part and Dataset-Specific Part appear only as text.',
            '```markdown\n'+complete('books')+'\n```',
            '## Dataset-Specific Part\nDomain\n## General Part\nGeneral']
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_complete_prompt(text)

    def test_arbitrary_internal_subsections_are_allowed(self):
        validate_complete_prompt('## General Part\n### Decision rules\nRules.\n'
                                 '## Dataset-Specific Part\n### Domain cues\nTailored rules.')

    def test_initial_general_is_domain_agnostic_and_general_only(self):
        validate_initial_general(GENERAL)
        for text in ('', '## General Part\n', complete('books')):
            with self.assertRaises(ValueError):
                validate_initial_general(text)


class ProjectFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = Path(self.temp.name)
        self.root_patch = patch('prompt_evolver.initialization.PROJECT_ROOT',self.project)
        self.root_patch.start()
        self.cfg = {'base_url':'https://fixture.invalid/v1','model':'synthetic-unit-model',
                    'api_key_env':'UNIT_KEY','temperature':0,'max_tokens':256,'retries':3}
        self.env_patch = patch.dict('os.environ',{'UNIT_KEY':'synthetic-unit-key'})
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop();self.root_patch.stop();self.temp.cleanup()

    def initialized(self):
        raw = {'model':'synthetic-unit-model','choices':[{'message':{'content':GENERAL},'finish_reason':'stop'}],
               'usage':{'prompt_tokens':10,'completion_tokens':10}}
        with patch('urllib.request.urlopen',side_effect=lambda *a,**k:io.BytesIO(json.dumps(raw).encode())) as http:
            GeneralPromptStore().initialize(self.cfg)
            self.assertEqual(http.call_count,1)
        return GeneralPromptStore()

    def config(self,run_dir,iterations=1):
        return {'run_dir':str(run_dir),'data_dir':'synthetic-unit-data','held_out':'books',
                'seed':0,'target_opt_examples':0,'iterations':iterations,'max_validation_queries':iterations+1,
                'acceptance_min_delta':0,'generator':self.cfg,'solver':{'backend':'fixture'}}


class SingletonTests(ProjectFixture):
    def test_load_missing_fails_without_calling_api(self):
        with patch.object(APIClient,'call',side_effect=AssertionError('must not call')):
            with self.assertRaises(InitializationRequired):
                GeneralPromptStore().load()

    def test_explicit_initializer_is_idempotent_across_models_seeds_and_cwd(self):
        store = self.initialized();before=store.path.read_bytes()
        with patch.object(APIClient,'call',side_effect=AssertionError('must not regenerate')):
            store.initialize(dict(self.cfg,model='other-model'))
            for seed in (0,42):
                for domain in DOMAINS:
                    agent = Agent(self.project/f'run-{seed}'/domain,{'generator':self.cfg,'seed':seed})
                    with patch.object(agent.api,'call',side_effect=AssertionError('baseline is API-free')):
                        prompts=agent.baseline_prompts([d for d in DOMAINS if d!=domain])
                        self.assertEqual(set(prompts.values()),{GENERAL})
            self.assertEqual(store.path.read_bytes(),before)
        self.assertEqual(len(list(self.project.rglob('general_prompt_v0.md'))),1)

    def test_missing_artifact_requires_explicit_recovery_and_no_second_call(self):
        store=self.initialized();original=store.path.read_bytes();store.path.unlink()
        with patch.object(APIClient,'call',side_effect=AssertionError('no replacement call')):
            with self.assertRaises(InitializationRequired):store.load()
            store.initialize(self.cfg)
        self.assertEqual(store.path.read_bytes(),original)

    def test_tamper_is_rejected_without_overwriting(self):
        store=self.initialized();store.path.chmod(0o600);store.path.write_text(GENERAL+' tampered')
        with patch.object(APIClient,'call',side_effect=AssertionError('no replacement')):
            with self.assertRaises(InitializationRequired):store.load()
            with self.assertRaises(InitializationRequired):store.initialize(self.cfg)
        self.assertTrue(store.path.read_text().endswith('tampered'))

    def test_failed_initial_call_is_not_retried_or_replaced(self):
        with patch('urllib.request.urlopen',side_effect=TimeoutError('synthetic timeout')) as http:
            with self.assertRaises(RuntimeError):GeneralPromptStore().initialize(self.cfg)
            with self.assertRaises(InitializationRequired):GeneralPromptStore().initialize(self.cfg)
            self.assertEqual(http.call_count,1)

    def test_concurrent_initializers_cannot_make_two_calls(self):
        entered,release=threading.Event(),threading.Event()
        def delayed(*args,**kwargs):
            entered.set();release.wait(5)
            return io.BytesIO(json.dumps({'model':'synthetic-unit-model','choices':[
                {'message':{'content':GENERAL},'finish_reason':'stop'}]}).encode())
        with patch('urllib.request.urlopen',side_effect=delayed) as http, ThreadPoolExecutor(2) as pool:
            pending=pool.submit(GeneralPromptStore().initialize,self.cfg)
            self.assertTrue(entered.wait(5))
            try:
                with self.assertRaisesRegex(RuntimeError,'already in progress'):
                    GeneralPromptStore().initialize(self.cfg)
            finally:release.set()
            pending.result(timeout=5)
            self.assertEqual(http.call_count,1)

    def test_cached_invalid_domain_prompt_is_rejected_without_api(self):
        self.initialized()
        agent=Agent(self.project/'run',{'generator':self.cfg,'seed':0})
        state=agent.fold/'versions/v001';state.mkdir(parents=True)
        (state/'skill.md').write_text('# Synthetic unit skill')
        path=agent.fold/'prompts/iteration_001_candidate/books.md';path.parent.mkdir(parents=True)
        path.write_text(GENERAL)
        with patch.object(agent.api,'call',side_effect=AssertionError('cached format must be checked')):
            with self.assertRaises(ValueError):agent.generate('v001',['books'],'iteration_001_candidate')

    def test_old_run_is_refused_without_changing_its_files(self):
        self.initialized();fold=self.project/'old/fold_books';fold.mkdir(parents=True)
        p=fold/'config.json';p.write_text('{}');before=p.read_bytes()
        config=self.config(self.project/'old')
        with patch('prompt_evolver.controller.make_solver',return_value=FixtureSolver()):
            with self.assertRaisesRegex(RuntimeError,'legacy experiment'):Experiment(config).prepare()
        self.assertEqual(p.read_bytes(),before)
        self.assertFalse((fold/'protocol.json').exists())

MEMORY_CODE = '''import json
VERSION = 1
def handle(request, fs):
    path = "memory/unit-state.json"
    state = json.loads(fs.read_text(path)) if fs.exists(path) else {}
    operation = request["operation"]
    if operation == "store":
        state[request["payload"].get("stage", "unknown")] = request["payload"]
    if operation == "consolidate":
        state["consolidated"] = True
    fs.write_text(path, json.dumps(state))
    return {"ok": True, "state": state, "version": VERSION}
'''


class FixtureData:
    def __init__(self,*a):pass
    def fingerprints(self):return {'unit-fixture':'synthetic'}
    def audit(self):return {'unit_fixture_only':True}
    def load(self,domain,split):
        return [{'id':f'{domain}-{split}-{i}','text':f'FIXTURE_{split.upper()}_{domain} {label}',
                 'label':label,'group_id':f'{domain}-{split}-{i}'} for i,label in enumerate(('positive','negative'))]


class FixtureSolver:
    def __init__(self):self.calls=[]
    def infer_many(self,items):
        self.calls.extend(items)
        # Synthetic fixture behavior drives acceptance and rejection branches only.
        return [messages[-1]['content'].split()[-1] if 'Dataset-Specific Part' in messages[0]['content']
                and 'iteration_002' not in call_id else 'positive' for messages,call_id,private in items]


class ControllerProtocolTests(ProjectFixture):
    def test_two_iterations_accept_reject_resume_freeze_and_new_fold(self):
        store=self.initialized();initial_bytes=store.path.read_bytes()
        calls=[];solver=FixtureSolver()
        def synthetic_api(client,messages,call_id,private=False,**kw):
            calls.append((call_id,messages))
            if call_id=='init_skill':return '# Synthetic unit writing skill'
            if call_id=='init_memory':return json.dumps({'design':'synthetic fixture only','code':MEMORY_CODE})
            if call_id.endswith('encode_experience'):
                return json.dumps({'operations':[{'operation':'store','payload':{'stage':call_id,'lesson':'unit fixture'}}]})
            if '/reflect_' in call_id:
                return json.dumps({'action':'propose','rationale':'synthetic fixture evidence',
                    'expected_improvement':'unit test only','skill':'# Synthetic revised skill '+call_id,
                    'memory_code':MEMORY_CODE.replace('VERSION = 1','VERSION = 2')})
            return complete(call_id.rsplit('/',1)[-1])
        config=self.config(self.project/'new',iterations=2)
        with patch.object(APIClient,'call',new=synthetic_api), \
             patch('prompt_evolver.controller.Dataset',FixtureData), \
             patch('prompt_evolver.controller.make_solver',return_value=solver):
            exp=Experiment(config);state=exp.run()
            self.assertEqual(state['active'],'v001')
            self.assertEqual([d['accepted'] for d in state['history']],[True,False])
            self.assertEqual(state['history'][0]['feedback_stage'],'baseline')
            self.assertEqual(state['history'][1]['feedback_stage'],'iteration_001_candidate')
            self.assertEqual(state['feedback_stage'],'iteration_001_candidate')
            self.assertFalse(any('current' in call_id for call_id,msg in calls))
            baseline=[x for x in solver.calls if x[1].startswith('baseline/')]
            self.assertTrue(baseline);self.assertEqual({x[0][0]['content'] for x in baseline},{GENERAL})
            self.assertEqual(len(list((exp.fold/'private/validation_queries').glob('*.json'))),3)
            for path in (exp.fold/'prompts').glob('iteration*/*.md'):
                validate_complete_prompt(path.read_text())
            active_code=(exp.fold/'versions/v001/memory.py').read_bytes()
            counts=(len(calls),len(solver.calls));exp.run()
            self.assertEqual((len(calls),len(solver.calls)),counts)
            result=exp.finalize()
            self.assertTrue((exp.fold/'frozen.json').exists())
            for path in (exp.fold/'prompts/test_final_regenerated').glob('*.md'):
                validate_complete_prompt(path.read_text())
            initial_test=[x for x in solver.calls if x[1].startswith('test_initial_shared/')]
            self.assertEqual({x[0][0]['content'] for x in initial_test},{GENERAL})
            self.assertTrue(all('/test/books/' in x[1] for x in initial_test))
            self.assertEqual(set(result['final']['accuracy_by_domain']),{'books'})
            self.assertFalse(any('books' in x[1] for x in baseline))
            self.assertEqual((exp.fold/'versions/v001/memory.py').read_bytes(),active_code)
            counts=(len(calls),len(solver.calls));exp.finalize()
            self.assertEqual((len(calls),len(solver.calls)),counts)
            config2=self.config(self.project/'other-seed');config2['seed']=42
            exp2=Experiment(config2,'movies');self.assertEqual(set(exp2.initialize().values()),{GENERAL})
            self.assertEqual(sum(call_id=='init_skill' for call_id,msg in calls),2)
            self.assertEqual(sum(call_id=='init_memory' for call_id,msg in calls),2)
            self.assertFalse(any('init_general' in call_id for call_id,msg in calls))
        self.assertEqual(store.path.read_bytes(),initial_bytes)
        self.assertEqual(len(list(self.project.rglob('general_prompt_v0.md'))),1)
        messages=json.dumps(calls)
        self.assertNotIn('FIXTURE_VAL_',messages)
        self.assertNotIn('\"current_validation\"',messages)
        self.assertNotIn('\"candidate_validation\"',messages)
        for artifact in exp.fold.rglob('*'):
            if artifact.is_file():
                self.assertNotIn('FIXTURE_VAL_',artifact.read_text())
        visible=''.join(p.read_text() for p in (exp.fold/'evidence').rglob('*') if p.is_file())
        self.assertNotIn('current_validation',visible)
        self.assertNotIn('candidate_validation',visible)
        self.assertNotIn('accuracy_by_domain',visible)
        self.assertNotIn('FIXTURE_TEST_',messages)
        self.assertIn('FIXTURE_OPT_',messages)

    def test_reflection_schema_does_not_repeat_initialization_schema(self):
        self.initialized();solver=FixtureSolver();messages_by_id={}
        def synthetic_api(client,messages,call_id,private=False,**kw):
            messages_by_id[call_id]=messages
            if call_id=='init_skill':return '# Synthetic initial skill'
            if call_id=='init_memory':return json.dumps({'code':MEMORY_CODE,'design':'unit'})
            if call_id.endswith('encode_experience'):return '{"operations":[]}'
            if '/reflect_' in call_id:return json.dumps({'action':'propose','rationale':'unit',
                'expected_improvement':'unit','skill':None,'memory_code':None})
            raise AssertionError('No candidate expected')
        config=self.config(self.project/'schema');config['reflection_schema']=2
        with patch.object(APIClient,'call',new=synthetic_api), \
             patch('prompt_evolver.controller.Dataset',FixtureData), \
             patch('prompt_evolver.controller.make_solver',return_value=solver):
            Experiment(config).run()
        self.assertIn('Return JSON {"design":',messages_by_id['init_memory'][1]['content'])
        reflection=messages_by_id['iteration_001/reflect_00'][1]['content']
        self.assertNotIn('Return JSON {"design":',reflection)
        self.assertIn('"action":"propose"',reflection)
        self.assertIn('handle(request: dict, fs)',reflection)

    def test_transport_failure_does_not_consume_a_round(self):
        from prompt_evolver.api import APITransportError
        self.initialized();solver=FixtureSolver()
        def synthetic_api(client,messages,call_id,private=False,**kw):
            if call_id=='init_skill':return '# Synthetic initial skill'
            if call_id=='init_memory':return json.dumps({'code':MEMORY_CODE,'design':'unit'})
            if call_id.endswith('encode_experience'):return '{"operations":[]}'
            if '/reflect_' in call_id:raise APITransportError('HTTP 429 fixture')
            raise AssertionError('No candidate expected')
        with patch.object(APIClient,'call',new=synthetic_api), \
             patch('prompt_evolver.controller.Dataset',FixtureData), \
             patch('prompt_evolver.controller.make_solver',return_value=solver):
            exp=Experiment(self.config(self.project/'transport'))
            with self.assertRaises(APITransportError):exp.run()
            state=read_json(exp.fold/'state.json')
            self.assertEqual(state['next_iteration'],1);self.assertEqual(state['history'],[])
            self.assertFalse((exp.fold/'rounds/iteration_001/decision.json').exists())

    def test_malformed_reflection_consumes_round_and_resumes(self):
        self.initialized();solver=FixtureSolver()
        def synthetic_api(client,messages,call_id,private=False,**kw):
            if call_id=='init_skill':return '# Synthetic initial skill'
            if call_id=='init_memory':return json.dumps({'code':MEMORY_CODE,'design':'unit'})
            if call_id.endswith('encode_experience'):return '{"operations":[]}'
            if '/reflect_' in call_id:return '{"unexpected":"wrong schema"}'
            raise AssertionError('No candidate should be generated')
        with patch.object(APIClient,'call',new=synthetic_api), \
             patch('prompt_evolver.controller.Dataset',FixtureData), \
             patch('prompt_evolver.controller.make_solver',return_value=solver):
            exp=Experiment(self.config(self.project/'bad-reflection',iterations=2));state=exp.run()
            self.assertEqual(state['active'],'v000')
            self.assertEqual(state['status'],'evolution_complete')
            self.assertEqual(len(state['history']),2)
            self.assertTrue(all('failure' in d for d in state['history']))
            self.assertEqual(len(list((exp.fold/'private/validation_queries').glob('*.json'))),1)
            count=len(solver.calls);exp.run();self.assertEqual(len(solver.calls),count)

    def test_invalid_candidate_rolls_back_and_records_failure(self):
        self.initialized();solver=FixtureSolver()
        def synthetic_api(client,messages,call_id,private=False,**kw):
            if call_id=='init_skill':return '# Synthetic initial skill'
            if call_id=='init_memory':return json.dumps({'code':MEMORY_CODE,'design':'unit'})
            if call_id.endswith('encode_experience'):return '{"operations":[]}'
            if '/reflect_' in call_id:return json.dumps({'action':'propose','rationale':'unit',
                'expected_improvement':'unit','skill':'# Synthetic candidate','memory_code':None})
            return GENERAL+'\n## Dataset-Specific Part\n'
        with patch.object(APIClient,'call',new=synthetic_api), \
             patch('prompt_evolver.controller.Dataset',FixtureData), \
             patch('prompt_evolver.controller.make_solver',return_value=solver):
            exp=Experiment(self.config(self.project/'invalid'));state=exp.run()
        self.assertEqual(state['active'],'v000')
        self.assertEqual(state['feedback_stage'],'baseline')
        self.assertIn('failure',state['history'][0])
        self.assertEqual(len(list((exp.fold/'private/validation_queries').glob('*.json'))),1)
        self.assertFalse(any('candidate' in x[1] for x in solver.calls))
        self.assertEqual((exp.fold/'versions/v000/skill.md').read_text(),'# Synthetic initial skill')


if __name__=='__main__':unittest.main()
