"""Validation tasks/predictions exist only inside trusted inference/evaluation RAM."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from prompt_evolver.solver import LocalLlama, APISolver
from prompt_evolver.evaluate import Evaluator

class ValidationPrivacyTests(unittest.TestCase):
    def test_local_validation_writes_only_batch_counters(self):
        try:import torch
        except ImportError:self.skipTest('Requires local solver dependencies')
        class Tokens(dict):
            def to(self,device):return self
            @property
            def input_ids(self):return self['input_ids']
            @property
            def attention_mask(self):return self['attention_mask']
        class Tokenizer:
            pad_token_id=0
            def apply_chat_template(self,*a,**kw):return 'transient'
            def __call__(self,texts,**kw):return Tokens(input_ids=torch.ones((len(texts),2),dtype=torch.long),attention_mask=torch.ones((len(texts),2),dtype=torch.long))
            def batch_decode(self,completion,**kw):return ['positive']*len(completion)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'private/solver'
            solver=LocalLlama({'batch_size':1,'max_tokens':1},root,0)
            solver.load=Mock();solver.tokenizer=Tokenizer()
            solver.model=SimpleNamespace(device='cpu',config=SimpleNamespace(max_position_embeddings=100),
                generate=lambda **kw:torch.cat([kw['input_ids'],torch.ones((len(kw['input_ids']),1),dtype=torch.long)],dim=1))
            task='UNIQUE_SEALED_VALIDATION_TASK';sample='SEALED_SAMPLE_ID'
            items=[([{'role':'user','content':task}],f'candidate/val/movies/{sample}',True)]
            self.assertEqual(solver.infer_many(items),['positive'])
            self.assertFalse(root.exists())
            counters=list((root.parent/'solver_usage').rglob('*.json'))
            self.assertEqual(len(counters),1)
            saved=json.loads(counters[0].read_text())
            self.assertEqual(saved['sample_invocations'],1)
            for path in Path(temp).rglob('*'):
                self.assertNotIn(sample,str(path))
                if path.is_file():
                    text=path.read_text()
                    self.assertNotIn(task,text);self.assertNotIn('positive',text)
                    self.assertNotIn('output',saved);self.assertNotIn('request_hash',saved)

    def test_api_validation_fails_before_any_network_or_response_persistence(self):
        with tempfile.TemporaryDirectory() as temp:
            solver=APISolver({'workers':1},Path(temp)/'solver',0)
            solver.client.call=Mock(side_effect=AssertionError('Network forbidden'))
            with self.assertRaises(RuntimeError):
                solver.infer_many([([{'role':'user','content':'SECRET'}],'stage/val/books/id',True)])
            solver.client.call.assert_not_called()

    def test_evaluator_resumes_validation_from_aggregate_scores(self):
        class Data:
            def load(self,domain,split):
                return [{'id':'secret','text':'SECRET_VAL_TASK','label':'positive'}]
        class Solver:
            def __init__(self):self.calls=0
            def infer_many(self,items):self.calls+=1;return ['positive']
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);solver=Solver()
            evaluator=Evaluator(Data(),solver,root/'private',root/'evidence',2)
            evaluator.evaluate({'movies':'prompt'},'val','stage','books')
            # Simulate interruption after per-domain score publication.
            (root/'private/metrics/stage/val.json').unlink()
            result=evaluator.evaluate({'movies':'prompt'},'val','stage','books')
            self.assertEqual(result['mean_accuracy'],1)
            self.assertEqual(solver.calls,1)
            for p in root.rglob('*'):
                if p.is_file():self.assertNotIn('SECRET_VAL_TASK',p.read_text())

if __name__=='__main__':unittest.main()

class FinalizationBoundaryTests(unittest.TestCase):
    def test_even_cached_test_scores_require_global_prompt_freeze(self):
        from prompt_evolver.storage import immutable, digest
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);immutable(root/'frozen.json',{'policy':'frozen'})
            immutable(root/'private/metrics/final/test.json',{'prompt_hash':digest({'books':'p'}),'metrics':{'mean_accuracy':1}})
            evaluator=Evaluator(Mock(),Mock(),root/'private',root/'evidence',6,
                                root/'all_prompts_frozen.json','fold_books')
            with self.assertRaisesRegex(ValueError,'All training'):
                evaluator.evaluate({'books':'p'},'test','final','books')
            evaluator.data.load.assert_not_called()

    def test_target_opt_examples_are_fixed_and_unlabelled(self):
        from unittest.mock import patch
        from prompt_evolver.conditioning import opt_inputs
        rows=[{'id':str(i),'text':f'opt input {i}','label':'PRIVATE_LABEL','rating':5} for i in range(10)]
        with patch('prompt_evolver.conditioning.Dataset') as data:
            data.return_value.load.return_value=rows
            config={'data_dir':'fixture','seed':0,'target_opt_examples':3}
            one=opt_inputs(config,'books');two=opt_inputs(config,'books')
            self.assertEqual(one,two);self.assertEqual(len(one),3)
            self.assertTrue(all(set(e)=={'id','input'} for e in one))
            self.assertNotIn('PRIVATE_LABEL',json.dumps(one))
            data.return_value.load.assert_called_with('books','opt')

    def test_task_runner_training_phase_never_finalizes(self):
        import runpy
        from unittest.mock import patch
        training=Mock();baseline=Mock()
        with patch('prompt_evolver.controller.Experiment',return_value=training), \
             patch('prompt_evolver.baselines.BaselineExperiment',return_value=baseline), \
             patch('prompt_evolver.storage.read_json',return_value={'run_dir':'unused-fixture'}), \
             patch('prompt_evolver.storage.load_env'), \
             patch.dict('os.environ',{'PROMPT_EVOLVER_API_LOCK':'/tmp/unused-fixture.lock'}):
            with patch('sys.argv',['run_study_task.py','0']):runpy.run_path('scripts/run_study_task.py',run_name='__main__')
            training.run.assert_called_once_with();training.finalize.assert_not_called()
            with patch('sys.argv',['run_study_task.py','4']):runpy.run_path('scripts/run_study_task.py',run_name='__main__')
            baseline.run.assert_called_once_with(finalize=False)
