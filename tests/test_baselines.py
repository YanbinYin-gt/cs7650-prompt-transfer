import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prompt_evolver.baselines import BaselineExperiment, pareto_weights, choose_parents

class SelectionTests(unittest.TestCase):
    def test_instance_frontier_removes_dominated_and_duplicates(self):
        self.assertEqual(pareto_weights([[1,0],[0,1],[0,0],[1,0]]),([0,1],[1,1]))

    def test_frontier_never_selects_dominated(self):
        pop=[{'vector':[1,0],'score':.5},{'vector':[0,1],'score':.5},{'vector':[0,0],'score':0}]
        for seed in range(20):
            self.assertNotEqual(choose_parents('gepa',pop,random.Random(seed))[0]['score'],0)

    def test_genetic_parent_selection_uses_opt_not_validation(self):
        pop=[{'stage':'opt_winner','score':0.,'fitness':1.},
             {'stage':'val_winner','score':1.,'fitness':0.}]
        self.assertEqual(choose_parents('promptbreeder',pop,random.Random(0))[0]['stage'],'opt_winner')
        for seed in range(20):
            self.assertTrue(all(p['stage']=='opt_winner' for p in choose_parents('evoprompt',pop,random.Random(seed))))

    def test_tournament_ties_preserve_distinct_winner_and_loser(self):
        pop=[{'stage':str(i),'score':.5,'fitness':.5} for i in range(3)]
        a,b=choose_parents('promptbreeder',pop,random.Random(0))
        self.assertNotEqual(a['stage'],b['stage'])

    def test_baseline_full_run_is_sealed_and_resumable(self):
        import prompt_evolver.baselines as b
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]; evals=[]
            config={'run_dir':tmp,'data_dir':'unused','iterations':5,'target_opt_examples':0,'seed':0,'generator':{},'solver':{}}
            class Data:
                def __init__(self,*a): pass
                def fingerprints(self): return {'fixed':'hash'}
            class Client:
                def __init__(self,*a): pass
                def call(self,msgs,stage):
                    calls.append((msgs,stage));return json.dumps({'prompt':stage,'mutation_prompt':'improved mutation'})
            class Eval:
                def __init__(self,*a):pass
                def evaluate(self,prompts,split,stage,held_out):
                    evals.append((split,set(prompts)))
                    if split!='test': self_test.assertNotIn('books',prompts)
                    else: self_test.assertTrue((Path(tmp)/method/'fold_books/frozen.json').exists())
                    score=.5+int(stage[-3:])*.01 if stage.startswith('candidate_') else .55
                    score=1-score if split=='opt' else score
                    return {'mean_accuracy':score,'accuracy_by_domain':{d:score for d in prompts}}
                def opt_summary(self,stage):return {'errors':'opt only'}
            self_test=self
            with patch.object(b,'Dataset',Data),patch.object(b,'APIClient',Client),patch.object(b,'Evaluator',Eval),patch.object(b,'make_solver',return_value=None),patch.object(b.GeneralPromptStore,'load',return_value=('seed',{'prompt_sha256':'hash'})),patch.object(b.BaselineExperiment,'optimization_vector',return_value=[1,0,1]):
                for method in b.METHODS:
                    exp=BaselineExperiment(config,method,'books'); a=exp.run(); n=len(calls)
                    self.assertEqual(a['candidate_evaluations'],6)
                    self.assertEqual(exp.run(),a)
                    self.assertEqual(a['held_out_accuracy'],.55)
                    final_input=json.loads(calls[-1][0][1]['content'])
                    self.assertEqual(final_input['inherited_mutation_prompt'],'improved mutation' if method=='promptbreeder' else None)
                    # Completed frozen experiments must make no more generation calls.
                    self.assertEqual(len(calls)-n,0)
            self.assertEqual(sum(s=='test' for s,_ in evals),3)

if __name__=='__main__':unittest.main()
