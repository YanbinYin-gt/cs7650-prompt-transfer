import unittest
from prompt_evolver.constraints import LabelConstraint

class Tokenizer:
    def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]
    def decode(self,ids,skip_special_tokens=True):return ''.join(chr(t) for t in ids)

class ConstraintTests(unittest.TestCase):
    def test_only_three_complete_labels_reachable_and_eos_cannot_come_first(self):
        c=LabelConstraint(Tokenizer(),2,[0],10)
        complete=[]
        def visit(tokens):
            allowed=c(0,[1000,1000]+tokens)
            self.assertTrue(allowed)
            for token in allowed:
                if token==0:complete.append(''.join(chr(t) for t in tokens))
                else:visit(tokens+[token])
        visit([])
        self.assertEqual(set(complete),{'positive','neutral','negative'})
        self.assertNotIn(0,c(0,[1000,1000]))
        self.assertEqual(c(0,[1000,1000]+Tokenizer().encode('positive')+[0]),[0])

    def test_budget_and_illegal_prefix_fail_closed(self):
        with self.assertRaises(ValueError):LabelConstraint(Tokenizer(),0,[0],2)
        c=LabelConstraint(Tokenizer(),0,[0],10)
        with self.assertRaises(ValueError):c(0,[ord('L')])
