"""Synthetic unit fixtures only; these are never reported as model experiments."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from prompt_evolver.api import parse_object
from prompt_evolver.controller import accepts, fold_lock
from prompt_evolver.data import Dataset
from prompt_evolver.evaluate import Evaluator, aggregate, parse_label
from prompt_evolver.memory import Memory, validate_code
from prompt_evolver.storage import immutable, read_json, safe_relative, snapshot


class RuntimeTests(unittest.TestCase):
    def test_strict_prediction_contract(self):
        self.assertEqual(parse_label(' positive\n'),'positive')
        for text in ('Positive','positive or negative','The answer is neutral.',''):
            self.assertIsNone(parse_label(text))

    def test_strict_acceptance(self):
        score = lambda x: {'mean_accuracy':x}
        self.assertFalse(accepts(score(.5),score(.5),0))
        self.assertTrue(accepts(score(.5),score(.51),0))
        self.assertFalse(accepts(score(.5),score(.51),.02))

    def test_parse_generator_contract(self):
        self.assertEqual(parse_object('```json\n{"ok": true}\n```'),{'ok':True})
        with self.assertRaises(ValueError):
            parse_object('[]')

    def test_immutable_evidence(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'raw.json'
            immutable(p,{'a':1});immutable(p,{'a':1})
            with self.assertRaises(RuntimeError):
                immutable(p,{'a':2})
            self.assertEqual(read_json(p),{'a':1})

    def test_traversal_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)/'r';root.mkdir()
            (root/'escape').symlink_to('/etc')
            for name in ('../bad','/etc/passwd','escape/passwd'):
                with self.assertRaises(ValueError):
                    safe_relative(root,name)

    def test_fold_lock(self):
        with tempfile.TemporaryDirectory() as t:
            with fold_lock(Path(t)):
                with self.assertRaises(RuntimeError):
                    with fold_lock(Path(t)):
                        pass

    def test_snapshot_failure_is_not_published(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);original=root/'active';original.mkdir()
            (original/'state').write_text('retained')
            def failed_edit(staging):
                (staging/'state').write_text('candidate')
                raise ValueError('injected crash')
            with self.assertRaises(ValueError):
                snapshot(original,root/'candidate',failed_edit)
            self.assertFalse((root/'candidate').exists())
            self.assertEqual((original/'state').read_text(),'retained')
            snapshot(original,root/'candidate')
            self.assertEqual((root/'candidate'/'state').read_text(),'retained')


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.state = self.root/'state';self.state.mkdir()
        self.evidence = self.root/'evidence';self.evidence.mkdir()
        immutable(self.evidence/'opt.json','{"permitted":true}')
        self.memory = Memory(self.state,self.evidence,self.root/'activity')

    def tearDown(self):
        self.temp.cleanup()

    def install(self, body):
        (self.state/'memory.py').write_text('def handle(request, fs):\n'+body)

    def test_real_sandbox_persistence_and_evidence(self):
        self.install('    import json\n    fs.write_text("memory/custom/index.json", "hello")\n'
                     '    return {"evidence":fs.read_text("evidence/opt.json")}\n')
        result = self.memory.call('store',{},'one')
        self.assertEqual(result['evidence'],'{"permitted":true}')
        self.assertEqual(read_json(self.state/'memory_state.json')['custom/index.json'],'hello')
        # Replaying a durable memory transaction restores its exact committed files.
        (self.state/'memory_state.json').write_text('{}')
        self.memory.call('store',{},'one')
        self.assertEqual(read_json(self.state/'memory_state.json')['custom/index.json'],'hello')

    def test_kernel_denies_host_reads(self):
        self.install('    return {"secret":open("/etc/passwd").read()}\n')
        with self.assertRaisesRegex(RuntimeError,'PermissionError'):
            self.memory.call('retrieve',{},'read')
        self.assertFalse((self.state/'memory_state.json').exists())

    def test_kernel_denies_native_syscall_bypass(self):
        self.install('    import ctypes\n    lib=ctypes.CDLL(None,use_errno=True)\n'
                     '    fd=lib.open(b"/etc/passwd",0)\n    return {"fd":fd}\n')
        self.assertEqual(self.memory.call('retrieve',{},'native')['fd'],-1)

    def test_kernel_denies_network(self):
        self.install('    import socket\n    socket.socket()\n    return {}\n')
        with self.assertRaisesRegex(RuntimeError,'PermissionError'):
            self.memory.call('retrieve',{},'network')

    def test_kernel_denies_process_creation(self):
        self.install('    import os\n    os.fork()\n    return {}\n')
        with self.assertRaisesRegex(RuntimeError,'PermissionError'):
            self.memory.call('retrieve',{},'fork')

    def test_credentials_absent(self):
        os.environ['TEST_PRIVATE_CREDENTIAL'] = 'secret-unit-test-value'
        self.install('    import os\n    return {"keys":list(os.environ)}\n')
        self.assertNotIn('TEST_PRIVATE_CREDENTIAL',self.memory.call('retrieve',{},'env')['keys'])
        del os.environ['TEST_PRIVATE_CREDENTIAL']

    def test_evidence_cannot_be_changed(self):
        self.install('    fs.write_text("evidence/opt.json","tampered")\n    return {}\n')
        with self.assertRaisesRegex(RuntimeError,'PermissionError'):
            self.memory.call('store',{},'write')
        self.assertEqual((self.evidence/'opt.json').read_text(),'{"permitted":true}')

    def test_virtual_traversal_denied(self):
        self.install('    fs.write_text("memory/../../bad","tampered")\n    return {}\n')
        with self.assertRaisesRegex(RuntimeError,'ValueError'):
            self.memory.call('store',{},'traversal')

    def test_failed_candidate_does_not_touch_active_state(self):
        original = {'keep.json':'original state'}
        (self.state/'memory_state.json').write_text(json.dumps(original))
        self.install('    fs.write_text("memory/keep.json","corrupt")\n    raise ValueError("failure")\n')
        with self.assertRaises(RuntimeError):
            self.memory.call('initialize',{},'candidate')
        self.assertEqual(read_json(self.state/'memory_state.json'),original)

    def test_interface_validation(self):
        with self.assertRaises(ValueError):
            validate_code('def handle(a): return {}')


class EvaluatorSecrecyTests(unittest.TestCase):
    class FixtureData:
        def load(self,domain,split):
            return [{'id':'unit-fixture','domain':domain,'text':'SYNTHETIC_PRIVATE_REVIEW',
                     'label':'positive','group_id':'fixture'}]

    class FixtureSolver:
        def infer_many(self,items):
            self.items = items
            return ['positive']*len(items)

    def test_only_aggregate_validation_crosses_interface(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t);solver = self.FixtureSolver()
            evaluator = Evaluator(self.FixtureData(),solver,root/'private',root/'evidence',1)
            result = evaluator.evaluate({'movies':'fixture prompt'},'val','baseline','books')
            self.assertEqual(set(result),{'accuracy_by_domain','mean_accuracy'})
            self.assertNotIn('SYNTHETIC_PRIVATE_REVIEW',json.dumps(result))
            self.assertFalse((root/'evidence').exists())
            self.assertTrue(solver.items[0][2])
            # Cached repeat does not spend an additional validation query.
            evaluator.evaluate({'movies':'fixture prompt'},'val','baseline','books')
            with self.assertRaises(RuntimeError):
                evaluator.evaluate({'movies':'candidate'},'val','candidate','books')

    def test_held_out_and_test_are_sealed(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            evaluator = Evaluator(self.FixtureData(),self.FixtureSolver(),root/'private',root/'evidence',2)
            with self.assertRaises(ValueError):
                evaluator.evaluate({'books':'fixture'},'opt','unit','books')
            with self.assertRaises(ValueError):
                evaluator.evaluate({'books':'fixture'},'test','unit','books')


if __name__ == '__main__':
    unittest.main()
