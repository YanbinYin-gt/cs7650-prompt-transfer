import io
import json
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from prompt_evolver.api import APIClient, APITransportError

class TransportTests(unittest.TestCase):
    def test_rate_limit_waits_before_retry_and_keeps_evidence(self):
        headers=Message();headers['Retry-After']='2'
        error=urllib.error.HTTPError('https://fixture.invalid',429,'rate limited',headers,None)
        response={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':{'prompt_tokens':2,'completion_tokens':1}}
        with tempfile.TemporaryDirectory() as temp,patch.dict('os.environ',{'UNIT_KEY':'synthetic'}), \
             patch('urllib.request.urlopen',side_effect=[error,io.BytesIO(json.dumps(response).encode())]), \
             patch('time.sleep') as sleep:
            client=APIClient({'model':'fixture','base_url':'https://fixture.invalid','api_key_env':'UNIT_KEY','retries':1},temp,'fixture')
            self.assertEqual(client.call([{'role':'user','content':'fixture'}],'call'),'ok')
            self.assertGreaterEqual(sleep.call_args.args[0],30)
            saved=json.loads((Path(temp)/'call/attempt_000.json').read_text())
            self.assertEqual(saved['http_status'],429)
            self.assertEqual(saved['retry_after_seconds'],2)

    def test_terminal_rate_limit_is_typed_infrastructure_error(self):
        error=urllib.error.HTTPError('https://fixture.invalid',429,'rate limited',Message(),None)
        with tempfile.TemporaryDirectory() as temp,patch.dict('os.environ',{'UNIT_KEY':'synthetic'}),patch('urllib.request.urlopen',side_effect=error):
            client=APIClient({'model':'fixture','base_url':'https://fixture.invalid','api_key_env':'UNIT_KEY','retries':0},temp,'fixture')
            with self.assertRaises(APITransportError):client.call([{'role':'user','content':'fixture'}],'call')

class QuotaTests(unittest.TestCase):
    def test_rolling_budget_waits_and_never_persists_messages(self):
        from prompt_evolver.api import reserve_request
        clock=[1000.]
        with tempfile.TemporaryDirectory() as temp,patch.dict('os.environ',{'PROMPT_EVOLVER_API_LOCK':temp+'/shared.lock','PROMPT_EVOLVER_API_TPM':'100'}), \
             patch('time.time',side_effect=lambda:clock[0]),patch('time.sleep',side_effect=lambda wait:clock.__setitem__(0,clock[0]+wait)) as sleep:
            body={'messages':[{'content':'SECRET_TASK'}],'max_tokens':20}
            reserve_request(body);reserve_request(body);reserve_request(body)
            self.assertTrue(sleep.called)
            ledger=Path(temp)/'shared.rate.json'
            entries=json.loads(ledger.read_text())
            self.assertTrue(all(set(e)=={'time','reserved_tokens'} for e in entries))
            self.assertNotIn('SECRET_TASK',ledger.read_text())

class ParallelTransportTests(unittest.TestCase):
    def test_network_calls_overlap_but_quota_reservations_remain_distinct(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        barrier=threading.Barrier(2)
        response={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
                  'usage':{'prompt_tokens':2,'completion_tokens':1}}
        def network(*args,**kwargs):
            barrier.wait(timeout=5)
            return io.BytesIO(json.dumps(response).encode())
        with tempfile.TemporaryDirectory() as temp,patch.dict('os.environ',{'UNIT_KEY':'unit',
             'PROMPT_EVOLVER_API_LOCK':temp+'/quota.lock','PROMPT_EVOLVER_API_TPM':'1000000'}),patch('urllib.request.urlopen',side_effect=network):
            client=APIClient({'model':'unit','base_url':'https://fixture.invalid','api_key_env':'UNIT_KEY',
                              'parallel_transport':True,'max_tokens':10,'retries':0},temp+'/api','unit')
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(lambda n:client.call([{'role':'user','content':'PRIVATE_INPUT'}],str(n)),range(2)))
            self.assertEqual(results,['ok','ok'])
            ledger=json.loads((Path(temp)/'quota.rate.json').read_text())
            self.assertEqual(len({r['reservation_id'] for r in ledger}),2)
            self.assertNotIn('PRIVATE_INPUT',json.dumps(ledger))

class CompletionRecoveryTests(unittest.TestCase):
    def test_truncation_expands_budget_in_a_separate_auditable_request(self):
        truncated={'choices':[{'message':{'content':'partial'},'finish_reason':'length'}],
                   'usage':{'prompt_tokens':2,'completion_tokens':12}}
        complete={'choices':[{'message':{'content':'complete'},'finish_reason':'stop'}],
                  'usage':{'prompt_tokens':2,'completion_tokens':20}}
        with tempfile.TemporaryDirectory() as root,patch.dict('os.environ',{'UNIT_KEY':'unit'}),patch('urllib.request.urlopen',side_effect=[io.BytesIO(json.dumps(truncated).encode()),io.BytesIO(json.dumps(complete).encode())]) as http:
            client=APIClient({'model':'unit','base_url':'https://fixture.invalid','api_key_env':'UNIT_KEY',
                              'parallel_transport':True,'max_tokens':12000,'retries':3},root,'unit')
            messages=[{'role':'user','content':'unit'}]
            self.assertEqual(client.call(messages,'reflect'),'complete')
            self.assertEqual(http.call_count,2)
            original=json.loads((Path(root)/'reflect/request.json').read_text())['request']
            recovered=json.loads((Path(root)/'reflect/completion_recovery/expanded/request.json').read_text())['request']
            self.assertEqual(original['messages'],recovered['messages'])
            self.assertEqual((original['max_tokens'],recovered['max_tokens']),(12000,24000))
            self.assertEqual(client.call(messages,'reflect'),'complete')
            self.assertEqual(http.call_count,2)
