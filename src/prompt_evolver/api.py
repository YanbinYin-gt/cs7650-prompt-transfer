from __future__ import annotations

import json
import contextlib
import fcntl
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .storage import digest, immutable, now, read_json, atomic_json


class APITransportError(RuntimeError):
    """Infrastructure failure: pause/resume, never score as a proposal failure."""


class APICompletionError(APITransportError):
    """No usable completion: preserve round pointer and record an explicit reason."""
    def __init__(self, code, finish_reason=None, usage=None):
        super().__init__(code)
        self.code, self.finish_reason, self.usage = code, finish_reason, usage or {}


@contextlib.contextmanager
def coordinated_transport():
    path=os.environ.get('PROMPT_EVOLVER_API_LOCK')
    if not path:
        yield
        return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def retry_after_seconds(exc):
    headers=getattr(exc,'headers',None)
    if not headers:return 0
    try:
        return max(float(headers.get('retry-after',0)),float(headers.get('x-ms-retry-after-ms',0))/1000)
    except (ValueError,TypeError):return 0


def reserve_request(body, parallel=False):
    """Rolling token reservation under the shared transport lock; no task data saved."""
    lock=os.environ.get('PROMPT_EVOLVER_API_LOCK')
    if not lock:return None
    path=Path(lock).with_suffix('.rate.json')
    tpm=int(os.environ.get('PROMPT_EVOLVER_API_TPM','500000'))
    estimate=max(1,len(json.dumps(body,ensure_ascii=False))//3)+body.get('max_tokens',4096)
    reservation=min(tpm,estimate)
    capacity=max(int(tpm*.7),reservation)
    while True:
        stamp=time.time()
        entries=read_json(path) if path.exists() else []
        entries=[e for e in entries if stamp-e['time']<61]
        if sum(e['reserved_tokens'] for e in entries)+reservation<=capacity:
            entry={'time':stamp,'reserved_tokens':reservation}
            if parallel:entry['reservation_id']=os.urandom(12).hex()
            entries.append(entry)
            atomic_json(path,entries)
            return (path,entry['reservation_id']) if parallel else path
        time.sleep(max(.1,61-(stamp-min(e['time'] for e in entries))))


def reconcile_reservation(path,usage,body):
    if path is None:return
    if isinstance(path,tuple):
        path,reservation_id=path
    else:reservation_id=None
    entries=read_json(path)
    candidates=([e for e in entries if e.get('reservation_id')==reservation_id]
                if reservation_id is not None else entries[-1:])
    for entry in candidates:
        entry['reserved_tokens']=max(entry['reserved_tokens'],usage.get('prompt_tokens',0)+body.get('max_tokens',4096))
    if candidates:atomic_json(path,entries)


class APIClient:
    """OpenAI-compatible transport with immutable per-attempt evidence and cache."""

    def __init__(self, config, root, role, seed=0):
        self.config, self.root, self.role, self.seed = config, Path(root), role, seed
        self.root.mkdir(parents=True, exist_ok=True)

    def call(self, messages, call_id, private=False, single_attempt=False):
        c = self.config
        body = dict(model=c['model'], messages=messages,
                    temperature=c.get('temperature', 0), max_tokens=c.get('max_tokens', 4096))
        if c.get('send_seed', False):
            body['seed'] = self.seed
        identity = digest({'request': body, 'base_url': c['base_url']})
        directory = self.root / call_id
        result_path = directory / 'response.json'
        if result_path.exists():
            saved = read_json(result_path)
            if saved['request_hash'] != identity:
                raise RuntimeError(f'Call ID reused with different request: {call_id}')
            return saved['response']['choices'][0]['message']['content']
        recovery_file=directory/'completion_recovery.json'
        if recovery_file.exists():
            recovery=read_json(recovery_file)
            if recovery['original_request_hash']!=identity:raise RuntimeError('Completion recovery request changed')
            expanded=dict(c,max_tokens=recovery['max_tokens'])
            return APIClient(expanded,directory/'completion_recovery',self.role,self.seed).call(
                messages,'expanded',private=private,single_attempt=single_attempt)
        key = os.environ.get(c['api_key_env'])
        if not key or not key.isascii():
            raise RuntimeError(f"Set valid ASCII credential in {c['api_key_env']}")
        record = {'time': now(), 'role': self.role, 'request_hash': identity,
                  'base_url': c['base_url'], 'model': c['model']}
        if not private:
            record['request'] = body
        request_file = directory / 'request.json'
        if request_file.exists():
            if single_attempt:
                raise RuntimeError('One-time API request was already attempted; explicit recovery required')
            if read_json(request_file)['request_hash'] != identity:
                raise RuntimeError('Interrupted request changed on resume')
        else:
            immutable(request_file, record)
        existing = list(directory.glob('attempt_*.json'))
        start = max([int(p.stem.split('_')[1]) for p in existing], default=-1) + 1
        retries = 0 if single_attempt else c.get('retries', 3)
        parallel=c.get('parallel_transport',False)
        with (contextlib.nullcontext() if parallel else coordinated_transport()):
            for attempt in range(start, start + retries + 1):
                with (coordinated_transport() if parallel else contextlib.nullcontext()):
                    reservation=reserve_request(body,parallel=parallel)
                begin = time.monotonic()
                req = urllib.request.Request(c['base_url'].rstrip('/') + '/chat/completions',
                        data=json.dumps(body).encode(), method='POST',
                        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
                try:
                    with urllib.request.urlopen(req, timeout=c.get('timeout', 240)) as response:
                        wire = response.read()
                        if single_attempt:
                            immutable(directory/'raw_response.json',wire.decode('utf-8'))
                        raw = json.loads(wire)
                    content = raw['choices'][0]['message'].get('content')
                    if not isinstance(content, str) or not content.strip():
                        raise APICompletionError('empty_completion',raw['choices'][0].get('finish_reason'),raw.get('usage'))
                    if raw['choices'][0].get('finish_reason') == 'length':
                        raise APICompletionError('truncated_completion', 'length',raw.get('usage'))
                    # A request receives exactly one durable successful response; private calls
                    # live below the evaluator-only root, never the agent evidence tree.
                    immutable(result_path, {'request_hash': identity, 'response': raw})
                    usage = raw.get('usage', {})
                    with (coordinated_transport() if parallel else contextlib.nullcontext()):
                        reconcile_reservation(reservation,usage,body)
                    ip, op = c.get('input_price_per_million'), c.get('output_price_per_million')
                    cost = None if ip is None or op is None else (
                        usage.get('prompt_tokens', 0)*ip + usage.get('completion_tokens', 0)*op)/1e6
                    immutable(directory / f'attempt_{attempt:03}.json', {
                        'status': 'ok', 'time': now(), 'seconds': time.monotonic()-begin,
                        'usage': usage, 'cost_usd': cost, 'response_model': raw.get('model'),
                        'system_fingerprint': raw.get('system_fingerprint')})
                    return content
                except Exception as exc:
                    status = exc.code if isinstance(exc,urllib.error.HTTPError) else None
                    # Do not persist server bodies: they can echo authorization headers.
                    immutable(directory / f'attempt_{attempt:03}.json', {
                        'status': 'failed', 'time': now(), 'seconds': time.monotonic()-begin,
                        'error_type': type(exc).__name__, 'http_status': status,
                        'retry_after_seconds':retry_after_seconds(exc),
                        **({'completion_error':exc.code,'finish_reason':exc.finish_reason,
                            'usage':exc.usage} if isinstance(exc,APICompletionError) else {})})
                    if (isinstance(exc,APICompletionError) and exc.code=='truncated_completion'
                            and parallel and not single_attempt and c.get('max_tokens',4096)<24000):
                        immutable(recovery_file,{'time':now(),'original_request_hash':identity,
                                  'max_tokens':24000,'reason':'completion truncated at original output budget'})
                        expanded=dict(c,max_tokens=24000)
                        return APIClient(expanded,directory/'completion_recovery',self.role,self.seed).call(
                            messages,'expanded',private=private)
                    if status in (400, 401, 403, 404) or attempt == start + retries:
                        kind=APITransportError if isinstance(exc,(urllib.error.URLError,TimeoutError,APICompletionError)) else RuntimeError
                        raise kind(f'{self.role} API failed ({type(exc).__name__}, HTTP {status}); see {directory}') from None
                    delay=min(2 ** (attempt-start),8)
                    if isinstance(exc,(urllib.error.URLError,TimeoutError)):
                        delay=max(min(30*2**(attempt-start),120),retry_after_seconds(exc))
                    time.sleep(delay)
            raise AssertionError('unreachable')


def parse_object(text):
    """Accept a single JSON object, optionally in a model-produced code fence."""
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object from generator')
    return value
