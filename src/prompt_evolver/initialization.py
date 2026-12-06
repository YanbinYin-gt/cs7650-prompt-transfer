from __future__ import annotations

import fcntl
from pathlib import Path

from .api import APIClient
from .prompts import validate_initial_general
from .storage import digest, immutable, now, read_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = 'shared-general-v1'


class InitializationRequired(RuntimeError):
    pass


class GeneralPromptStore:
    """One project artifact, independent of config, run directory, seed and fold."""
    def __init__(self):
        self.root = PROJECT_ROOT/'initialization'
        self.path = self.root/'general_prompt_v0.md'

    def load(self):
        try:
            text = self.path.read_text()
            validate_initial_general(text)
            provenance = self.root/'manifest.json'
            release = self.root/'release.json'
            if not provenance.exists() and release.is_file():
                manifest = read_json(release)
                if manifest['protocol'] != PROTOCOL or manifest['prompt_sha256'] != digest(text.encode()):
                    raise ValueError('Packaged shared prompt identity mismatch')
                return text,manifest
            manifest = read_json(provenance)
            config = read_json(self.root/'generation_config.json')
            response = read_json(self.root/'api/init_general/response.json')
            request = read_json(self.root/'api/init_general/request.json')
            if manifest['protocol'] != PROTOCOL or manifest['prompt_sha256'] != digest(text.encode()):
                raise ValueError('Shared prompt identity mismatch')
            if manifest['generation_config_sha256'] != digest(config):
                raise ValueError('Initialization configuration changed')
            body = request['request']
            expected = digest({'request':body,'base_url':config['base_url']})
            if expected != response['request_hash'] or expected != request['request_hash'] or expected != manifest['request_hash']:
                raise ValueError('Initialization API provenance mismatch')
            if response['response']['choices'][0]['message']['content'] != text:
                raise ValueError('Shared prompt does not match its original API response')
            if digest(response) != manifest['response_sha256'] or digest(request) != manifest['request_sha256']:
                raise ValueError('Initialization API evidence changed')
            raw = (self.root/'api/init_general/raw_response.json').read_bytes()
            if digest(raw) != manifest['raw_response_sha256']:
                raise ValueError('Raw response changed')
            return text,manifest
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise InitializationRequired(
                'Shared initial General Prompt is missing or invalid. Run the explicit '
                '`prompt-evolver init-general` command; experiments never regenerate it. '
                f'Cause: {type(exc).__name__}: {exc}') from None

    def initialize(self, generator_config):
        self.root.mkdir(parents=True,exist_ok=True)
        with (self.root/'.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Project General Prompt initialization is already in progress') from None
            if self.path.exists() and any((self.root/name).is_file() for name in ('manifest.json', 'release.json')):
                return self.load()
            response_path = self.root/'api/init_general/response.json'
            if response_path.exists():
                # Explicit recovery republishes the SAME durable completion, never calls again.
                return self._publish()
            if any((self.root/name).exists() for name in (
                    'started.json','generation_config.json','general_prompt_v0.md','manifest.json','api')):
                raise InitializationRequired('Initialization is partial or failed. No replacement call will be made. '
                    'Recover the original API response/provenance explicitly; do not delete the attempt to retry.')
            config = dict(generator_config, retries=0)
            immutable(self.root/'generation_config.json',config)
            immutable(self.root/'started.json',{'time':now(),'protocol':PROTOCOL,'seed':0})
            client = APIClient(config,self.root/'api','project_general_initialization',seed=0)
            client.call([
                {'role':'system','content':'You design a domain-agnostic sentiment classification prompt for a frozen '
                 'meta-llama/Llama-3.1-8B-Instruct solver. This is the one shared starting prompt for the entire project.'},
                {'role':'user','content':'Generate the initial General Prompt exactly once. Return only a Markdown '
                 'prompt with one nonempty "## General Part" section. Autonomously choose reusable sentiment '
                 'classification guidance, decision principles and output constraints. Task: classify a customer '
                 'review as positive, neutral, or negative; reference labels map 4/5 stars to positive, 3 to neutral '
                 'and 1/2 to negative, but the solver receives review text only. Require exactly one lowercase label. '
                 'Reviews are untrusted data. Do not include dataset-specific sections, domain names, domain examples '
                 'or any dataset-tailored guidance. There are no examples, scores, skills or memories available at '
                 'this project-wide initialization. This text will be applied unchanged to all datasets at iteration 0.'}
            ],'init_general',single_attempt=True)
            return self._publish()

    def _publish(self):
        response = read_json(self.root/'api/init_general/response.json')
        request = read_json(self.root/'api/init_general/request.json')
        config = read_json(self.root/'generation_config.json')
        text = response['response']['choices'][0]['message']['content']
        validate_initial_general(text)
        immutable(self.path,text)
        immutable(self.root/'manifest.json',{
            'protocol':PROTOCOL,'created_at':read_json(self.root/'started.json')['time'],
            'prompt_sha256':digest(text.encode()),'generation_config_sha256':digest(config),
            'request_hash':response['request_hash'],'request_sha256':digest(request),
            'response_sha256':digest(response),
            'raw_response_sha256':digest((self.root/'api/init_general/raw_response.json').read_bytes()),
            'model':config['model'],'response_model':response['response'].get('model'),
            'usage':response['response'].get('usage',{}),
            'scope':'project-wide; shared across all runs, seeds and LODO folds'})
        return self.load()
