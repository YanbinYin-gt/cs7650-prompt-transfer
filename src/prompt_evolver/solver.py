from __future__ import annotations

import os
from pathlib import Path
import time
import tempfile

from .constraints import LabelConstraint
from .api import APIClient
from .storage import digest, immutable, now, read_json


class APISolver:
    def __init__(self, config, root, seed):
        self.client = APIClient(config,root,'solver',seed)

    def infer_many(self, items):
        from concurrent.futures import ThreadPoolExecutor
        def one(item):
            messages,call_id,private = item
            if 'val' in Path(call_id).parts:
                raise RuntimeError('Aggregate-only validation requires the local solver; API persistence is disabled')
            return self.client.call(messages,call_id,private)
        with ThreadPoolExecutor(max_workers=self.client.config.get('workers',8)) as pool:
            return list(pool.map(one,items))


class LocalLlama:
    """Frozen local HF model, lazy loaded on GPU, with per-sample durable cache."""
    def __init__(self, config, root, seed):
        self.config, self.root, self.seed = config,Path(root),seed
        self.model = None

    def load(self):
        if self.model is not None:
            return
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        c = self.config
        if c['model'] != 'meta-llama/Llama-3.1-8B-Instruct':
            raise ValueError('This experiment requires the exact frozen Llama-3.1-8B-Instruct model')
        if not c.get('revision') or len(c['revision']) != 40:
            raise ValueError('Pin a full Hugging Face commit SHA for the solver')
        if c.get('device','cuda') == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Local Llama requires a GPU; run on an allocated GPU node')
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        options = dict(revision=c['revision'],local_files_only=c.get('local_files_only',True),trust_remote_code=False)
        if c.get('cache_dir') or os.environ.get('PROMPT_EVOLVER_HF_CACHE'):
            options['cache_dir'] = c.get('cache_dir') or os.environ['PROMPT_EVOLVER_HF_CACHE']
        self.tokenizer = AutoTokenizer.from_pretrained(c['model'],**options)
        self.tokenizer.padding_side = 'left'
        self.tokenizer.pad_token = self.tokenizer.eos_token
        print('Loading frozen local Llama weights...',flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(c['model'],
                    dtype=getattr(torch,c.get('dtype','bfloat16')),use_safetensors=True,
                    **options).to(c.get('device','cuda'))
        self.model.eval()
        self.model.requires_grad_(False)
        immutable(self.root/'backend.json',{'model':c['model'],'revision':c['revision'],
            'torch':torch.__version__,'transformers':transformers.__version__,
            'device':c.get('device','cuda'),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'dtype':c.get('dtype','bfloat16'),'seed':self.seed,'do_sample':False,
            'max_new_tokens':c.get('max_tokens',8),'output_constraint':c.get('output_constraint')})

    def infer_many(self, items):
        outputs = [None]*len(items)
        transient = ['val' in Path(item[1]).parts for item in items]
        if any(transient) and not all(transient):
            raise ValueError('Do not mix transient validation with retained inference')
        usage_dir = None
        if items and all(transient):
            group = self.root.parent/'solver_usage'/Path(items[0][1]).parent
            group.mkdir(parents=True,exist_ok=True)
            usage_dir = Path(tempfile.mkdtemp(prefix='pass-',dir=group))
        pending = []
        for i,(messages,call_id,private) in enumerate(items):
            identity = None if transient[i] else digest({'config':self.config,'messages':messages,'seed':self.seed})
            path = None if transient[i] else self.root/call_id/'response.json'
            if path is not None and path.exists():
                cached = read_json(path)
                if cached['request_hash'] != identity:
                    raise RuntimeError('Solver cache mismatch')
                outputs[i] = cached['output']
            else:
                pending.append((i,messages,path,identity,private))
        if not pending:
            return outputs
        self.load()
        import torch
        batch_size = self.config.get('batch_size',16)
        for start in range(0,len(pending),batch_size):
            batch = pending[start:start+batch_size]
            texts = [self.tokenizer.apply_chat_template(x[1],tokenize=False,add_generation_prompt=True) for x in batch]
            tokens = self.tokenizer(texts,return_tensors='pt',padding=True,truncation=False).to(self.model.device)
            context = getattr(self.model.config,'max_position_embeddings',8192)
            if tokens.input_ids.shape[1]+self.config.get('max_tokens',8) > context:
                raise ValueError('Prompt + complete review exceeds solver context; no silent truncation')
            options={}
            constraint=self.config.get('output_constraint')
            if constraint:
                if constraint!='label_trie_v1':raise ValueError('Unknown output constraint')
                eos=self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
                options['prefix_allowed_tokens_fn']=LabelConstraint(self.tokenizer,tokens.input_ids.shape[1],eos,self.config.get('max_tokens',8))
            begin = time.monotonic()
            with torch.inference_mode():
                predicted = self.model.generate(**tokens,do_sample=False,max_new_tokens=self.config.get('max_tokens',8),
                    pad_token_id=self.tokenizer.pad_token_id,**options)
            completion = predicted[:,tokens.input_ids.shape[1]:]
            decoded = self.tokenizer.batch_decode(completion,skip_special_tokens=True)
            elapsed = time.monotonic()-begin
            if usage_dir is not None:
                # Budget counters only: no IDs, tasks, labels, predictions or input hashes.
                immutable(usage_dir/f'batch_{start:06}.json',{
                    'time':now(),'sample_invocations':len(batch),
                    'prompt_tokens':int(tokens.attention_mask.sum()),
                    'completion_tokens':int((completion != self.tokenizer.pad_token_id).sum()),
                    'batch_seconds':elapsed})
                for row,raw in zip(batch,decoded):
                    outputs[row[0]] = raw
                print(f'  Llama validation batch {min(start+batch_size,len(pending))}/{len(pending)}',flush=True)
                continue
            for row,raw,generated in zip(batch,decoded,completion):
                i,messages,path,identity,private = row
                value = {'time':now(),'request_hash':identity,'output':raw,
                         'prompt_tokens':int(tokens.attention_mask[batch.index(row)].sum()),
                         'completion_tokens':int((generated != self.tokenizer.pad_token_id).sum()),
                         'batch_seconds':time.monotonic()-begin,'batch_size':len(batch)}
                if not private:
                    value['messages'] = messages
                immutable(path,value)
                outputs[i] = raw
            print(f'  Llama batch {min(start+batch_size,len(pending))}/{len(pending)}',flush=True)
        return outputs


def make_solver(config, root, seed):
    if config.get('backend','api') == 'transformers':
        return LocalLlama(config,root,seed)
    if config.get('backend','api') == 'api':
        return APISolver(config,root,seed)
    raise ValueError('Unknown solver backend')
