"""Fixed unlabelled target-opt inputs, read only after the policy is frozen."""
from .data import Dataset
from .storage import digest

def opt_inputs(config,domain):
    n=config.get('target_opt_examples',3)
    if not isinstance(n,int) or not 0<=n<=10:
        raise ValueError('target_opt_examples must be 0..10')
    if n==0:return []
    rows=Dataset(config['data_dir']).load(domain,'opt')
    # Sampling does not inspect labels, ratings, text quality, val or test.
    rows=sorted(rows,key=lambda r:digest(f'{config["seed"]}:{domain}:{r["id"]}'.encode()))[:n]
    return [{'id':r['id'],'input':r['text']} for r in rows]
