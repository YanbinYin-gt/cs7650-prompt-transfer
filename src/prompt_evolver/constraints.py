"""Task interface only: no reviews, gold labels, or evaluation feedback are read."""
from .data import LABELS


class LabelConstraint:
    def __init__(self, tokenizer, prompt_length, eos_token_ids, max_new_tokens):
        self.prompt_length=prompt_length
        self.eos=([eos_token_ids] if isinstance(eos_token_ids,int) else list(eos_token_ids or []))
        if not self.eos:raise ValueError('Label constraint requires EOS tokens')
        self.transitions={}
        for label in LABELS:
            ids=tokenizer.encode(label,add_special_tokens=False)
            if not ids or len(ids)+1>max_new_tokens:
                raise ValueError('Insufficient token budget for a complete label and EOS')
            if tokenizer.decode(ids,skip_special_tokens=True).strip()!=label:
                raise ValueError('Tokenizer cannot exactly encode the label contract')
            for i,token in enumerate(ids):
                self.transitions.setdefault(tuple(ids[:i]),set()).add(token)
            self.transitions.setdefault(tuple(ids),set()).update(self.eos)

    def __call__(self, batch_id, input_ids):
        sequence=input_ids[self.prompt_length:]
        prefix=tuple(sequence.tolist() if hasattr(sequence,'tolist') else sequence)
        # Finished batch rows may be passed back while other rows are still active.
        if any(token in self.eos for token in prefix):return self.eos
        allowed=self.transitions.get(prefix)
        if not allowed:raise ValueError('Decoder left the legal label trie')
        return sorted(allowed)
