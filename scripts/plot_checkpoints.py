"""Export v2 checkpoint curves and fixed historical baseline references."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('reports/rsi/2026-11-11-cross-domain');r=json.loads((root/'v2_results.json').read_text())
rounds=sorted(int(i) for i in r['checkpoints'])
if any(r['checkpoints'][str(i)]['macro_accuracy'] is None for i in rounds):
    raise RuntimeError('All 24 tests must finish before plotting results')
refs={'EvoPrompt':[74.33,71.33,66.33,61.50,68.38],
      'GEPA':[70.17,67.67,61.33,63.00,65.54],
      'PromptBreeder':[69.00,70.33,60.83,68.50,67.17]}
colors={'EvoPrompt':'#e6862b','GEPA':'#278b75','PromptBreeder':'#8665b5'}
fig,axes=plt.subplots(2,3,figsize=(13,7))
for n,key in enumerate(['books','movies','electronics','kitchen','macro']):
    ax=axes.flat[n]
    values=[100*(r['checkpoints'][str(i)]['macro_accuracy'] if key=='macro' else r['checkpoints'][str(i)]['accuracy_by_domain'][key]) for i in rounds]
    ax.plot(rounds,values,'o-',color='#2465a8',label='Ours v2',lw=2)
    ax.scatter([10],[values[-1]],s=70,color='#2465a8',zorder=5)
    for method,scores in refs.items():ax.axhline(scores[n],ls='--',lw=1.2,color=colors[method],label=method+' (v1, fixed)')
    ax.set(title=key.title(),xlabel='Frozen agent round',ylabel='Test accuracy (%)',xticks=rounds,ylim=(0,100))
    ax.grid(alpha=.2)
ax=axes.flat[5]
tokens=[sum(r['checkpoint_budgets'][str(i)][k] for k in ['source_api_input_tokens','source_api_output_tokens','deployment_api_input_tokens','deployment_api_output_tokens']) for i in rounds]
ax.plot(rounds,tokens,'o-',color='#2465a8',label='Ours v2')
for method,total in [('EvoPrompt',27183),('GEPA',175199),('PromptBreeder',31814)]:
    ax.axhline(total,ls='--',color=colors[method],lw=1.2)
ax.set(title='Recorded agent API tokens (4 folds)',xlabel='Frozen agent round',ylabel='Input + output tokens (log scale)',xticks=rounds,yscale='log')
ax.grid(alpha=.2)
handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,.96),frameon=False)
fig.suptitle('Ours v2: private deployment of rounds 5–10; round 10 is the prespecified endpoint',y=1.01,fontsize=13)
fig.text(.5,-.015,'Exploratory reassessment after v1 test inspection. Baselines are unchanged v1 runs; decoding interfaces and budgets differ. Pilot costs excluded from token panel.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,0,1,.92));out=root/'figures';out.mkdir(exist_ok=True)
for suffix in ['png','pdf']:fig.savefig(out/('v2_checkpoint_curves.'+suffix),dpi=180,bbox_inches='tight')
print('Exported v2 checkpoint curves PNG/PDF')
