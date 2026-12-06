"""Summarize actual strict-protocol artifacts; no synthetic or pilot quality scores."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import subprocess
from prompt_evolver.storage import read_json, atomic_json
from prompt_evolver.data import DOMAINS

REPORT=Path('reports/rsi/2026-11-11-cross-domain')
ROOT=Path('runs/study_20261111_strict')
METHODS=('ours','evoprompt','gepa','promptbreeder')


def counters(folder,domain,include_infra=True):
    b=defaultdict(float)
    for p in (folder/'generator_api').rglob('attempt_*.json'):
        a=read_json(p);b['api_attempts']+=1;b['api_failed']+=a['status']=='failed'
    for p in (folder/'generator_api').rglob('response.json'):
        a=read_json(p)['response'];usage=a.get('usage',{})
        parts=p.relative_to(folder/'generator_api').parts
        final=parts[0] in ('test_final_regenerated','final_domain_prompt')
        phase='final_target' if final else 'train'
        if final and parts[0]=='test_final_regenerated' and parts[1]!=domain:phase='final_extra_analysis'
        b['api_successes']+=1
        for name,field in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]:
            b['api_'+name]+=usage.get(field,0);b[phase+'_api_'+name]+=usage.get(field,0)
    for p in (folder/'private/solver').rglob('response.json'):
        a=read_json(p);split=p.relative_to(folder/'private/solver').parts[1]
        control=split=='test' and p.relative_to(folder/'private/solver').parts[0]=='test_initial_shared'
        b[('control' if control else split)+'_solver_samples']+=1
        phase='control' if control else ('test' if split=='test' else 'train')
        b[phase+'_solver_input_tokens']+=a.get('prompt_tokens',0)
        b[phase+'_solver_output_tokens']+=a.get('completion_tokens',0)
        b[phase+'_solver_seconds']+=a.get('batch_seconds',0)/a.get('batch_size',1)
    # Validation contains only counters, never tasks or individual predictions.
    for p in (folder/'private/solver_usage').rglob('*.json'):
        a=read_json(p)
        b['val_solver_samples']+=a.get('sample_invocations',0)
        b['train_solver_input_tokens']+=a.get('prompt_tokens',0)
        b['train_solver_output_tokens']+=a.get('completion_tokens',0)
        b['train_solver_seconds']+=a.get('batch_seconds',0)
    retired=folder/'private/retired_validation_usage.json'
    if retired.exists():
        a=read_json(retired)['usage'];b['val_solver_samples']+=a.get('sample_invocations',0)
        b['train_solver_input_tokens']+=a.get('prompt_tokens',0)
        b['train_solver_output_tokens']+=a.get('completion_tokens',0)
        b['train_solver_seconds']+=a.get('batch_seconds',0)
    b['validation_queries']=len(list((folder/'private/validation_queries').glob('*.json')))
    if include_infra:
        for archive in (folder/'private').glob('infra_recovery_*'):
            for k,v in counters(archive,domain,False).items():b[k]+=v
    return dict(b)


def collect(item):
    method,domain=item;folder=(ROOT if method=='ours' else ROOT/method)/('fold_'+domain)
    final=read_json(folder/'final_results.json') if (folder/'final_results.json').exists() else None
    state=read_json(folder/'state.json') if (folder/'state.json').exists() else {}
    accuracy=(final['final']['held_out_accuracy'] if method=='ours' else final['held_out_accuracy']) if final else None
    interval=None
    if accuracy is not None:
        n=600;z=1.96;den=1+z*z/n
        mid=(accuracy+z*z/(2*n))/den
        radius=z*math.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/den
        interval=[mid-radius,mid+radius]
    return {'method':method,'domain':domain,'accuracy':accuracy,'wilson95':interval,
            'state':state,'result':final,'budget':counters(folder,domain)}

with ThreadPoolExecutor(max_workers=8) as pool:
    rows=list(pool.map(collect,[(m,d) for m in METHODS for d in DOMAINS]))
completed=sum(r['accuracy'] is not None for r in rows)
payload={'generated_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),
         'completed_folds':completed,'expected_folds':16,'rows':rows,'usd_cost':None}
lines=['# NLP 跨域 Prompt Agent 实验报告','',
       f'更新时间：{payload["generated_at"]}。完成最终测试 {completed}/16。',
       '', '正式协议：[PROTOCOL.md](PROTOCOL.md)。实现及失败记录：[轮次报告](rounds/0001/report.md)。',
       '', '冻结 Llama-3.1-8B-Instruct；DeepSeek-V4.1-Flash；四折独立；5次自修改/提案；seed=0。主终点为每折目标域600条test的accuracy，汇总四域宏平均。',
       '', '|方法|books|movies|electronics|kitchen|四域平均|','|---|---:|---:|---:|---:|---:|']
for method in METHODS:
    scores=[r['accuracy'] for r in rows if r['method']==method]
    mean=sum(scores)/4 if all(v is not None for v in scores) else None
    fmt=lambda value:'pending' if value is None else f'{value:.2%}'
    lines.append('|'+method+'|'+'|'.join(map(fmt,scores))+'|'+fmt(mean)+'|')
control_scores=[(r['result']['initial']['held_out_accuracy'] if r['result'] else None) for r in rows if r['method']=='ours']
control_mean=sum(control_scores)/4 if all(v is not None for v in control_scores) else None
fmt=lambda value:'pending' if value is None else f'{value:.2%}'
lines.append('|共享General对照（0目标示例）|'+'|'.join(map(fmt,control_scores))+'|'+fmt(control_mean)+'|')
lines+=['','逐域95% Wilson区间保存在 results.json；不代表不同训练seed的不确定性，也不是显著性结论。',
        '', '|方法|opt推理|val推理|最终test推理|API成功/失败|已记录API输入token|已记录API输出token|',
        '|---|---:|---:|---:|---:|---:|---:|']
totals={}
for method in METHODS:
    b=defaultdict(float)
    for row in rows:
        if row['method']==method:
            for k,v in row['budget'].items():b[k]+=v
    totals[method]=b
    fields=('opt_solver_samples','val_solver_samples','test_solver_samples')
    lines.append('|'+method+'|'+'|'.join(str(int(b[k])) for k in fields)+f'|{int(b["api_successes"])}/{int(b["api_failed"])}|{int(b["api_input_tokens"])}|{int(b["api_output_tokens"])}|')
control=totals['ours']
lines+=['',f'共同General Prompt control的额外solver样本：{int(control["control_solver_samples"])}，近似推理秒数：{control["control_solver_seconds"]:.1f}；未计入上表方法主test列。ours的Slurm占用包含这部分共享对照。']
lines+=['', '|方法|训练API输入/输出token|目标最终生成API输入/输出token|额外分析生成输入/输出token|训练Llama输入/输出token|训练/测试推理秒*|', '|---|---:|---:|---:|---:|---:|']
for method,b in totals.items():
    pair=lambda prefix:f'{int(b[prefix+"_input_tokens"])}/{int(b[prefix+"_output_tokens"])}'
    lines.append(f'|{method}|{pair("train_api")}|{pair("final_target_api")}|{pair("final_extra_analysis_api")}|{pair("train_solver")}|{b["train_solver_seconds"]:.1f}/{b["test_solver_seconds"]:.1f}|')
lines+=['','*opt/test秒数由每样本batch计时分摊，含记录写盘漂移，是近似值；val保存的是独立batch总计时。Slurm占用时间另计，包含加载、API等待和磁盘I/O；共享限流/协调影响占用，不能把它当作算法固有单任务延迟。中断前未保存的推理/失败API token未知，日志统计不是完整账单。',
        '', '每方法每折预算：6×3×(210 opt+99 val)=5,562次逻辑候选推理。重试/中断重算单列实际调用。相同候选预算不表示相同token/总费用。API美元费用=(输入token×实际输入单价+输出token×实际输出单价)/10^6；部署/GPU单价未知，USD=unknown。共同固定General Prompt历史单次生成开销不计入本次新增量。',
        '', 'Ours逐轮源域选择记录（仅host可见的val聚合分数）：', '', '|目标域|轮次|候选val均值|保留|结果|', '|---|---:|---:|---|---|']
for row in rows:
    if row['method']!='ours':continue
    for h in row['state'].get('history',[]):
        score=h.get('candidate_validation');score=f'{score["mean_accuracy"]:.2%}' if score else '未评估'
        lines.append(f'|{row["domain"]}|{h["iteration"]}|{score}|{h["accepted"]}|{h["reason"]}|')
lines+=['', '数据边界：学习只见源域opt；val任务/标签/预测不保存或提供给agent，聚合分数仅供host选择。策略冻结后，每方法同样获得3条固定、无标签的目标opt任务输入，并仅生成一次目标prompt。全部学习完成且所有prompt写入冻结清单后才允许test。初始general对照也仅在最终阶段测。',
        '', '算法定位：EvoPrompt-GA、GEPA-opt-Pareto、PromptBreeder是受预算和数据边界约束的适配，不能标为原论文默认配置复现。GA/PB以opt fitness训练；GEPA Pareto向量也来自opt；三者val仅选最终prompt。GEPA未实现minibatch gate/merge；PromptBreeder为一阶mutation/hypermutation子集，最终适配继承选中个体的mutation prompt；种群3的小预算限制应纳入解读。',
        '', 'Ours优化skill、memory policy和内容，最终重新生成prompt；baseline优化源域通用prompt，最后给予相同目标opt输入进行一次domain适配。性能差异不能单独归因于memory。需要skill-only、memory-only、固定策略、多seed和更大预算消融才能支持更强结论；本次未运行这些实验。',
        '', '四方法均只测每折目标域，各2,400条，共9,600条主测试。另在ours最终测试作业内执行共享general control，每域600共2,400条，单列控制成本。计划最终测试总计12,000条；不测源域test。',
        '', '四域都是情感分类，只考察domain transfer。val适应性用于选择存在选择偏差。标签由评分派生，可能与文本情感不完全一致。历史项目已有test观察，不能宣称全新盲测；本次学习不使用历史结果。',
        '', '原论文：[EvoPrompt](https://github.com/beeevita/EvoPrompt)、[GEPA](https://arxiv.org/html/2507.19457v2)、[PromptBreeder](https://arxiv.org/abs/2309.16797)。']
# Previously run, superseded protocols are engineering overhead, never primary scores.
pilot_folders=[]
for root in map(Path,('runs/study_20261111','runs/study_20261111_corrected')):
    pilot_folders += [(f,f.name.removeprefix('fold_')) for f in [*root.glob('fold_*'),*root.glob('*/fold_*')] if f.is_dir()]
with ThreadPoolExecutor(max_workers=8) as pool:
    pilot_budgets=list(pool.map(lambda x:counters(*x),pilot_folders))
pilot=defaultdict(float)
for b in pilot_budgets:
    for k,v in b.items():pilot[k]+=v
payload['pilot_overhead']=dict(pilot)
lines+=['', f'工程pilot额外开销：API输入{int(pilot["api_input_tokens"])}、输出{int(pilot["api_output_tokens"])} token；已记录solver样本{int(sum(pilot[k] for k in ("opt_solver_samples","val_solver_samples","test_solver_samples")))}。这些试跑均未执行test，不纳入主表；因接口修正和用户明确的数据边界要求被替代。历史val逐样本缓存已清理，保留聚合预算与分数；原始数据文件未修改。']
if (REPORT/'jobs.json').is_file():
    jobs=read_json(REPORT/'jobs.json')
    ids=[j for values in jobs.values() for j in values]
    try:
        result=subprocess.run(['sacct','-X','-P','-j',','.join(ids),'--format=JobID,State,ElapsedRaw,AllocTRES'],capture_output=True,text=True,timeout=30)
        if result.returncode:raise RuntimeError('sacct failed')
        accounting = REPORT/'rounds/0001/evidence/slurm-accounting.psv'
        accounting.parent.mkdir(parents=True, exist_ok=True)
        accounting.write_text(result.stdout)
        allocated=defaultdict(int)
        for line in result.stdout.splitlines()[1:]:
            fields=line.split('|')
            if len(fields)<4 or '_' not in fields[0] or not fields[3]:continue
            job,index=fields[0].split('_',1)
            if not index.isdigit() or int(index)>=16:continue
            method='pilot' if job in jobs['pilot_jobs'] else METHODS[int(index)//4]
            allocated[method]+=int(fields[2] or 0)
        payload['allocated_gpu_seconds']=dict(allocated)
        lines+=['', '|方法|GPU占用小时|','|---|---:|']
        for method in (*METHODS,'pilot'):lines.append(f'|{method}|{allocated[method]/3600:.3f}|')
    except Exception as exc:payload['accounting_error']=type(exc).__name__
if completed==16:
    means={m:sum(r['accuracy'] for r in rows if r['method']==m)/4 for m in METHODS}
    lines+=['', '观察结果：'+'；'.join(f'ours相对{m}差{100*(means["ours"]-means[m]):+.2f}个百分点' for m in METHODS[1:])+'。仅限此seed和预算。']
else:lines+=['', '状态：尚未全部完成；pending不是0分，当前不能给出完整排名或提升结论。']
diagnostic=REPORT/'rounds/0001/evidence/kitchen-format-diagnostic.json'
if diagnostic.exists():payload['posthoc_format_diagnostic']=read_json(diagnostic)
if (REPORT/'rounds/0001/evidence/integrity.json').exists():payload['integrity_check']=read_json(REPORT/'rounds/0001/evidence/integrity.json')['passed']
lines+=['','baseline元数据更正：旧protocol.json transfer字段为历史直迁移描述；实际部署为一次冻结后目标域适配，见final_domain_prompt原始请求、冻结hash及deployment_protocol_addendum.json。']
analysis=REPORT/'ANALYSIS.md'
if analysis.exists():lines+=['',analysis.read_text()]
figure=REPORT/'figures/results_budget.png'
if figure.exists():lines+=['','![最终准确率与已记录API用量](figures/results_budget.png)','[图表PDF](figures/results_budget.pdf)']
atomic_json(REPORT/'results.json',payload)
(REPORT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(f'Report updated: {completed}/16 final evaluations',flush=True)
