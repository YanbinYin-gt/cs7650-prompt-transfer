"""Summarize actual v2 evidence, keeping historical baselines and budgets separate."""
import argparse
import re
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from prompt_evolver.storage import read_json,atomic_json,now
from prompt_evolver.data import DOMAINS

p=argparse.ArgumentParser();p.add_argument('--config',default='configs/study_v2.json');a=p.parse_args()
c=read_json(a.config);root=Path(c['run_dir']);report=Path('reports/rsi/2026-11-11-cross-domain')
result={'time':now(),'config':c,'test_kind':'exploratory_reassessment_after_v1_test_observed',
        'primary_checkpoint':10,'baseline_rerun':False,'checkpoints':{},'budgets':{}}
for i in c['checkpoint_iterations']:
    scores={}
    for d in DOMAINS:
        path=root/('fold_'+d)/'checkpoint_test_results.json'
        if path.exists():scores[d]=read_json(path)[str(i)]['accuracy_by_domain'][d]
    result['checkpoints'][str(i)]={'accuracy_by_domain':scores,
        'macro_accuracy':sum(scores.values())/4 if len(scores)==4 else None}
solver_groups={}
for d in DOMAINS:
    cache=root/('fold_'+d)/'private/solver';items=[]
    if cache.exists():
        for stage in cache.iterdir():
            if not stage.is_dir():continue
            for split in ('opt','test'):
                folder=stage/split
                if not folder.is_dir():continue
                for domain in folder.iterdir():
                    if not domain.is_dir():continue
                    # The cache layout is fixed; avoid recursively stat-ing every
                    # sample directory several times on the parallel filesystem.
                    items.extend((stage.name,split,domain/name/'response.json') for name in os.listdir(domain))
    def read_solver(item):
        stage,split,path=item
        try:u=read_json(path)
        except FileNotFoundError:return None
        return stage,split,u.get('prompt_tokens',0),u.get('completion_tokens',0)
    groups={}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for row in pool.map(read_solver,items):
            if row is None:continue
            stage,split,ti,to=row
            stats=groups.setdefault((stage,split),{'n':0,'input_tokens':0,'output_tokens':0})
            stats['n']+=1;stats['input_tokens']+=ti;stats['output_tokens']+=to
    solver_groups[d]=groups
for d in DOMAINS:
    fold=root/('fold_'+d);budget={'completed_rounds':0,'accepted_rounds':0,'failed_round_attempts':len(list((fold/'rounds').glob('*/attempts/*/failure.json'))),
        'api_success':0,'api_failed_attempts':0,'known_input_tokens':0,'known_output_tokens':0,
        'opt_solver_samples':sum(v['n'] for (stage,split),v in solver_groups[d].items() if split=='opt'),
        'test_solver_samples':sum(v['n'] for (stage,split),v in solver_groups[d].items() if split=='test'),
        'val_solver_samples':0,'known_llama_input_tokens':0,'known_llama_output_tokens':0,
        'memory_maintenance_failed_rounds':len(list((fold/'rounds').glob('*/memory_maintenance_failure.json'))),
        'transactional_memory_commits':len(list((fold/'memory_encodings').glob('*/commit.json'))),'usd':None}
    state=fold/'state.json'
    if state.exists():
        history=read_json(state)['history'];budget['completed_rounds']=len(history);budget['accepted_rounds']=sum(h['accepted'] for h in history)
    for api in [fold/'generator_api',fold/'private/deployment/generator_api']:
        for path in api.rglob('response.json'):
            u=read_json(path)['response'].get('usage',{});budget['api_success']+=1
            budget['known_input_tokens']+=u.get('prompt_tokens',0);budget['known_output_tokens']+=u.get('completion_tokens',0)
        for path in api.rglob('attempt_*.json'):
            r=read_json(path)
            if r.get('status')=='failed':
                budget['api_failed_attempts']+=1;u=r.get('usage',{})
                budget['known_input_tokens']+=u.get('prompt_tokens',0);budget['known_output_tokens']+=u.get('completion_tokens',0)
    budget['known_llama_input_tokens']+=sum(v['input_tokens'] for v in solver_groups[d].values())
    budget['known_llama_output_tokens']+=sum(v['output_tokens'] for v in solver_groups[d].values())
    for path in (fold/'private/solver_usage').rglob('*.json'):
        u=read_json(path);budget['val_solver_samples']+=u.get('sample_invocations',0)
        budget['known_llama_input_tokens']+=u.get('prompt_tokens',0);budget['known_llama_output_tokens']+=u.get('completion_tokens',0)
    result['budgets'][d]=budget
# Reconstruct cumulative source budgets through each logical checkpoint; the
# private deployment generation for that checkpoint is charged separately.
result['checkpoint_budgets']={}
for checkpoint in c['checkpoint_iterations']:
    counts={'source_api_input_tokens':0,'source_api_output_tokens':0,
            'deployment_api_input_tokens':0,'deployment_api_output_tokens':0,
            'source_opt_samples':0,'source_val_samples':0}
    for d in DOMAINS:
        fold=root/('fold_'+d)
        def included(stage):
            match=re.match(r'iteration_(\d+)',stage)
            return match is None or int(match[1])<=checkpoint
        for path in (fold/'generator_api').rglob('response.json'):
            if included(path.relative_to(fold/'generator_api').parts[0]):
                u=read_json(path)['response'].get('usage',{})
                counts['source_api_input_tokens']+=u.get('prompt_tokens',0)
                counts['source_api_output_tokens']+=u.get('completion_tokens',0)
        for path in (fold/'generator_api').rglob('attempt_*.json'):
            r=read_json(path)
            if r.get('status')=='failed' and included(path.relative_to(fold/'generator_api').parts[0]):
                u=r.get('usage',{})
                counts['source_api_input_tokens']+=u.get('prompt_tokens',0)
                counts['source_api_output_tokens']+=u.get('completion_tokens',0)
        for path in (fold/'private/deployment/generator_api'/f'checkpoint_{checkpoint:03}').rglob('response.json'):
            u=read_json(path)['response'].get('usage',{})
            counts['deployment_api_input_tokens']+=u.get('prompt_tokens',0)
            counts['deployment_api_output_tokens']+=u.get('completion_tokens',0)
        counts['source_opt_samples']+=sum(v['n'] for (stage,split),v in solver_groups[d].items() if split=='opt' and included(stage))
        for path in (fold/'private/solver_usage').rglob('*.json'):
            if included(path.relative_to(fold/'private/solver_usage').parts[0]):
                counts['source_val_samples']+=read_json(path).get('sample_invocations',0)
    result['checkpoint_budgets'][str(checkpoint)]=counts
pilot=Path('runs/study_v2');pilot_cost={'api_input_tokens':0,'api_output_tokens':0,'solver_samples':0,'test_samples':0}
for fold in pilot.glob('fold_*'):
    for path in (fold/'generator_api').rglob('response.json'):
        u=read_json(path)['response'].get('usage',{})
        pilot_cost['api_input_tokens']+=u.get('prompt_tokens',0);pilot_cost['api_output_tokens']+=u.get('completion_tokens',0)
    for stage in (fold/'private/solver').iterdir() if (fold/'private/solver').exists() else []:
        if not stage.is_dir():continue
        for split in ('opt','test'):
            parent=stage/split
            if parent.is_dir():
                for domain in parent.iterdir():
                    if domain.is_dir():
                        n=len(os.listdir(domain));pilot_cost['solver_samples']+=n
                        if split=='test':pilot_cost['test_samples']+=n
result['soft_constraint_engineering_pilot']=pilot_cost
appendix_data=report/'rounds/0002/evidence/budget-comparison.json'
if appendix_data.exists() and read_json(appendix_data).get('run_dir')==c['run_dir']:
    result['budget_comparison']=read_json(appendix_data)
    audit_path=report/'rounds/0002/evidence/integrity.json'
    replay_path=report/'rounds/0002/evidence/completed-replay.json'
    if audit_path.exists() and replay_path.exists():
        audit=read_json(audit_path);replay=read_json(replay_path)
        result['integrity']={'passed':all(x['passed'] for x in audit.values()),'folds':4,
            'checkpoint_evaluations':24,'strict_test_predictions':14400,
            'invalid_test_outputs':sum(sum(x['invalid_test_outputs'].values()) for x in audit.values()),
            'engineering_tests_passed':67,'completed_replay_new_model_calls':sum(x['new_teacher_calls']+x['new_solver_inferences'] for x in replay.values())}
atomic_json(report/'v2_results.json',result)
lines=['# Ours v2：10轮学习与第5–10轮快照结果','',f'更新时间：{datetime.fromisoformat(result["time"]).astimezone(ZoneInfo("America/New_York")).isoformat()}。',
       '', 'baseline保留v1结果，不重跑。第10轮为预定终点；第5–9轮仅作为附加曲线，不能按test选择最优轮。',
       '修改由已观察的v1 test故障启发，新test是探索性复评，不能声称新盲测。',
       '', '| Agent快照轮次 | Books | Movies | Electronics | Kitchen | 四域平均 |','|---|---:|---:|---:|---:|---:|']
fmt=lambda x:'尚未测试' if x is None else f'{100*x:.2f}%'
for i,r in result['checkpoints'].items():
    lines.append('| '+i+' | '+' | '.join(fmt(r['accuracy_by_domain'].get(d)) for d in DOMAINS)+' | '+fmt(r['macro_accuracy'])+' |')
lines+=['','## 实际新增预算','', '| 留出域 | 完成/接受轮次 | 失败attempt | API成功/失败 | 已记录输入/输出token | opt/val/test solver样本 |', '|---|---:|---:|---:|---:|---:|']
for d,b in result['budgets'].items():
    lines.append(f'| {d} | {b["completed_rounds"]}/{b["accepted_rounds"]} | {b["failed_round_attempts"]} | {b["api_success"]}/{b["api_failed_attempts"]} | {b["known_input_tokens"]}/{b["known_output_tokens"]} | {b["opt_solver_samples"]}/{b["val_solver_samples"]}/{b["test_solver_samples"]} |')
lines+=['','缺失usage的失败请求开销未知；实际USD单价未知。训练与部署的成功响应、已知失败usage均计入，不能把未知费用当0。',
        'ours v2采用10轮、三标签约束解码、格式校验与额外修复；baseline为旧5轮自由生成，预算和接口不同。不可宣称matched-budget或matched-interface比较。',
        '', '[框架与权限边界](FRAMEWORK_V2.md) · [历史baseline及v1正式结果](RESULTS.md) · [本轮记录](rounds/0002/report.md)']
lines+=['','## Solver与memory实际记录','',
        '| 留出域 | Llama已记录输入/输出token | memory维护失败轮数 | 事务提交收据（启用后） |',
        '|---|---:|---:|---:|']
for d,b in result['budgets'].items():
    lines.append(f'| {d} | {b["known_llama_input_tokens"]}/{b["known_llama_output_tokens"]} | {b["memory_maintenance_failed_rounds"]} | {b["transactional_memory_commits"]} |')
lines+=['','memory失败记录保留，不能宣称每次写入都成功；事务收据只统计启用事务机制后的调用，不等于所有历史store次数。',
        '四域均为情感分类，结论仅限跨域prompt生成，不证明通用prompt撰写能力。']
lines+=['','## 快照累计预算（四折合计）','',
        '| 快照 | 源域API输入/输出token | 该快照部署API输入/输出token | 源域opt/val样本 |',
        '|---|---:|---:|---:|']
for checkpoint,b in result['checkpoint_budgets'].items():
    lines.append(f'| {checkpoint} | {b["source_api_input_tokens"]}/{b["source_api_output_tokens"]} | {b["deployment_api_input_tokens"]}/{b["deployment_api_output_tokens"]} | {b["source_opt_samples"]}/{b["source_val_samples"]} |')
lines+=['','软约束工程pilot另计：'+str(pilot_cost)+'；两个固定接口opt回归额外1260条solver样本。这些试跑不含目标test。',
        '本表只显示已落盘开销；进行中快照的累计预算并不意味着该轮已完成。',
        '每个快照仅生成一个最终目标prompt（允许结构修复），因此快照差异也包含生成抽样噪声，不能单独解释为学习增益。']
(report/'V2_RESULTS.md').write_text('\n'.join(lines)+'\n')
print('Updated',report/'V2_RESULTS.md')

if all(x['macro_accuracy'] is not None for x in result['checkpoints'].values()):
    import subprocess,sys
    first=result['checkpoints']['5']['macro_accuracy'];last=result['checkpoints']['10']['macro_accuracy']
    delta=100*(last-first)
    with (report/'V2_RESULTS.md').open('a') as f:
        f.write(f'\n## 结果解读\n\n预定第10轮终点平均准确率为{100*last:.2f}%；相对第5轮的观察差值为{delta:+.2f}个百分点。'
                '这是一条单seed、每快照单次prompt生成的曲线，不能据此认定稳定的学习增益。\n\n')
        stalled=[d for d,b in result['budgets'].items() if b['accepted_rounds']==0]
        if stalled:
            f.write('没有修改提案被host接受的域：'+', '.join(stalled)+
                    '。这些域的skill/memory代码保留初始版本，经验内容仍可更新；不能声称所有域都实现了有效的Skill自修改。\n\n')
        f.write('旧baseline最高平均准确率为EvoPrompt的68.38%；与新终点的数值差为'
                f'{100*last-68.375:+.2f}个百分点。由于解码接口、预算和开发历史不同，这不是受控因果优势证据。\n')
    subprocess.run([sys.executable,'scripts/plot_checkpoints.py'],check=True)
    with (report/'V2_RESULTS.md').open('a') as f:
        f.write('\n![Checkpoint curves](figures/v2_checkpoint_curves.png)\n\n[图表PDF](figures/v2_checkpoint_curves.pdf)\n')

if (report/'V2_APPENDIX.md').exists() and all(x['macro_accuracy'] is not None for x in result['checkpoints'].values()):
    with (report/'V2_RESULTS.md').open('a') as f:f.write('\n'+(report/'V2_APPENDIX.md').read_text())
