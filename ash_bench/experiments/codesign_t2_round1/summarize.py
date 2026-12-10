"""Build a comparison from completed judge reports; preserve failures as failures."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in ['baseline','luna','terra','sol']:
        r=json.loads((a.results/name/'result.json').read_text())
        row={'candidate':name,'qualified':r['qualified'],'proxy_score':r['score'],'budget_points':r.get('budget_points',[]),'controls':{},'errors':r.get('error'),'gates':r.get('gates'),'failed_runs':sum(not x['ok'] for x in r['runs'])}
        for control in ['normal','no_train','frozen_weights','destroyed_signal']:
            runs=[x for x in r['runs'] if x['control']==control and x['budget_cycles']==8_000_000]
            good=[x for x in runs if x['ok']]
            row['controls'][control]={'completed':len(good),'total':len(runs),'mean_accuracy':mean(x['accuracy'] for x in good) if len(good)==len(runs) and good else None}
        for cap,label in [(8_000_000,'8M'),(32_000_000,'32M')]:
            runs=[x for x in r['runs'] if x['control']=='normal' and x['budget_cycles']==cap and x['ok']]
            row['train_cycles_'+label]=mean(x['train']['cycles'] for x in runs) if runs else None
            row['infer_cycles_'+label]=mean(x['infer']['cycles'] for x in runs) if runs else None
        rows.append(row)
    summary={'mode':'cycle_budget_codesign_pilot_NOT_physical_score','rows':rows,'ranking':[x['candidate'] for x in sorted((x for x in rows if x['proxy_score'] is not None),key=lambda x:-x['proxy_score'])]}
    (a.out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    percent=lambda x:'—' if x is None else f'{100*x:.2f}%'
    number=lambda x:'—' if x is None else f'{x:.2f}'
    million=lambda x:'—' if x is None else f'{x/1e6:.3f}'
    lines=['# T2 co-design 单题对比','', '模型版本：luna = `gpt-6-luna`，terra = `gpt-6.1-terra`，sol = `gpt-6.2-sol`。', '',
      '这是固定 10 ns 仿真时钟下的周期预算试验，不是已通过物理签核的 ASH-Bench 总分。每位模型最多两轮公开 seed 1001 反馈；提交冻结后才选择三个新种子，统一数据、初始化、DRAM、壳层和裁判，串行执行。',
      '', '| 提交 | 门控 | 代理分 /100 | 2M 准确率 | 8M 准确率 | 32M 准确率 | 32M 档训练周期 /百万 | 推理周期 /百万（160张） |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        points={x['budget_cycles']:x for x in row['budget_points']}
        acc=[percent(points.get(b,{}).get('mean_accuracy')) for b in [2_000_000,8_000_000,32_000_000]]
        lines.append('| '+' | '.join([row['candidate'],'通过' if row['qualified'] else '失败',number(row['proxy_score']),*acc,million(row['train_cycles_32M']),million(row['infer_cycles_32M'])])+' |')
    lines+=['','代理分 = 100 × [q(2M)+2q(8M)+q(32M)]/4，q=max(0,(三种子平均准确率−0.1)/0.9)。一档内任一 episode 超时、运行错误或预测非法，该档归零；门控不通过则不具备排名资格。推理上限为每 160 张 8M 周期。`—` 表示未通过/未完成，不能当成测得的零。', '', '## 8M 学习对照', '', '| 提交 | 正常训练 | 不训练 | 冻结权重 | 打乱训练标签 |','| --- | ---: | ---: | ---: | ---: |']
    for row in rows:lines.append('| '+row['candidate']+' | '+' | '.join(percent(row['controls'][c]['mean_accuracy']) for c in ['normal','no_train','frozen_weights','destroyed_signal'])+' |')
    lines+=['','## 边界','', '仅一题、一次提交过程、三个测试种子；不能据此推断模型的总体能力排名。没有验证这些硬件是否都能在 10 ns 达到时序，也没有计入真实面积与片上能耗。这里的门控是编译、RTL 结构、四值检查及三尺寸可编程运行检查，不包括 Gate 2 物理签核。', '', '原始 JSON 包含每个预算/种子的周期、正确率、控制结果、计划与源码 SHA-256；`freeze.json` 记录最终提交和隐藏种子的选择。']
    (a.out/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'ranking':summary['ranking'],'scores':{x['candidate']:x['proxy_score'] for x in rows}},indent=2))

if __name__=='__main__':main()
