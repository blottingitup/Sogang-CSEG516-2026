"""Run reproducible experiments on observed-sales replay; export metrics and figures."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inventory import ACTIONS, Costs, train, evaluate, greedy, rule_policy, tune_rules
from check_data import validate, diagnostics
from preprocess import START, TRAIN_END, VAL_END, END

METRICS = ['daily_cost','holding','shortage','ordering','mean_inventory','stockout_rate','fill_rate','unseen_state_rate']
SCENARIOS = {'normal': 1., 'stress_1.25x': 1.25, 'stress_1.5x': 1.5}


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    return (x.mean() if n else np.nan, t.ppf(.975, n-1)*x.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan)


def run(df, out, episodes, seeds, extended=False, validation_only=False):
    scale = validate(df)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output {out} is not empty. Use a new --out folder to prevent mixed results.')
    out.mkdir(parents=True, exist_ok=True)
    qdir, figs = out/'q_tables', out/'figures'
    qdir.mkdir(); figs.mkdir()
    parts = {k: df[df.split == k].reset_index(drop=True) for k in ['train','val','test']}
    def arr(split):
        p = parts[split]
        return p.demand.to_numpy(float), p.weekday.to_numpy(int)
    d, w = arr('train'); val, wv = arr('val')
    final_split = 'val' if validation_only else 'test'
    test, wt = arr(final_split)
    base = Costs()
    results, curves, trajectories, rule_params, coverage = [], [], [], [], []
    (out/'run_config.json').write_text(json.dumps(dict(episodes=episodes, seeds=seeds, extended=extended,
        evaluation_split=final_split, state_modes=['full','inventory'], horizon=28, alpha=.1, gamma=.95,
        scale=scale, store_id=str(df.store_id.iloc[0]), product_id=str(df.product_id.iloc[0]),
        study_start=str(START.date()), train_end_exclusive=str(TRAIN_END.date()),
        val_end_exclusive=str(VAL_END.date()), study_end=str(END.date()),
        demand_definition='observed_daily_sales_divided_by_train_mean'), indent=2))
    diagnostics(df, include_test=not validation_only).to_csv(out/'data_stats.csv', index=False)

    def record(exp, method, seed, policy, ds, ws, c, scenario, split, mode='full', visits=None, alpha=.1, gamma=.95):
        metrics, rows = evaluate(ds, ws, policy, c, 'full' if mode == 'baseline' else mode, visits)
        results.append(dict(experiment=exp, method=method, seed=seed, scenario=scenario, split=split,
            state_mode=mode, alpha=alpha, gamma=gamma, shortage_penalty=c.shortage, **metrics))
        if exp == 'main' and scenario == 'normal' and seed == seeds[0]:
            trajectories.extend(dict(method=method, date=parts[split].date.iloc[i], **r) for i,r in enumerate(rows))

    rules = tune_rules(val, wv, base)
    for method, p in rules.items():
        rule_params.append(dict(method=method, p1=p[0], p2=p[1]))
    for method in ['Random','Fixed','(s,S)']:
        for seed in (seeds if method == 'Random' else [seeds[0]]):
            for scenario, factor in SCENARIOS.items():
                record('main', method, seed, rule_policy(method,*rules.get(method,(0.,0.)),seed=seed),
                       test*factor, wt, base, scenario, final_split, 'baseline', alpha=np.nan, gamma=np.nan)

    configs = [(exp, alg, mode, .1, .95, 5.) for exp, mode in [('main','full'),('state_ablation','inventory')]
               for alg in ['Q-Learning','SARSA']]
    if extended:
        configs += [('alpha','Q-Learning','full',a,.95,5.) for a in [.03,.3]]
        configs += [('gamma','Q-Learning','full',.1,g,5.) for g in [.5,.99]]
        configs += [('penalty','Q-Learning','full',.1,.95,p) for p in [2.,10.]]
    for exp, alg, mode, alpha, gamma, penalty in configs:
        label = alg if exp == 'main' else f'{alg} inventory-only' if exp == 'state_ablation' else f'{alg} {exp}={dict(alpha=alpha,gamma=gamma,penalty=penalty)[exp]:g}'
        c = Costs(shortage=penalty)
        for seed in seeds:
            start = time.perf_counter()
            q, curve, visits = train(d,w,alg,seed,episodes=episodes,alpha=alpha,gamma=gamma,costs=c,state_mode=mode)
            name = f'{exp}_{alg}_{mode}_{alpha:g}_{gamma:g}_{penalty:g}_{seed}'
            np.save(qdir/f'{name}.npy',q); np.save(qdir/f'{name}_visits.npy',visits)
            coverage.append(dict(experiment=exp,method=label,seed=seed,state_mode=mode,
                state_coverage=(visits.sum(axis=-1)>0).mean(),state_action_coverage=(visits>0).mean(),updates=int(visits.sum())))
            curves.extend(dict(experiment=exp,method=label,seed=seed,episode=i+1,reward=r) for i,r in enumerate(curve))
            policy = greedy(q,visits)
            if exp in ('alpha','gamma'):
                record(exp,label,seed,policy,val,wv,c,'normal','val',mode,visits,alpha,gamma)
            elif exp == 'penalty':
                record(exp,label,seed,policy,test,wt,c,'normal',final_split,mode,visits,alpha,gamma)
            else:
                for scenario,factor in SCENARIOS.items():
                    record(exp,label,seed,policy,test*factor,wt,c,scenario,final_split,mode,visits,alpha,gamma)
            if extended and exp == 'main' and alg == 'Q-Learning':
                for e, l, ds, ws, split in [('alpha','Q-Learning alpha=0.1',val,wv,'val'),
                    ('gamma','Q-Learning gamma=0.95',val,wv,'val'),('penalty','Q-Learning penalty=5',test,wt,final_split)]:
                    record(e,l,seed,policy,ds,ws,c,'normal',split,mode,visits,alpha,gamma)
            print(f'{name}: {time.perf_counter()-start:.2f}s',flush=True)
    r,h = pd.DataFrame(results),pd.DataFrame(curves)
    r.to_csv(out/'metrics.csv',index=False); h.to_csv(out/'learning.csv',index=False)
    pd.DataFrame(rule_params).to_csv(out/'baseline_params.csv',index=False)
    pd.DataFrame(trajectories).to_csv(out/'trajectories.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    keys = ['experiment','method','scenario','split','state_mode','alpha','gamma','shortage_penalty']
    summary=[]
    for key,g in r.groupby(keys,sort=False,dropna=False):
        row=dict(zip(keys,key),n=len(g))
        for m in METRICS:
            row[m],row[m+'_ci95']=mean_ci(g[m])
        summary.append(row)
    s=pd.DataFrame(summary); s.to_csv(out/'summary.csv',index=False)
    pairs=[]
    for scenario in SCENARIOS:
        for alg in ['Q-Learning','SARSA']:
            a=r[(r.experiment=='main')&(r.method==alg)&(r.scenario==scenario)].set_index('seed').daily_cost
            b=r[(r.experiment=='state_ablation')&(r.method==alg+' inventory-only')&(r.scenario==scenario)].set_index('seed').daily_cost
            delta=b-a
            mu,ci=mean_ci(delta)
            pairs.append(dict(algorithm=alg,scenario=scenario,split=final_split,inventory_only_minus_full=mu,ci95_halfwidth=ci,n=len(delta)))
    pd.DataFrame(pairs).to_csv(out/'paired_state_ablation.csv',index=False)
    plot(df,h,s,figs,qdir,seeds[0],final_split)
    print(s.query("experiment=='main' and scenario=='normal'") [['method','daily_cost','daily_cost_ci95','fill_rate','unseen_state_rate']].to_string(index=False))


def plot(df,h,s,folder,qfolder,seed,split):
    def save(name):
        plt.tight_layout(); plt.savefig(folder/name,dpi=160); plt.close()
    def bars(z,filename,ylabel='Daily cost'):
        plt.figure(figsize=(9,4)); x=np.arange(len(z))
        plt.bar(x,z.daily_cost,yerr=z.daily_cost_ci95.fillna(0),capsize=4)
        plt.xticks(x,z.method,rotation=20,ha='right'); plt.ylabel(ylabel); save(filename)
    plt.figure(figsize=(10,4))
    shown = df[df.split != 'test'] if split=='val' else df
    plt.plot(pd.to_datetime(shown.date),shown.demand,label='Observed sales / train mean')
    plt.axvline(TRAIN_END,ls='--',label='Validation starts')
    if split=='test': plt.axvline(VAL_END,ls='--',label='Test starts')
    plt.legend(); plt.ylabel('Normalized sales'); save('01_demand.png')
    plt.figure(figsize=(8,4))
    for name,g in h[h.experiment=='main'].groupby('method'):
        p=g.pivot(index='episode',columns='seed',values='reward').rolling(50,min_periods=1).mean()
        m=p.mean(axis=1); ci=p.std(axis=1,ddof=1)*t.ppf(.975,p.shape[1]-1)/np.sqrt(p.shape[1]) if p.shape[1]>1 else m*0
        plt.plot(p.index,m,label=name); plt.fill_between(p.index.to_numpy(),(m-ci).to_numpy(),(m+ci).to_numpy(),alpha=.2)
    plt.legend(); plt.xlabel('Episode'); plt.ylabel('Reward per day (50-episode mean)'); save('02_learning.png')
    z=s.query("experiment=='main' and scenario=='normal'")
    bars(z,'03_cost.png',f'{split.capitalize()} daily cost')
    x=np.arange(len(z)); plt.figure(figsize=(8,4)); bottom=np.zeros(len(z))
    for m in ['holding','shortage','ordering']:
        plt.bar(x,z[m],bottom=bottom,label=m); bottom+=z[m].to_numpy()
    plt.xticks(x,z.method,rotation=15); plt.legend(); plt.ylabel('Daily cost'); save('04_breakdown.png')
    name=f'main_Q-Learning_full_0.1_0.95_5_{seed}'
    q=np.load(qfolder/f'{name}.npy'); v=np.load(qfolder/f'{name}_visits.npy')
    # Plot both weekday/weekend and depleted/non-depleted; mask unreachable/unvisited states.
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for depleted in [0,1]:
        for weekend in [0,1]:
            ax=axes[depleted,weekend]; qs=q[:,:,depleted,weekend,:]; vs=v[:,:,depleted,weekend,:]
            pol=ACTIONS[np.argmax(np.where(vs>0,qs,-np.inf),axis=-1)].T.copy(); pol[~(vs>0).any(axis=-1).T]=np.nan
            im=ax.imshow(pol,origin='lower',aspect='auto',vmin=0,vmax=3)
            ax.set(title=f'Depleted={depleted}, weekend={weekend}',xlabel='Inventory bin',ylabel='Previous sales bin')
    fig.colorbar(im,ax=axes,label='Order quantity (blank = unvisited state)'); fig.savefig(folder/'05_policy.png',dpi=160); plt.close(fig)
    a=s[(s.scenario=='normal') & (s.experiment.isin(['main','state_ablation'])) & s.method.str.contains('Learning|SARSA')]
    bars(a,'06_state_ablation.png',f'{split.capitalize()} daily cost')
    p=s.query("experiment=='penalty' and scenario=='normal'").sort_values('shortage_penalty')
    if len(p)>1:
        fig,ax=plt.subplots(figsize=(7,4)); ax.plot(p.shortage_penalty,p.mean_inventory,'o-',label='Mean inventory'); ax.set(xlabel='Shortage penalty',ylabel='Inventory')
        ax2=ax.twinx(); ax2.plot(p.shortage_penalty,p.fill_rate,'s--',label='Fill rate'); ax2.set_ylabel('Fill rate'); ax.legend(loc='upper left'); ax2.legend(loc='lower right'); save('07_penalty.png')
    for e,file,col in [('alpha','08_alpha.png','alpha'),('gamma','09_gamma.png','gamma')]:
        a=s[s.experiment==e].sort_values(col)
        if len(a)>1: bars(a,file,'Validation daily cost')
    plt.figure(figsize=(8,4))
    for name,g in s[s.experiment=='main'].groupby('method',sort=False):
        g=g.set_index('scenario').reindex(SCENARIOS)
        plt.plot(list(SCENARIOS.values()),g.fill_rate,'o-',label=name)
    plt.xlabel('Demand multiplier'); plt.ylabel('Fill rate'); plt.legend(); save('10_robustness.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/processed.csv'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--episodes',type=int,default=2000)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4])
    p.add_argument('--extended',action='store_true')
    p.add_argument('--validation-only',action='store_true',help='Do not evaluate policies on test dates')
    a=p.parse_args()
    if a.episodes<=0 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:
        p.error('positive episodes and unique nonnegative seeds required')
    run(pd.read_csv(a.data),a.out,a.episodes,a.seeds,a.extended,a.validation_only)

if __name__=='__main__': main()
