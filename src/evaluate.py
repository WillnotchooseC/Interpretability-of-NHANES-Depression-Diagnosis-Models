"""Offline analysis of newly generated outputs. No call to an external judge."""
import argparse
import json
import statistics
from data import RUNS, load, require, save, question_order
from inference import parse_output
from run import ORDERS, name

SPLITS = ('overall','seen','unseen')
ARMS = ('fewshot', 'graphrag')
REGIMES = ('mixed', 'progressive')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def annotations(stage):
    test = load('test')
    rows = []
    if stage == 'decomposition':
        for regime in REGIMES:
            for rep in range(1,4):
                preds = read(RUNS / regime / f'decomposition-{rep}.json')
                require(len(preds)==200, 'Incomplete predictions')
                for i,(sample,pred) in enumerate(zip(test,preds)):
                    reference = [q.sub_question for q in parse_output(sample['output'])]
                    hypothesis = [q.sub_question for q in parse_output(pred)]
                    rows.append(dict(method=regime,rep=rep,idx=i,question=sample['input'],
                                reference=reference,prediction=hypothesis,
                                covered=[None]*len(reference),grounded=[None]*len(hypothesis)))
    else:
        for arm in ARMS:
            for rep,seed in enumerate(ORDERS,1):
                preds = read(RUNS / arm / ('answers-'+name(seed)+'.json'))
                require([r['idx'] for r in preds]==list(range(200)), 'Answer order mismatch')
                for i,(sample,pred) in enumerate(zip(test,preds)):
                    rows.append(dict(method=arm,rep=rep,idx=i,question=sample['input'],
                                reference=sample['gold_answer'],prediction=pred['answer'],correct=None))
    return rows


def paired(a,b):
    from scipy.stats import wilcoxon
    return 1.0 if a==b else float(wilcoxon(a,b,zero_method='wilcox').pvalue)


def score_labels(stage):
    import numpy as np
    truth = annotations(stage)
    labels = read(RUNS / f'{stage}-labels.json')
    require(len(labels)==len(truth),'Incorrect number of labels')
    mat = {}
    for expected, row in zip(truth, labels):
        for k in ('method','rep','idx','question','reference','prediction'):
            require(expected[k]==row[k], f'Annotation changed {k}')
        if stage=='decomposition':
            for k in ('covered','grounded'):
                require(len(row[k])==len(expected[k]) and all(type(z) is bool for z in row[k]),
                        f'Missing {k} judgments')
            cov,gr = row['covered'],row['grounded']
            require(bool(cov),'Empty reference')
            vals=[sum(cov)/len(cov),float(all(cov)),(len(gr)-sum(gr))/len(gr) if gr else 0.]
        else:
            require(type(row['correct']) is bool,'Missing correctness judgment')
            vals=[float(row['correct'])]
        mat.setdefault(row['method'],{}).setdefault(row['idx'],[]).append(vals)
    methods = REGIMES if stage=='decomposition' else ARMS
    mm = np.array([[mat[m][i] for i in range(200)] for m in methods],float)*100
    test=load('test')
    for split in SPLITS:
        idx=[i for i,r in enumerate(test) if split=='overall' or r['split']==split]
        obs=mm[:,idx,:,:]
        point=obs.mean(axis=2)
        print(split,methods, 'question means (%)',point.mean(axis=1).round(3).tolist())
        if stage=='decomposition':
            d=point[1]-point[0]
            rng=np.random.default_rng(20260911)
            draws=np.stack([d[rng.integers(0,len(idx),size=(100,len(idx)))].mean(axis=1) for _ in range(100)])
            print('Paired delta, 95% bootstrap interval (recall, full coverage, unsupported):',
                  np.percentile(draws.reshape(-1,3),[2.5,97.5],axis=0).round(3).tolist())
        else:
            print('SD across orders',obs.mean(axis=1).std(axis=1,ddof=1).round(3).tolist())
            print('Paired Wilcoxon p',paired(point[0,:,0].tolist(),point[1,:,0].tolist()))


def query_metrics():
    test=load('test')
    measurements={}
    for arm in ARMS:
        by_order=[]
        for seed in ORDERS:
            rows=read(RUNS / arm / (name(seed)+'.json'))
            require([r['idx'] for r in rows]==question_order(seed),'Unexpected retrieval order')
            require(all(r['split']==test[r['idx']]['split'] for r in rows),'Split mismatch')
            by_order.append(sorted(rows,key=lambda r:r['idx']))
        for split in SPLITS:
            series=[]
            for rows in by_order:
                subset=[r for r in rows if split=='overall' or r['split']==split]
                flags=[s['exec_success'] for r in subset for s in r['steps']]
                require(bool(flags) and all(type(b) is bool for b in flags),'Missing query result')
                scores=[float(r['row_containment'] or 0) for r in subset]
                series.append((100*flags.count(False)/len(flags),100*statistics.mean(scores)))
            for label,values in zip(('failure per step','row containment diagnostic'),zip(*series)):
                print(split,arm,label,'%.3f +/- %.3f %%' % (statistics.mean(values),statistics.stdev(values)))
            measurements[arm,split]=[statistics.mean(float(run[i]['row_containment'] or 0) for run in by_order)
                for i,s in enumerate(test) if split=='overall' or s['split']==split]
    for split in SPLITS:
        print(split,'paired diagnostic p',paired(*(measurements[arm,split] for arm in ARMS)))
    rescue=RUNS/'rescue/original.json'
    if rescue.is_file():
        steps=[s for row in read(rescue) for s in row['steps']]
        for k in ('rescue_triggered','post_rescue_triggered'):
            print(k, sum(bool(s.get(k)) for s in steps), 'of',len(steps))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('queries','export','score'))
    ap.add_argument('stage',nargs='?',choices=('decomposition','answers'))
    args=ap.parse_args()
    if args.action=='queries':
        query_metrics()
    elif args.stage is None:
        ap.error('Provide decomposition or answers.')
    elif args.action=='export':
        path=RUNS / f'{args.stage}-labels.json'
        save(path,annotations(args.stage))
        print('Fill the null judgments in',path)
    else:
        score_labels(args.stage)
