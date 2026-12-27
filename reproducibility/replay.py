"""Codex | Independent CPU replay of binary end points, latency, multiplicity and parser sensitivity."""
from pathlib import Path
import json,hashlib,math,sys,csv
import numpy as np
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise ValueError(msg)
def close(x,y,key):
    check(np.shape(x)==np.shape(y) and np.allclose(x,y,rtol=0,atol=1e-12),(key,x,y))
def rng(key):
    token=int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'big')
    return np.random.default_rng((20261211+token)%(2**32))
def ci(v,key,events=None):
    v=np.asarray(v,dtype=float)
    if events is None:
        idx=rng(key).integers(len(v),size=(100000,len(v)))
        a=v[idx].mean(1)
    else:
        unique=sorted(set(events))
        counts=np.array([events.count(e) for e in unique])
        sums=np.array([sum(x for x,y in zip(v,events) if y==e) for e in unique])
        idx=rng(key+'event').integers(len(unique),size=(100000,len(unique)))
        a=sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
    return np.quantile(a,[0.025,0.975]).tolist()
def exact_p(pos,neg):
    n=pos+neg
    return min(1.,2*sum(math.comb(n,i) for i in range(min(pos,neg)+1))/2**n)
def holm(ps):
    result={};prior=0
    for j,k in enumerate(sorted(ps,key=ps.get)):
        prior=max(prior,min(1.,(len(ps)-j)*ps[k]))
        result[k]=prior
    return result
def endpoints(r,policy):
    accepted={'original':r['valid'],'consistent':r['valid'] and not r['ambiguous'],'one_candidate':r['valid'] and r['kind']!='multiple_candidates','single':r['kind'] in ('literal','fence'),'literal':r['kind']=='literal'}[policy]
    return {'exact':int(accepted and r['exact']),'format_valid':int(accepted),
            'observed_overcommit':int(accepted and r['over'] is True),
            'overcommit_or_invalid':int(not accepted or r['over'] is True),'seconds':r['seconds']}
def paired(A,B,name,metric,policy='original'):
    ids=sorted(A);check(ids==sorted(B),name)
    check(all((A[i]['event'],A[i]['ref'])==(B[i]['event'],B[i]['ref']) for i in ids),name)
    events=[A[i]['event'] for i in ids]
    diff=np.array([endpoints(B[i],policy)[metric]-endpoints(A[i],policy)[metric] for i in ids])
    res={'difference':float(diff.mean()),'paired_bootstrap_95_ci':ci(diff,name+metric)}
    if metric!='seconds':
        p,n=int(sum(diff>0)),int(sum(diff<0))
        res.update(second_one_first_zero=p,second_zero_first_one=n,exact_mcnemar_p=exact_p(p,n))
    if policy=='original':res['event_cluster_95_ci_sensitivity']=ci(diff,name+metric,events)
    return res
def main():
    inputs=json.loads((ROOT/'cases.json').read_text(encoding='utf-8'))
    refs=json.loads((ROOT/'reference.json').read_text(encoding='utf-8'))
    groups=defaultdict(dict)
    for r in inputs['records']:
        q=r['pred']
        check(r['valid']==(q is not None)==(r['kind']!='invalid'),r['id'])
        check((q==r['ref'])==r['exact'] and r['over']==(not set(r['ref'])<=set(q) if q is not None else None),r['id'])
        check(r['id'] not in groups[r['group']],r['id'])
        groups[r['group']][r['id']]=r
    check(len(inputs['records'])==352 and len(groups)==20,'coverage')
    summary={}
    for label,g in groups.items():
        truth=refs['groups'][label];rows=list(g.values())
        m=dict(n=len(rows),total_seconds=sum(x['seconds'] for x in rows),peak_allocated_gib=max(x['peak'] for x in rows)/2**30,
               token_limit_count=sum(bool(x['limit']) for x in rows),mean_generated_tokens=np.mean([x['tokens'] for x in rows]).item())
        for k,metric in zip(('exact_count','format_valid_count','overcommit_count','overcommit_or_invalid_count'),('exact','format_valid','observed_overcommit','overcommit_or_invalid')):
            m[k]=sum(endpoints(x,'original')[metric] for x in rows)
        if label.startswith('engine_'):m['legacy_exact_count']=sum(x['legacy_exact'] for x in rows)
        for k,v in m.items():close(v,truth[k],(label,k))
        m['formats']=dict(Counter(r['kind'] for r in rows))
        for pol in ('consistent','one_candidate','single','literal'):m[pol+'_exact']=sum(endpoints(r,pol)['exact'] for r in rows)
        summary[label]=m
    pairs={};primary=[]
    for model in ('qwen','r1'):
        for task,first,second in [('task1','task1/M1_direct_rag','task1_narrative/M4_legacy_narrative_prefill'),
                 ('task1','task1/M2_prompt_cot','task1_narrative/M4_legacy_narrative_prefill'),
                 ('task2','task2_text/B1_text_vanilla_rag','task2/B4_engine_physical'),
                 ('raw','raw/raw_direct','raw/raw_ledger_engine')]:
            label='/'.join((model,task,second.split('/')[1]+'_minus_'+first.split('/')[1]))
            pairs[label]=(model+'/'+first,model+'/'+second)
            primary.append(label)
        pairs[model+'/task1/narrative_minus_initial_json_variant']=(model+'/task1/M4_tree_case_prefill',model+'/task1_narrative/M4_legacy_narrative_prefill')
        pairs[model+'/task2/same_graph_constraints_prefill_minus_direct']=(model+'/task2/B1_vanilla_rag',model+'/task2/B4_engine_physical')
    for k in list(groups):
        if k.startswith('qwen/'):pairs['r1_minus_'+k]=(k,k.replace('qwen/','r1/',1))
    gold={c['name']:c for part in ['primary_paired_comparisons','secondary_same_input_comparisons','cross_model_exploratory_comparisons'] for c in refs[part]}
    check(len(pairs)==21 and set(pairs)==set(gold) and set(primary)=={c['name'] for c in refs['primary_paired_comparisons']},'pairs')
    metrics=('exact','format_valid','observed_overcommit','overcommit_or_invalid','seconds')
    output={}
    for label,(a,b) in pairs.items():
        ref=gold[label]
        check(sorted(groups[a])==ref['paired_ids'] and len(groups[a])==ref['n'],label)
        speed=summary[a]['total_seconds']/summary[b]['total_seconds']
        close(speed,ref['mean_latency_speedup_first_over_second'],label)
        out={'first':a,'second':b,'speedup':speed}
        for m in metrics:
            q=paired(groups[a],groups[b],label,m)
            for k,v in q.items():close(v,ref['metrics'][m][k],(label,m,k))
            out[m]=q
        output[label]=out
    for m in metrics[:-1]:
        adj=holm({k:output[k][m]['exact_mcnemar_p'] for k in primary})
        for k,x in adj.items():
            close(x,gold[k]['metrics'][m]['holm_p_8_primary_comparisons'],(k,m))
            output[k][m]['holm']=x
    policies={}
    for pol in ('original','consistent','one_candidate','single','literal'):
        tmp={}
        for k in primary:
            a,b=pairs[k]
            v=output[k]['exact'].copy() if pol=='original' else paired(groups[a],groups[b],k,'exact',pol)
            col='exact_count' if pol=='original' else pol+'_exact'
            v.update(first_count=summary[a][col],second_count=summary[b][col],n=summary[a]['n'])
            tmp[k]=v
        for k,x in holm({k:q['exact_mcnemar_p'] for k,q in tmp.items()}).items():tmp[k]['holm']=x
        policies[pol]=tmp
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
    obj=dict(author='Codex',formats=Counter(r['kind'] for r in inputs['records']),groups=summary,paired=output,parser_sensitivity=policies)
    (dest/'replay.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')
    with (dest/'sensitivity.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['policy','contrast','n','baseline','treatment','diff_pp','ci_low_pp','ci_high_pp','exact_p','holm8'])
        for pol,stats in policies.items():
            for k,v in stats.items():
                w.writerow([pol,k,v['n'],v['first_count'],v['second_count'],v['difference']*100,*[x*100 for x in v['paired_bootstrap_95_ci']],v['exact_mcnemar_p'],v['holm']])
    print('PASS',len(groups),'groups',len(output),'contrasts,',len(output)*len(metrics),'paired metrics, 32 original adjusted p-values')
    for k in primary:
        print(k[:23],[(a[k]['first_count'],a[k]['second_count'],round(a[k]['holm'],5)) for a in policies.values()])
if __name__=='__main__':main()
