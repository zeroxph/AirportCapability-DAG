"""Codex | Separate audit of the six legacy Task 1 contrasts."""
import itertools,json,hashlib,re,sys
from pathlib import Path
from replay import ci,holm,check,close,exact_p,ROOT,np
def prepare(src):
    p=src/'prefill_validation_results_20261116.json'
    d=json.loads(p.read_text(encoding='utf-8'))
    q=src/'experiments/bidirectional_eval_20261211/consolidated_metrics_with_ci.json'
    refs=json.loads(q.read_text(encoding='utf-8'))
    obj={'hashes':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (p,q)},'vram':d['peak_vram_mb'],
        'groups':{m:[{k:r[k] for k in ['query_id','ref_states','pred_states','seconds','exact','malformed','overcommitted']} for r in rows] for m,rows in d['task1_multi_source_synthesis']['details'].items()},
        'comparisons':[r for r in refs['within_protocol_pairs'] if r['family']=='r2_task1']}
    with (ROOT/'history.json').open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)
def run():
    data=json.loads((ROOT/'history.json').read_text(encoding='utf-8'))
    rows={m:{v['query_id']:v for v in group} for m,group in data['groups'].items()}
    check(len(rows)==4 and all(len(g)==24 for g in rows.values()),'groups')
    tbl=[l for l in next((ROOT/'tables').glob('table2*')).read_text(encoding='utf-8').splitlines() if '320' in l and 'GiB' in l]
    check(len(tbl)==4,'table2')
    for line,(m,g) in zip(tbl,rows.items()):
        for x in g.values():
            check(not x['malformed'] and x['exact']==(set(x['pred_states'])==set(x['ref_states'])) and x['overcommitted']==(not set(x['ref_states'])<=set(x['pred_states'])),m)
        vals=[sum(r['exact'] for r in g.values()),24,sum(r['overcommitted'] for r in g.values())]
        check(re.findall(r'\d+/24',line)==[str(v)+'/24' for v in vals],m)
        check(f"{sum(r['seconds'] for r in g.values()):.1f}" in line and f"{data['vram']/1024:.2f}" in line,m)
    out={};ps={}
    for a,b in itertools.combinations(rows,2):
        A,B=rows[a],rows[b];ids=sorted(A)
        check(ids==sorted(B) and all(A[i]['ref_states']==B[i]['ref_states'] for i in ids),a)
        x=np.array([int(B[i]['exact'])-int(A[i]['exact']) for i in ids])
        op=np.mean([int(B[i]['overcommitted'])-int(A[i]['overcommitted']) for i in ids])
        speed=sum(r['seconds'] for r in A.values())/sum(r['seconds'] for r in B.values())
        key=b+'_minus_'+a
        ps[key]=exact_p(int((x>0).sum()),int((x<0).sum()))
        values=dict(diff=float(x.mean()),ci=ci(x,'r2_task1'+a+b+'strict_exact'),exact_p=ps[key],over=float(op),speed=speed)
        out[key]=values
    adj=holm(ps)
    for ref in data['comparisons']:
        key=ref['second']+'_minus_'+ref['first'];v=out[key]
        v['holm']=adj[key];expected=ref['metrics']['strict_exact']
        close([v['diff'],*v['ci'],v['exact_p'],v['holm'],v['over']],[expected['difference'],*expected['paired_bootstrap_95_ci'],expected['exact_mcnemar_two_sided_p'],expected['holm_p_within_family'],ref['metrics']['overcommit']['difference']],key)
    check(len(data['comparisons'])==len(out)==6,'contrasts')
    txt=[l for l in next((ROOT/'tables').glob('table5*')).read_text(encoding='utf-8').splitlines() if '320-tok' in l]
    check(len(txt)==2,'printed rows')
    for i,k in enumerate(list(rows)[:2]):
        v=out['M4_tree_case_prefill_minus_'+k]
        line=txt[i]
        for q in [v['diff'],*v['ci'],v['over']]:check(f'{q*100:+.1f}' in line,line)
        for q in [v['exact_p'],v['holm']]:
            token=f'{q:.4f}'
            if q<.0001:
                mant,expo=f'{q:.2e}'.split('e')
                token=mant+r'\times10^{'+str(int(expo))+'}'
            check(token in line,token)
        printed_speed=float(re.findall(r'([0-9]+[.][0-9]+)',line)[-1])
        v['printed_speed']=printed_speed
        v['table_time_ratio']=round(sum(r['seconds'] for r in rows[k].values()),1)/round(sum(r['seconds'] for r in rows['M4_tree_case_prefill'].values()),1)
        check(round(v['table_time_ratio'],2)==printed_speed,line)
        if round(v['speed'],2)!=printed_speed:print('Rounding discrepancy:',k,v['speed'],printed_speed)
    print('Verified 96 records, 6 contrasts, separate Holm, 4 rows and 2 contrasts with table-derived speedups')
    return out
if __name__=='__main__':
    if len(sys.argv)>2:prepare(Path(sys.argv[2]))
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2),encoding='utf-8')
