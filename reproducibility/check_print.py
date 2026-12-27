"""Codex | Verify printed 512-token rows, including decimal half-up reporting."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
import re,json,sys
root=Path(__file__).parent
d=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
def fmt(val,n):
    return str(Decimal(str(val)).quantize(Decimal('1').scaleb(-n),rounding=ROUND_HALF_UP))
def table(n):
    return next((root/'tables').glob('table'+str(n)+'_*tex')).read_text(encoding='utf-8').splitlines()
def require(ok,what):
    if not ok:raise ValueError(what)
t1=['task1/M1_direct_rag','task1/M2_prompt_cot','task1/M4_tree_case_prefill','task1_narrative/M4_legacy_narrative_prefill']
t2=['task2_text/B1_text_vanilla_rag','task2/B1_vanilla_rag','task2/B4_engine_physical']
raw=['raw/raw_direct','raw/raw_ledger_engine']
order=lambda rows:[m+'/'+r for m in ('qwen','r1') for r in rows]
keys={2:order(t1),3:order(t2)[:3]+['engine_physical','engine_conditional']+order(t2)[3:],4:order(raw)}
for n in keys:
    rows=[ln for ln in table(n) if 'GiB' in ln and ('Qwen2' in ln or 'DeepSeek' in ln)]
    require(len(rows)==len(keys[n]),(n,len(rows)))
    for k,r in zip(keys[n],rows):
        x=d['groups'][k]
        cnt=[x['exact_count']]+([x['legacy_exact_count']] if 'legacy_exact_count' in x else [])+[x['format_valid_count'],x['overcommit_count']]+([x['overcommit_or_invalid_count']] if n==4 else [])
        require(re.findall(r'\d+/\d+',r)==[str(v)+'/'+str(x['n']) for v in cnt],k)
        vals=re.findall(r'\d+\.\d+',r.split(' & ',1)[1])
        exp=[fmt(x['exact_count']*100/x['n'],1),fmt(x['total_seconds'],2),fmt(x['peak_allocated_gib'],2)]
        require(vals==exp,(k,vals,exp))
print('20 rows: counts, rates, times and GiB passed')
paired=[ln for ln in table(5) if '512-tok' in ln]
require(len(paired)==5,'paired')
labels=list(d['parser_sensitivity']['original'])
for line,idx in zip(paired,[2,3,4,5,7]):
    k=labels[idx];x=d['paired'][k];e=x['exact']
    a=line.split(' & ')[1:]
    vals=[re.findall(r'[+-]?\d+(?:\.\d+)?',s) for s in a]
    exp=[[e['difference']*100],[z*100 for z in e['paired_bootstrap_95_ci']],[e['exact_mcnemar_p']],[e['holm']],[x['observed_overcommit']['difference']*100],[x['speedup']]]
    for strs,numbers in zip(vals,exp):
        require(len(strs)==len(numbers),(k,strs,numbers))
        for text,v in zip(strs,numbers):
            digits=len(text.partition('.')[2])
            require(float(text)==float(fmt(v,digits)),(k,text,v))
print('5 printed 512-token contrasts passed')
