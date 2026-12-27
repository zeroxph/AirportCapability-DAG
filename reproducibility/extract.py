"""Codex | Local-only extraction. No text, prompts, model responses or personal details in output."""
from pathlib import Path
import json,re,hashlib,sys,collections
def check(ok,message):
    if not ok:raise ValueError(message)
def parse(raw,native):
    if '</think>' in raw:raw=raw.rsplit('</think>',1)[1]
    elif native or '<think>' in raw:return None,"invalid"
    hits=re.findall(r'\{[^{}]*\}',raw,flags=re.S)
    if not hits:return None,"invalid"
    try:x=json.loads(hits[-1])
    except ValueError:return None,"invalid"
    states=x.get('states')
    if not isinstance(states,list) or not states or not all(type(v) is int and 0<=v<=2 for v in states) or len(set(states))!=len(states):return None,"invalid"
    ev=x.get('evidence_ids')
    reason=x.get('reason',x.get('explanation'))
    if not isinstance(ev,list) or not all(isinstance(v,str) for v in ev) or not isinstance(reason,str) or not reason.strip():return None,"invalid"
    t=raw.strip()
    fence=chr(96)*3
    if t==hits[-1]:kind='literal'
    elif re.fullmatch(fence+r'(?:json)?\s*'+re.escape(hits[-1])+r'\s*'+fence,t,re.I):kind='fence'
    elif len(hits)>1:kind='multiple_candidates'
    else:kind='surrounding_content'
    return sorted(states),kind
def extract(src):
    hashes={};records=[];seen=set()
    def get(name):
        b=(src/name).read_bytes()
        hashes[name]=hashlib.sha256(b).hexdigest()
        return b.decode('utf-8')
    def add(group,r,ref,event,native=False,legacy=None):
        key=group,r['id']
        check(key not in seen,key);seen.add(key)
        pred,kind=parse(r['raw_output'],native)
        tail=r['raw_output'].rsplit('</think>',1)[-1]
        candidates=[parse(x,False)[0] for x in re.findall(r'\{[^{}]*\}',tail,re.S)] if kind=='multiple_candidates' else []
        usable=[x for x in candidates if x is not None]
        ambiguous=any(x!=pred for x in usable)
        valid=pred is not None
        exact=pred==ref
        over=not set(ref).issubset(pred) if valid else None
        if 'format_valid' in r:
            check((r['format_valid'],r['pred_states'],r['exact'],r['overcommitted'])==(valid,pred,exact,over),key)
            check(r['budget']==512 and hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256'],key)
        records.append(dict(group=group,id=r['id'],event=event,ref=ref,pred=pred,valid=valid,kind=kind,ambiguous=ambiguous,n_usable=len(usable) if candidates else int(valid),
            exact=exact,over=over,legacy_exact=pred==legacy if legacy is not None else None,
            seconds=r['seconds'],peak=r['peak_allocated_bytes'],limit=r.get('hit_token_limit'),tokens=r['generated_tokens']))
    scenarios={r['id']:r for r in json.loads(get('scenario_models.json'))}
    for key in ('engine_physical','engine_conditional'):
        d=json.loads(get(key+'.json'));prompts={p['id']:p for p in d['prompts']}
        for r in d['generations']:
            s=scenarios[r['id']]
            add(key,r,prompts[r['id']]['engine_trace']['feasible_states'],s['event_id'],legacy=s['legacy_reference_states'])
    for model in ('qwen','r1'):
        for suffix in ('','_supplement'):
            for line in get(f'results_{model}{suffix}.jsonl').splitlines():
                r=json.loads(line)
                check(r['model']==model,'model')
                native=model=='r1' and r['method'] in ('M1_direct_rag','M2_prompt_cot','B1_vanilla_rag','B1_text_vanilla_rag','raw_direct')
                add('/'.join([model,r['task'],r['method']]),r,r['reference_states'],r['event_id'],native)
    check(len(records)==352,'rows')
    return dict(author='Codex',inputs=hashes,records=records)
if __name__=='__main__':
    obj=extract(Path(sys.argv[1]))
    p=Path(sys.argv[2])
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'))
    print('Verified',len(obj['records']),'raw answers.')
    print(collections.Counter(r['kind'] for r in obj['records']))
