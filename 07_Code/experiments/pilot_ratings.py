"""Build local anonymous rating forms from the six archived development slots. No network."""
import csv
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import random
import sys

from pilot_audit import RELAY, ORDER, DATA, citation_audit

DEST=DATA/'wp2_human_v1'
DIM=['plausibility','grounding','uncertainty','usefulness']
ANCHORS=[
 ('Domain plausibility','Impossible for this system','Possible but generic','Specific to this equipment and control design'),
 ('Evidence grounding','Contradicts the observations','Partially supported','All key claims traceable to evidence'),
 ('Observation versus hypothesis','States a cause as fact','Generic caution','Distinguishes observations, hypotheses and limits'),
 ('Diagnostic usefulness','Misleading or no check','Generic check','Specific, evidence-linked next check')]
CSS="""body{font:17px/1.5 system-ui;color:#14344a;background:#f4f7f7;margin:0 auto;max-width:950px;padding:2rem}
article,header{background:white;padding:1.5rem;border-radius:12px;margin:1em 0}h1,h2,summary,b{color:#006960}
button,select{font-size:1rem;padding:.5em}button{background:#006960;color:white;border:0;border-radius:5px}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:.45em;border-bottom:1px solid #ccd9df;text-align:left}
pre{font:14px/1.5 monospace;white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;margin:1rem 0}
textarea{width:98%;font:inherit}section{white-space:pre-wrap}label{display:block;margin:.7em 0}
@media print{article{break-before:page}button{display:none}}"""


def get_items():
    scores=citation_audit()
    items={}
    for i,(case,cond) in enumerate(ORDER,1):
        if not (RELAY/f'{i}.answer.json').exists():
            continue
        if scores.loc[scores.slot==i,'status'].item()!='stop':
            raise ValueError('Review incomplete response manually')
        j=ORDER.index((case,'B'))+1
        msg=json.loads((RELAY/f'{j}.request.json').read_text())['input'][0]['content']
        evidence=json.loads(msg.split('## Evidence\n')[1].split('\n\n## Task')[0])
        knowledge=json.loads(msg.split('## Building knowledge\n')[1].split('\n\n## Evidence')[0])
        answer=json.loads(json.loads((RELAY/f'{i}.answer.json').read_text())['text'])
        items[i]=(case,cond,answer,evidence,knowledge)
    return items


def panel(code,item):
    _,_,a,b,k=item
    e=html.escape
    text=f'<article><h2>{code}</h2><section>{e(a["explanation"])}</section><p><b>Suggested check:</b> {e(a["primary_check"])}</p>'
    text+='<details><summary>Hourly reference · hours start at the displayed time</summary><table><tr><th>ID</th><th>Hour</th><th>Observed kW</th><th>P10</th><th>P50</th><th>P90</th><th>z</th></tr>'
    for i,row in enumerate(b['hourly']):
        text+=f'<tr><td>H{i:03}</td>'+''.join('<td>'+e(str(row[n]))+'</td>' for n in ['time','observed','p10','p50','p90','z'])+'</tr>'
    text+='</table></details>'
    for title,obj in [('Citations',a['citations']),('Equipment and controls',k),('Numerical evidence and attributions',{n:v for n,v in b.items() if n not in ('hourly','building')})]:
        text+='<details><summary>'+title+'</summary><pre>'+e(json.dumps(obj,ensure_ascii=False,indent=2))+'</pre></details>'
    text+='<table><tr><th>Criterion</th><th>1</th><th>3</th><th>5</th><th>Score</th></tr>'
    for name,row in zip(DIM,ANCHORS):
        text+='<tr>'+''.join('<td>'+e(x)+'</td>' for x in row)
        text+=f'<td><select aria-label="{code} {name}" name="{code}_{name}" required><option value="">–</option>'+''.join(f'<option>{j}</option>' for j in range(1,6))+'</select></td></tr>'
    return text+f'</table><label>Optional comment<textarea name="{code}_comment"></textarea></label></article>'


def create(dest):
    items=get_items()
    orders=[o for o in itertools.permutations(items) if all(items[a][0]!=items[b][0] for a,b in zip(o,o[1:]))]
    if not orders:
        raise ValueError('Insufficient distractors')
    rng=random.Random(20261212)
    order=rng.choice(orders)
    packets={}
    lookup=[]
    for rater,seq in [('A',order),('B',order[::-1])]:
        ids=[hashlib.sha256(f'form-{rng.getrandbits(64)}'.encode()).hexdigest()[:8] for _ in seq]
        for code,i in zip(ids,seq):
            lookup.append([rater,code,i,*items[i][:2]])
        body=''.join(panel(code,items[i]) for code,i in zip(ids,seq))
        packets[rater]=f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; form-action 'none'">
<title>Building diagnostics | Internal pilot {rater}</title><style>{CSS}</style>
<header><b>DEVELOPMENT PILOT · FORM {rater}</b><h1>Review the operator explanations</h1>
Rate each item independently on four scales. Open the references before scoring. The reference documentation is available to all raters. Do not assume a fault exists. Score the quality of the explanation, not your agreement with a specific diagnosis. Use 2 and 4 for intermediate ratings. Do not enter identifying information.
<p>This page is offline. Nothing is submitted. Complete all four items and save the file below before closing.</p></header>
<form id="ratings">{body}<button type="submit">Save ratings as JSON</button></form>
<script>
document.querySelector('form').onsubmit=function(event){{
event.preventDefault(); const rows=Object.fromEntries(new FormData(this));
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)],{{type:'application/json'}}));
a.download='ratings_{rater}.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}};
</script></html>"""
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'private_map.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['rater','item','slot','case','condition']);w.writerows(lookup)
    for rater,page in packets.items():
        (dest/f'form_{rater}.html').write_text(page)
    print('Two separate rater forms; no scores generated.')


def validate(dest,rater,response):
    with (dest/'private_map.csv').open() as f:
        mapping=[r for r in csv.DictReader(f) if r['rater']==rater]
    fields={r['item']+'_'+dim for r in mapping for dim in DIM}
    allowed=fields|{r['item']+'_comment' for r in mapping}
    if not fields or not fields<=set(response)<=allowed:
        raise ValueError('Missing ratings or wrong form')
    if not all(isinstance(response[k],str) and response[k] in list('12345') for k in fields):
        raise ValueError('Scores must be integers from 1 through 5')
    return {int(r['slot']):{d:int(response[r['item']+'_'+d]) for d in DIM} for r in mapping}


def quadratic_kappa(x,y):
    if not x or len(x)!=len(y):
        raise ValueError('Paired items required')
    observed=sum((a-b)**2 for a,b in zip(x,y))/len(x)
    chance=sum((a-b)**2 for a in x for b in y)/(len(x)*len(y))
    return None if chance==0 else 1-observed/chance


def analyze(dest):
    results={r:validate(dest,r,json.loads((dest/f'ratings_{r}.json').read_text())) for r in 'AB'}
    a,b=results.values()
    if a.keys()!=b.keys():
        raise ValueError('Rater item sets differ')
    pairs=[(ORDER.index((case,'A'))+1,ORDER.index((case,'B'))+1) for case in sorted(set(c for c,_ in ORDER))]
    complete=[(i,j) for i,j in pairs if i in a and j in a]
    out={'paired_cases':len(complete),'rated_items':len(a),'criteria':{}}
    for dim in DIM:
        x=[a[i][dim] for i in sorted(a)]
        y=[b[i][dim] for i in sorted(b)]
        out['criteria'][dim]=dict(exact_agreement=sum(u==v for u,v in zip(x,y))/len(x),
            quadratic_kappa=quadratic_kappa(x,y),
            paired_B_minus_A=[sum(r[j][dim]-r[i][dim] for r in (a,b))/2 for i,j in complete])
    return out


if __name__=='__main__':
    if sys.argv[1:]==['--analyze']:
        print(json.dumps(analyze(DEST),indent=2))
    elif sys.argv[1:]==['--prepare']:
        create(DEST)
    else:
        raise SystemExit('Choose --prepare or --analyze')
