"""Build an internal, pseudonymized rating pack for existing debug answers; no network."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

CODE=Path(__file__).resolve().parents[1]
WP=CODE/'wp2'


def create(dest,seed=20261212):
    rng=random.Random(seed)
    cases=[]
    for bundle in sorted((WP/'bundles').glob('case_*.json')):
        names=['shap_only','knowledge']
        answers=[WP/'outputs'/(bundle.stem+'_'+name+'.md') for name in names]
        if all(p.exists() and p.stat().st_size for p in answers):
            cases.append((bundle,answers))
    if len(cases)<3:
        raise ValueError('At least three complete pairs required')
    rng.shuffle(cases)
    out=dest/'rater'
    out.mkdir(parents=True, exist_ok=False)
    mapping=[]
    forms=[]
    for block in (0,1):
        for i,(bundle,answers) in enumerate(cases):
            a=(block+i)%2
            answer=answers[a].read_text()
            evidence=json.loads(bundle.read_text())
            evidence.pop('bundle_hash',None)
            knowledge=json.loads((CODE/'contexts'/evidence['building']/'building_knowledge.json').read_text())
            id_=f'Q{len(mapping)+1:03}'
            (out/(id_+'.md')).write_text('# '+id_+'\n\n'+answer+
                '\n\n## Reference evidence\n\n'+json.dumps(evidence,indent=2)+
                '\n\n## Building reference\n\n'+json.dumps(knowledge,indent=2))
            mapping.append([id_,bundle.stem,['shap_only','knowledge'][a],
                            hashlib.sha256(answer.encode()).hexdigest()])
            forms.append([id_,'','','','',''])
    for file,header,rows in [
        (dest/'private_key.csv',['item','case','condition','sha256'],mapping),
        (out/'scores.csv',['item','domain','grounding','uncertainty','usefulness','comment'],forms)]:
        with file.open('x',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    (out/'rubric.md').write_text((CODE/'wp2_rubric.md').read_text().split('Open questions:')[0])
    for j in range(len(cases)):
        assert mapping[j][1]==mapping[j+len(cases)][1] and mapping[j][2]!=mapping[j+len(cases)][2]
    print('Development rehearsal only:',len(cases),'paired cases,',len(mapping),'rating forms')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    create(ap.parse_args().dest)
