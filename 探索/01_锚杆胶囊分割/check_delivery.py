"""Read-only validation of the frozen pilot and its initial label workspace."""
from pathlib import Path
import csv,json,re,sqlite3,hashlib
from collections import Counter
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for p,h in read(D/'source_lock.json').items():assert sha(ROOT/p)==h,p
for md in [D.parent/'README.md',D/'README.md',D/'platform/README.md',D/'geometry/README.md',D/'viewer/README.md']:
    for v in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf8')):
        if not v.startswith(('http:','https:','#')):assert (md.parent/v.split('#')[0]).exists(),(md,v)
F=read(D/'selection.json')
assert len(F)==8 and len({f["event"] for f in F})==8
assert len({f["capture_group"] for f in F})==5
assert Counter(f['stratum'] for f in F)==Counter({1:2,2:2,3:2,4:2})
assert sum(f['n'] for f in F)==108
for f in F:
    assert sha(ROOT/f['asset'])==f['sha256']
    assert f['keys']==[q['ann_id'] for q in read(D/'samples'/f['short']/'instances.json')]
for kind,one,two,viewer in [('exact',40,40,'exact'),('',37,42,'')]:
    p=D/'geometry'/kind
    data=read(p/'results.json')
    qa=read(D/'viewer/qa'/viewer/'validation.json')
    assert qa['pairs']==400 and not qa['errors'] and not qa['requests']
    assert (D/'viewer'/('exact.html' if kind else 'index.html')).stat().st_size>1000000
    for arm,n1,n2 in [('Gold',38,198),('A',one,189),('B',one,189),('C',two,205),('D',two,205)]:
        plans=[v['plans'][arm] for v in data.values()]
        assert sum(len(p['first']) for p in plans)==n1==qa['first_free'][arm]
        assert sum(len(p['second']) for p in plans)==n2
        for tag in ['proxy','gold']:assert sum(p[tag]['status']=='Q' for p in plans)==3
    assert len(data)==8
    assert read(p/'verified.json').get('plan_status_checks',read(p/'verified.json').get('verified_arm_stage_choices'))==3200
a=read(D/'checks_exact/audit_effects.json')
assert a['gold_Q_any']==a['proxy_Q_any']==3
a=list(csv.DictReader((D/'checks_exact/added_candidates.csv').open(encoding='utf-8-sig')))
assert len(a)==16 and all(q['gold']!='Q' and q['proxy']!='Q' and q['stage']=='2' for q in a)
assert len({q['short'] for q in a})==5
db=D/'platform/data/labels.db'
with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
    assert c.execute('pragma quick_check').fetchone()[0]=='ok'
    assert c.execute('select count(*) from datasets').fetchone()[0]==2
    print('Current exploration states',c.execute('select dataset_id,status,count(*) from image_items group by dataset_id,status').fetchall())
print('Source lock, assets, annotated dataset, report links, per-candidate decisions and summary checks passed.')
