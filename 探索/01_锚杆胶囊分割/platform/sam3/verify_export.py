"""Check the real browser's isolated eight-frame download. No changes to any label library."""
import hashlib,json,zipfile
import numpy as np
import cv2
from server import BASE,IMAGES,geom,PLATFORM,LABEL,digest,DATA
def verify():
    report=json.loads((BASE/'qa/browser.json').read_text(encoding='utf8'))
    rows=report['frames']
    assert len(rows)==8 and not report['errors']
    assert all(r['wrong']==0 and r['miss']==0 for r in rows)
    masks=raw=caps=0
    with zipfile.ZipFile(BASE/'.runtime/qa-export.zip') as z:
        assert not z.testzip() and {p.split('/')[0] for p in z.namelist()}==set(IMAGES)
        for sid in IMAGES:
            def read(n):return json.loads(z.read(sid+'/'+n+'.json'))
            frame=read('frame')
            assert frame['sha256']==digest(IMAGES[sid])
            pa,ob=read('polygon'),read('obb')
            assert pa['version']==ob['version']==frame['version']>0
            assert len(pa['items'])==len(ob['items'])==len(frame['items'])
            for a,p,r in zip(frame['items'],pa['items'],ob['items']):
                assert a['id']==p['id']==r['id']
                assert a['polygon']==p['polygon']
                fitted=geom(sid,a['label'],p['polygon'])
                for k in ('obb','corners','capsule'):
                    assert fitted[k]==a[k]==r[k],(sid,k)
                caps+=r['capsule'] is not None
                m=cv2.imdecode(np.frombuffer(z.read(sid+'/'+p['mask']),np.uint8),0)
                assert m.shape==(frame['height'],frame['width'])
                assert np.array_equal(m,cv2.fillPoly(np.zeros_like(m),[np.rint(a['polygon']).astype('int32')],255))
                masks+=1
                if p['sam3_raw']:
                    data=z.read(sid+'/'+p['sam3_raw'])
                    assert hashlib.sha256(data).hexdigest()==a['raw_sha']
                    assert cv2.imdecode(np.frombuffer(data,np.uint8),0).shape==m.shape
                    raw+=1
    assert caps==8 and masks==116 and raw>=8
    records=report['apiTimes'][:24]
    summary=dict(frames=len(rows),polygon_obb_pairs=masks,mask_roundtrip=masks,rod_capsules=caps,
                 sam3_originals=raw,server_ms=np.percentile([p['ms'] for p in records],[50,95]).tolist(),
                 browser_response_ms=np.percentile([p['ui_ms'] for p in records],[50,95]).tolist(),
                 clicks=len(records),automated_on_test_copy=True)
    summary['library_sha256']={}
    for file,h in [(LABEL/'.local/labels.db','655b263857abab5cae7998b4843ebaceeea07b85c714b9da702eb912708533fa'),
                   (DATA/'labels.db','3575e586303dc33938ca4e49f53f940c57b63493c9a580da66d596b1a776652e'),
                   (PLATFORM/'serve.py','d0101dd75c418eb057f324ac130e4e9f9f1f83d2c1739d3c7052a22f5b6ab5ff'),
                   (LABEL/'frontend/src/App.tsx','3719f82601fd51e873488bacf7dbb5fcf804e545c872723e0a1930fe5ed87155')]:
        observed=digest(file)
        summary['library_sha256'][file.relative_to(LABEL).as_posix()]={'before':h,'after':observed,'same':h==observed}
    print(json.dumps(summary,ensure_ascii=False))
    (BASE/'qa/verified.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':verify()
