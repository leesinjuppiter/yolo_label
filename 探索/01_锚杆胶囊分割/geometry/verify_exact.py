"""Independent checks on unsimplified masks and direct overlap details for the chosen points."""
import sys
sys.dont_write_bytecode=True
from verify import calc_overlaps,ids,fitted_pixels,paint
from replay import HERE,EXP,WORK,read,sha,locked_frames,evaluate,csv_rows,write_table,write_json
import cv2
import numpy as np

EXACT=HERE/'exact'

def run():
    info=read(EXACT/'audit.json')
    for path,digest in info['inputs_sha256'].items():
        assert sha(WORK/path)==digest,path
    assert info['script_sha256']==sha(HERE/'exact_replay.py')
    data=read(EXACT/'results.json')
    rows=[];frames=locked_frames()
    n_masks=0
    for short,(f,original) in frames.items():
        d=data[short]
        folder=EXACT/'samples'/short
        items=read(folder/'instances.json')
        reloaded=evaluate(f,original,items,True)
        assert d['plans']==reloaded['plans'] and d['candidates']==reloaded['candidates']
        shape=f['height'],f['width']
        grids=[np.zeros(shape,np.uint32) for _ in range(2)]
        masks={}
        for i,a in enumerate(items):
            m=cv2.imdecode(np.frombuffer((folder/a['mask_file']).read_bytes(),'uint8'),0)
            assert m.shape==shape and int(np.count_nonzero(m))==a['mask_area']
            assert np.array_equal(m!=0,cv2.fillPoly(np.zeros_like(m),[np.array(a['polygon'],np.int32)],1))
            masks[a['ann_id']]=m
            paint(grids[0],fitted_pixels(m),i);paint(grids[1],m,i)
            n_masks+=1
        for c in d['candidates']:
            checks={k:calc_overlaps(grids,k,c[k]) for k in ['outer','left','right']}
            for arm,r,b in [('A',0,0),('B',1,0),('C',0,1),('D',1,1)]:
                x,y=int(c['cx']+.5),int(c['cy']+.5)
                rod_ok=bool(grids[r][y,x]&1 and not (checks['left'][r]|checks['right'][r])&1)
                assert rod_ok==c['plans'][arm]['support']
                for st in [1,2]:
                    obs=ids(checks['outer'][b],items)&set(d['ids'+str(st)])
                    assert obs==set(c['plans'][arm]['blocked'+str(st)])
                    assert (rod_ok and not obs)==c['plans'][arm]['free'+str(st)]
            assert ids(checks['left'][1]|checks['right'][1],items)==set(c['proxy']['hit_ids'])
        for arm in 'AD':
            idx=d['plans'][arm]['index']
            if idx is None:continue
            c=d['candidates'][idx]
            for a in items[1:]:
                key=a['ann_id']
                points=np.argwhere(masks[key][:,:]!=0)[:,::-1].astype(float)
                row=dict(short=short,arm=arm,index=idx,stage=d['plans'][arm]['stage'],coal=a['id'],ann_id=key,
                         long_px=round(d['sizes'][key],4),large=int(key in d['ids2']),
                         flags='|'.join(a['flags']),model_quality=round(a['quality'],5))
                old=False;new=False
                for band in ('left','right'):
                    poly=np.asarray(c[band])
                    p=cv2.convexHull(np.asarray(a['source_poly'],'f'))
                    q=cv2.convexHull(poly.astype('f'))
                    overlap=max(0.,cv2.intersectConvexConvex(p,q)[0])
                    uv=(points-poly[0])@np.linalg.inv(np.stack([poly[1]-poly[0],poly[3]-poly[0]]))
                    pixels=int(np.logical_and(uv>1e-12,uv<1-1e-12).all(1).sum())
                    old|=overlap>1.e-5
                    new|=pixels>0
                    row['gold_'+band+'_px2']=round(overlap,5)
                    row['mask_'+band+'_pixels']=pixels
                assert old==(key in c['gold']['hit_ids']) and new==(key in c['proxy']['hit_ids'])
                row.update(gold_hit=int(old),mask_hit=int(new))
                rows.append(row)
    path=EXACT/'decisions_contacts.csv'
    if path.exists():
        assert csv_rows(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:write_table(path,rows)
    doc=dict(candidates=50*len(data),plan_status_checks=50*len(data)*4*2,mask_roundtrips=n_masks,
             observations=len(rows),geometry_sha256=sha(EXACT/'results.json'),contacts_sha256=sha(path))
    if (EXACT/'verified.json').exists():assert doc==read(EXACT/'verified.json')
    else:write_json(EXACT/'verified.json',doc)
    print('PASS',doc)
if __name__=='__main__':
    run()
