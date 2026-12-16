"""Isolate the effect of the polygon simplification at a fixed set of SAM3 tokens and IDs."""
import sys
sys.dont_write_bytecode=True
from verify import fitted_pixels,paint,calc_overlaps,ids
from replay import HERE,EXP,read,write_table,csv_rows
import cv2
import numpy as np

def component(frame,row,token,mode):
    xmin,ymin,xmax,ymax=row["source_crop"]
    cx,cy=np.asarray(row['prompt_xy'][2])-[xmin,ymin]
    lab_n,lab,st,_=cv2.connectedComponentsWithStats(token,8)
    part=lab[int(round(cy)),int(round(cx))]
    if part==0 or st[part,4]<.15*st[1:,4].max():part=1+np.argmax(st[1:,4])
    take=(lab==part).astype('uint8')
    assert int(token.sum()-take.sum())==row['removed_px']
    if mode!='component':
        contour=max(cv2.findContours(take,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
        if mode=='simplified':
            contour=cv2.approxPolyDP(contour,row['poly_epsilon'],True)
        take=cv2.fillPoly(np.zeros_like(take),[contour],1)
    mask=np.zeros((frame["height"],frame["width"]),np.uint8)
    mask[ymin:ymax,xmin:xmax]=take
    if mode=='simplified':
        ref=cv2.imdecode(np.frombuffer((EXP/'samples'/frame["short"]/row["mask_file"]).read_bytes(),'uint8'),0)
        assert np.array_equal(mask,ref!=0)
    return mask

def calculate(frame,data,rows,mode):
    shape=frame['height'],frame['width']
    grids=[np.zeros(shape,np.uint32) for _ in range(2)]
    with np.load(EXP/'samples'/frame["short"]/'raw_crops.npz') as z:
        for i,r in enumerate(rows):
            m=component(frame,r,z[r['id']][r['token']],mode)
            paint(grids[0],fitted_pixels(m),i)
            paint(grids[1],m,i)
    records={a:{'first':[],'second':[],'support':[]} for a in "ABCD"}
    judges=[]
    for c in data["candidates"]:
        cidx=c["id"]
        contacts={k:calc_overlaps(grids,k,c[k]) for k in ('left','right','outer')}
        support=[];blocked=[]
        for side,img in enumerate(grids):
            x,y=int(c["cx"]+.5),int(c["cy"]+.5)
            touch=contacts["left"][side]|contacts['right'][side]
            support.append(bool(int(img[y,x])&1 and not touch&1))
            blocked.append(ids(contacts['outer'][side],rows))
            if side:
                h=ids(touch,rows)
                state='U' if c['gold']['unknown'] else ('B' if h&set(data['ids2']) else 'H') if h else 'Q' if support[1] else 'C'
                judges.append(state)
        for arm,r,b in [('A',0,0),('B',1,0),('C',0,1),('D',1,1)]:
            if support[r]:
                records[arm]['support'].append(cidx)
                if not blocked[b]&set(data['ids1']):records[arm]["first"].append(cidx)
                if not blocked[b]&set(data['ids2']):records[arm]["second"].append(cidx)
    out=[]
    for arm,p in records.items():
        i=(p["first"] or p["second"] or [None])[0]
        if mode=='simplified':
            assert p['first']==data['plans'][arm]['first'] and p['second']==data['plans'][arm]['second']
            assert i==data['plans'][arm]['index']
        out.append(dict(short=frame['short'],shape=mode,arm=arm,supported=len(p['support']),
                        first=len(p['first']),second=len(p['second']),index=i,
                        stage=1 if p["first"] else 2 if p["second"] else 0,
                        gold=data['candidates'][i]['gold']['status'] if i is not None else 'R',
                        own_mask=judges[i] if i is not None else 'R',
                        first_ids='|'.join(map(str,p['first'])),second_ids='|'.join(map(str,p['second']))))
    return out

if __name__=='__main__':
    frames=read(EXP/'selection.json')
    results=read(HERE/'results.json')
    out=[]
    for mode in ['component','exterior','simplified']:
        for f in frames:
            rows=read(EXP/'samples'/f['short']/'instances.json')
            out+=calculate(f,results[f['short']],rows,mode)
        for arm in 'ABCD':
            sub=[r for r in out if (r["shape"],r["arm"])==(mode,arm)]
            print(mode,arm,*[sum(r[k] for r in sub) for k in ['supported','first','second']],
                  ''.join(r['gold'] for r in sub),''.join(r['own_mask'] for r in sub),[r['index'] for r in sub])
    path=HERE/'component_check.csv'
    if path.exists():
        assert csv_rows(path)==[{k:str(v) if v is not None else "" for k,v in r.items()} for r in out]
    else:write_table(path,out)
