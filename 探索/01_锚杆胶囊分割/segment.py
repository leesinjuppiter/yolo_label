"""SAM3 on frozen OBB prompts, CPU. All outputs are provisional, not manual masks."""
from pathlib import Path
import argparse, json, sys, time, hashlib
import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms import v2

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SAM=Path.home() / "Desktop/codex_/sam3-main"
BRIDGE=ROOT/'new_vision_model/paper_prep/1/field_rod_20261216/astra_sam3'
sys.path.insert(0,str(BRIDGE))
from run_sam3_points import load_code,sha

def save(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def rbox(p):
    x,y,w,h=cv2.boundingRect(np.float32(p))
    return x,y,x+w,y+h

def raster(p,shape):
    return cv2.fillPoly(np.zeros(shape,np.uint8),[np.rint(p).astype(np.int32)],1)

def label(row):
    return 'R' if row['kind']=='foreign' else 'C'

def prompts(ann):
    poly=np.array(ann['poly'],float)
    lo,hi=poly.min(axis=0),poly.max(axis=0)
    pt=poly.mean(axis=0)
    pts=[lo,hi,pt];lab=[2,3,1]
    if ann['kind']=='foreign':
        v=np.roll(poly,-1,axis=0)-poly
        u=v[np.argmax(np.linalg.norm(v,axis=1))]
        vt=v[np.argmin(np.linalg.norm(v,axis=1))]
        pts.extend([pt-.32*u,pt+.32*u,pt+.86*vt,pt-.86*vt])
        lab.extend([1,1,0,0])
    return np.asarray(pts),lab

def make_poly(mask,center):
    n,lab,st,_=cv2.connectedComponentsWithStats(mask,8)
    if n==1:return None
    part=lab[int(round(center[1])),int(round(center[0]))]
    if part==0 or st[part,4] < .15*st[1:,4].max():
        part=1+np.argmax(st[1:,4])
    pick=(lab==part).astype('uint8')
    contours=cv2.findContours(pick,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    c=max(contours,key=cv2.contourArea)
    if cv2.contourArea(c)<20:return None
    for tol in [1.0,1.5,2.0,2.5,3.0]:
        p=cv2.approxPolyDP(c,tol,True).reshape(-1,2)
        if len(p)>=3 and len(np.unique(p,axis=0))==len(p):break
    if len(p)<3:return None
    return p,int(mask.sum()-st[part,4]),tol

def crop(im,anns):
    # Include every complete crossing object, and generous local context.
    p=np.vstack([a['poly'] for a in anns])
    b=im['cap']['bbox']
    lo=np.minimum(p.min(axis=0),[b['x'],b['y']])
    hi=np.maximum(p.max(axis=0),[b['x']+b['width'],b['y']+b['height']])
    size=min(max(im['width'],im['height']),int(np.ceil((hi-lo).max()))+96)
    wh=np.minimum([im['width'],im['height']],size)
    left=np.clip(np.round((hi+lo-wh)/2).astype(int),0,[im['width'],im['height']]-wh)
    return np.r_[left,left+wh].tolist()

def build():
    assert sha(SAM/'sam3.pt')=='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'
    net,enc,dec=load_code(SAM)
    sd=torch.load(str(SAM/'sam3.pt'),weights_only=True,map_location='cpu',mmap=True)
    for mod,prefix in [(net,'detector.backbone.vision_backbone.'),(enc,'tracker.sam_prompt_encoder.'),(dec,'tracker.sam_mask_decoder.')]:
        weights={k[len(prefix):]:v for k,v in sd.items() if k.startswith(prefix)}
        mod.load_state_dict(weights,strict=True)
        print(prefix,len(weights),flush=True)
    return net,enc,dec,sd['tracker.no_mem_embed'].reshape(1,256,1,1).float().clone()

@torch.inference_mode()
def segment(im,model):
    net,enc,dec,no_mem=model
    src=ROOT/im['asset']
    assert sha(src)==im['sha256']
    byid={a['ann_id']:a for a in im['annotations']}
    anns=[byid[k] for k in im['keys']]
    box=crop(im,anns)
    l,t,x2,y2=box
    shape=(im['height'],im['width'])
    cw,ch=x2-l,y2-t
    img=Image.open(src).convert("RGB").crop(box)
    data=v2.Compose([v2.ToImage(),v2.ToDtype(torch.uint8,scale=True),v2.Resize((1008,1008)),
               v2.ToDtype(torch.float32,scale=True),v2.Normalize([.5]*3,[.5]*3)])(img).as_subclass(torch.Tensor)
    raw=net.trunk(data[None])[-1]
    high=[dec.conv_s0(net.sam2_convs[0](raw)),dec.conv_s1(net.sam2_convs[1](raw))]
    low=net.sam2_convs[2](raw)+no_mem
    print(im['short'],'encoded',box,len(anns),flush=True)
    base=HERE/'samples'/im['short']
    base.mkdir(parents=True,exist_ok=True)
    items=[];masks=[];archive={}
    for j,ann in enumerate(anns):
        g=label(ann)
        name='R00' if g=='R' else f'C{j:02d}'
        pts,labels=prompts(ann)
        note=[]
        assert (pts[:3]>=[l,t]).all() and (pts[:3]<=[x2,y2]).all()
        scale=np.array([1008/cw,1008/ch])
        xy=torch.tensor((pts-[l,t])*scale,dtype=torch.float32)[None]
        lab=torch.tensor(labels,dtype=torch.int32)[None]
        sp,de=enc(points=(xy,lab),boxes=None,masks=None)
        # Get the same four raw tokens that SAM3 uses for single / multiple masks.
        logits,q,_,_=dec.predict_masks(image_embeddings=low,image_pe=enc.get_dense_pe(),
            sparse_prompt_embeddings=sp,dense_prompt_embeddings=de,repeat_image=False,high_res_features=high)
        assert torch.isfinite(logits).all()
        proposals=(F.interpolate(logits.float(),(ch,cw),mode='bilinear',align_corners=False)[0]>0).numpy().astype(np.uint8)
        archive[name]=proposals
        obb=np.array(ann['poly'])
        prior=raster(obb-[l,t],(ch,cw))
        candidates=[]
        for k,mask in enumerate(proposals):
            if not np.any(mask):continue
            poly=make_poly(mask,pts[2]-[l,t])
            if poly is None: continue
            p,removed,tol=poly
            seg=raster(p,(ch,cw))
            inter=int((seg&prior).sum())
            overlap=inter/max(1,int((seg|prior).sum()))
            purity=inter/max(1,int(seg.sum()))
            local=np.rint(pts[2:]-[l,t]).astype(int)
            ok=np.mean([int(0<=a<cw and 0<=b<ch and int(seg[b,a])==v) for (a,b),v in zip(local,labels[2:])])
            quality=float(q[0,k])
            merit=.45*quality+.30*overlap+.15*purity+.10*ok
            candidates.append((merit,k,p,quality,overlap,purity,removed,tol,float(ok),int(mask.sum())))
        if not candidates:raise ValueError((im['short'],name,'no mask'))
        merit,k,p,quality,overlap,purity,removed,tol,ok,raw_area=max(candidates,key=lambda a:a[0])
        pts0=p+[l,t]
        m=raster(pts0,shape)
        marea=int(m.sum());prior_area=int(prior.sum())
        if quality<.65:note.append('low_score')
        if overlap<.5:note.append('low_box_iou')
        if purity<.84:note.append('spill')
        if removed>.03*raw_area:note.append('separate_parts')
        if ok<1:note.append('point_conflict')
        if np.any((p==0)|(p==[cw-1,ch-1])):note.append('touch_crop')
        fitted=cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(m)))
        fn=f'{name}.png'
        success,buf=cv2.imencode('.png',m*255)
        assert success
        (base/fn).write_bytes(buf.tobytes())
        row=dict(id=name,ann_id=ann['ann_id'],kind=ann['kind'],class_name=ann['class_name'],polygon=pts0.tolist(),
            source_poly=ann['poly'],fit_poly=fitted.astype(float).tolist(),quality=quality,mask_file=fn,flags=note,
            token=k,raw_mask_area=raw_area,mask_area=marea,removed_px=removed,poly_epsilon=tol,box_iou=overlap,
            overlap_fraction=purity,point_agreement=ok,prompt_xy=pts.tolist(),prompt_labels=labels,
            box_area=prior_area,source_crop=box,model='SAM3',reviewed=False,
            candidates=[dict(token=v[1],quality=v[3],merit=v[0],box_iou=v[4],area=v[9]) for v in candidates])
        items.append(row);masks.append(m)
    for j,m in enumerate(masks):
        for i in range(j):
            cov=int((m&masks[i]).sum())/min(items[j]['mask_area'],items[i]['mask_area'])
            if cov>.12:
                items[j]['flags'].append('overlap_'+items[i]['id'])
                items[i]['flags'].append('overlap_'+items[j]['id'])
    np.savez_compressed(base/'raw_crops.npz',**archive)
    save(base/'instances.json',items)
    print(im['short'],'objects',len(items),'review',[(q['id'],q['flags']) for q in items if q['flags']],flush=True)

if __name__=='__main__':
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    frames=json.loads((HERE/'selection.json').read_text(encoding='utf8'))
    todo=[im for im in frames if not (HERE/'samples'/im['short']/'instances.json').is_file()]
    if todo:
        net=build()
        for im in todo:
            t=time.perf_counter()
            segment(im,net)
            print('seconds',round(time.perf_counter()-t,2),flush=True)
