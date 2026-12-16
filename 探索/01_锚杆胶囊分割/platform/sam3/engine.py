"""Point-prompted SAM3 CPU inference. No detector, text path, or source database writes."""
from pathlib import Path
import hashlib, json, os, sys, threading, time, uuid
import numpy as np
import cv2

BASE=Path(__file__).resolve().parent
PLATFORM=BASE.parent
PILOT=PLATFORM.parent
DATA=PLATFORM/'data'
CACHE=BASE/'.runtime'/'cache'
FRAMES=json.loads((PILOT/'selection.json').read_text(encoding='utf8'))
IMAGES={f['short']:DATA/'images'/Path(f['asset']).name for f in FRAMES}
SIZES={f['short']:(f['width'],f['height']) for f in FRAMES}
assert len(FRAMES)==len(IMAGES)==8
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def verify_images():
    for f in FRAMES:
        if digest(IMAGES[f['short']])!=f['sha256']:
            raise ValueError('图像校验未通过 '+f['short'])

def raw_path(sid,sha):
    return CACHE.parent/'predictions'/sid/(sha+'.png')

def keep_mask(sid,mask):
    ok,png=cv2.imencode('.png',np.uint8(mask)*255)
    assert ok
    key=hashlib.sha256(png).hexdigest()
    dest=raw_path(sid,key)
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_suffix('.'+uuid.uuid4().hex+'.tmp')
        tmp.write_bytes(png.tobytes())
        tmp.replace(dest)
    return key
cv2.setNumThreads(1)

def simple_ring(p):
    n=len(p)
    if n<3 or len(set(map(tuple,p)))<n:return False
    a=np.asarray(p,dtype=float)
    b=np.roll(a,-1,axis=0)
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    for i in range(n-2):
        js=np.flatnonzero(((hi[i]>=lo[i+2:])&(lo[i]<=hi[i+2:])).all(1))+i+2
        if i==0: js=js[js!=n-1]
        for j in js:
            def side(x,y,z):
                return (y[0]-x[0])*(z[1]-x[1])-(y[1]-x[1])*(z[0]-x[0])
            if side(a[i],b[i],a[j])*side(a[i],b[i],b[j])<=0 and side(a[j],b[j],a[i])*side(a[j],b[j],b[i])<=0:return False
    return True

def outline(binary, pos, neg, epsilon=.75):
    """Prefer the connected component containing the most positive prompts."""
    m=np.ascontiguousarray(binary,dtype=np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    if n<2:return None
    def hits(coords):return [int(labels[int(y),int(x)]) for x,y in coords]
    plus,minus=hits(pos),hits(neg)
    k=max(range(1,n),key=lambda j:(plus.count(j),-minus.count(j),int(stats[j,4])))
    if stats[k,4]<15 or (pos and k not in plus):return None
    contour=max(cv2.findContours((labels==k).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    for tol in (epsilon,max(1.,epsilon),max(1.6,epsilon),max(2.5,epsilon)):
        poly=cv2.approxPolyDP(contour,tol,True).reshape(-1,2)
        if 3<=len(poly)<=1400 and cv2.contourArea(poly)>=10 and simple_ring(poly):
            return dict(polygon=poly.tolist(),tolerance=tol,parts=n-1,discarded=int(np.count_nonzero(m)-stats[k,4]),
                        raw_area=int(stats[k,4]),missed=len(pos)-plus.count(k),wrong=minus.count(k))
    return None

class Engine:
    def __init__(self):
        self.lock=threading.Lock()
        self.status='loading'
        self.error=''
        self.features={}
        self.ready=set()
        self.loading=''
        self.model=None
        self.warm_log={}
    def warm(self):
        try:
            sys.path.insert(0,str(PILOT))
            import segment as lib
            self.lib=lib
            torch=lib.torch
            torch.set_num_threads(6)
            torch.manual_seed(0)
            verify_images()
            CACHE.mkdir(parents=True,exist_ok=True)
            self.key=hashlib.sha256(('rgb1008.full.cpu.fp32.9999e2341c.v1.'+str(torch.__version__)+digest(lib.BRIDGE/'run_sam3_points.py')).encode()).hexdigest()[:12]
            with torch.inference_mode():
                self.model=lib.build()
            self.status='ready'
            for f in FRAMES:
                self.prepare(f['short'])
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status='failed';self.error=str(e)[:280]
    def prepare(self,sid):
        with self.lock:
            if sid in self.features:return self.features[sid]
            if self.model is None:raise RuntimeError('模型正在启动')
            lib=self.lib; torch=lib.torch
            begin=time.perf_counter()
            self.loading=sid
            filename=CACHE/(IMAGES[sid].stem+'.'+self.key+'.npz')
            source='disk'
            with torch.inference_mode():
                try:
                    with np.load(filename,allow_pickle=False) as z:
                        features=[torch.from_numpy(z[k]) for k in ['f0','f1','f2']]
                    if [list(f.shape) for f in features]!=[[1,32,288,288],[1,64,144,144],[1,256,72,72]] or not all(f.dtype==torch.float32 and torch.isfinite(f).all() for f in features):raise ValueError('bad cache')
                except Exception:
                    source='encoder'
                    net,_,dec,no_mem=self.model
                    v2=lib.v2
                    img=lib.Image.open(IMAGES[sid]).convert('RGB')
                    x=v2.Compose([v2.ToImage(),v2.ToDtype(torch.uint8,scale=True),v2.Resize((1008,1008)),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.5]*3,[.5]*3)])(img).as_subclass(torch.Tensor)
                    raw=net.trunk(x[None])[-1]
                    features=[dec.conv_s0(net.sam2_convs[0](raw)),dec.conv_s1(net.sam2_convs[1](raw)),net.sam2_convs[2](raw)+no_mem]
                    tmp=filename.with_suffix('.'+uuid.uuid4().hex+'.npz')
                    np.savez(tmp,**{'f'+str(i):t.numpy() for i,t in enumerate(features)})
                    tmp.replace(filename)
            self.features[sid]=features
            self.ready.add(sid);self.loading=''
            self.warm_log[sid]=dict(source=source,seconds=round(time.perf_counter()-begin,3))
            print('ready',sid,self.warm_log[sid],flush=True)
            return features
    def predict(self,sid,points,box):
        start=time.perf_counter()
        if self.model is None or self.status=='failed':raise RuntimeError(self.error or '模型正在启动')
        images=self.features.get(sid)
        if images is None:images=self.prepare(sid)
        h0,h1,low=images
        lib=self.lib;torch=lib.torch
        w,h=SIZES[sid];_,enc,dec,_=self.model
        pos=[p[:2] for p in points if p[2]==1]
        neg=[p[:2] for p in points if p[2]==0]
        pp=([[box[0],box[1],2],[box[2],box[3],3]] if box else [])+points
        with self.lock,torch.inference_mode():
            xy=torch.tensor([[p[:2] for p in pp]],dtype=torch.float32)*torch.tensor([1008/w,1008/h])
            lab=torch.tensor([[int(p[2]) for p in pp]],dtype=torch.int32)
            sp,de=enc(points=(xy,lab),boxes=None,masks=None)
            masks,q,_,_=dec.predict_masks(image_embeddings=low,image_pe=enc.get_dense_pe(),
                    sparse_prompt_embeddings=sp,dense_prompt_embeddings=de,repeat_image=False,high_res_features=[h0,h1])
            full=(lib.F.interpolate(masks.float(),(h,w),mode='bilinear',align_corners=False)[0]>0).numpy()
            qs=q[0].float().tolist()
        out=[]
        for i,m in enumerate(full):
            rec=outline(m,pos,neg)
            if rec:
                # Check prompts against the actual editable polygon, including filled holes.
                p=np.float32(rec['polygon'])
                rec['missed']=sum(cv2.pointPolygonTest(p,(float(x),float(y)),False)<0 for x,y in pos)
                rec['wrong']=sum(cv2.pointPolygonTest(p,(float(x),float(y)),False)>=0 for x,y in neg)
                rec.update(token=i,score=qs[i],raw_sha=keep_mask(sid,m))
                out.append(rec)
        out.sort(key=lambda a:(a['wrong']+a['missed'],-a['score']))
        return out,round((time.perf_counter()-start)*1000)
if __name__=='__main__':
    e=Engine();e.warm()
    if e.status!='ready':raise RuntimeError(e.error)
    print('ready',e.warm_log)
