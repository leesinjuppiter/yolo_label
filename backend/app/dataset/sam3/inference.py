"""CPU SAM3 inference. No dependency on a running pilot, detector or seed dataset."""
from __future__ import annotations

from collections import OrderedDict
import base64
import hashlib
import os
from pathlib import Path
import threading
import time
import uuid
import zipfile

import cv2
import numpy as np
from PIL import Image

from .polygons import outline

CHECKPOINT = '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'
DEFAULT_HOME = Path.home()/'Desktop'/'codex_'/'sam3-main'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class SAM3:
    def __init__(self, root):
        self.home = Path(os.getenv('LABEL_SAM3_HOME') or DEFAULT_HOME)
        self.cache = Path(os.getenv('LABEL_SAM3_CACHE') or root/'.local'/'sam3-features')
        self.lock = threading.RLock()
        self.model = None
        self.images = OrderedDict()
        self.configured = all((self.home/p).is_file() for p in ('sam3.pt','sam3/model_builder.py'))
        self.state = 'idle' if self.configured else 'unavailable'

    def load(self):
        if self.model is not None:
            return
        if not self.configured:
            raise RuntimeError('未找到 SAM3 源码或 sam3.pt，请检查 LABEL_SAM3_HOME。')
        self.state = 'loading'
        try:
            from . import cpu
            if digest(self.home/'sam3.pt') != CHECKPOINT:
                raise RuntimeError('sam3.pt 与本机验收的权重不一致，已停止加载。')
            self.cpu = cpu
            with cpu.torch.inference_mode():
                self.model = cpu.build(self.home)
            self.key = hashlib.sha256(('sam3.rgb1008.cpu.v1.' + CHECKPOINT + str(cpu.torch.__version__) + digest(Path(cpu.__file__))).encode()).hexdigest()[:16]
            self.state = 'ready'
        except Exception:
            self.state = 'failed'
            raise

    def prepare(self, path, size):
        with self.lock:
            start = time.monotonic()
            self.load()
            cpu = self.cpu
            torch = cpu.torch
            sha = digest(path)
            if sha in self.images:
                self.images.move_to_end(sha)
                record = self.images[sha]
                if size != record[0]:
                    raise ValueError('原图宽高与标注记录不符')
                return record[1], sha, 'memory', 0
            with Image.open(path) as img:
                if img.size != size:
                    raise ValueError('原图宽高与标注记录不符')
            self.cache.mkdir(parents=True,exist_ok=True)
            dest = self.cache/f'{sha}.{self.key}.npz'
            source = 'disk'
            with torch.inference_mode():
                try:
                    with np.load(dest,allow_pickle=False) as z:
                        features=[torch.from_numpy(z[k]) for k in ('f0','f1','f2')]
                    if [tuple(f.shape) for f in features]!=[(1,32,288,288),(1,64,144,144),(1,256,72,72)] or not all(
                        f.dtype==torch.float32 and torch.isfinite(f).all() for f in features):
                        raise ValueError('缓存不可用')
                    os.utime(dest,None)
                except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
                    source='encoder'
                    net,_,dec,no_mem=self.model
                    v2=cpu.v2
                    transform=v2.Compose([v2.ToImage(),v2.ToDtype(torch.uint8,scale=True),
                        v2.Resize((1008,1008)),v2.ToDtype(torch.float32,scale=True),v2.Normalize([.5]*3,[.5]*3)])
                    with Image.open(path) as img:
                        x=transform(img.convert('RGB')).as_subclass(torch.Tensor)
                    raw=net.trunk(x[None])[-1]
                    features=[dec.conv_s0(net.sam2_convs[0](raw)),dec.conv_s1(net.sam2_convs[1](raw)),
                              net.sam2_convs[2](raw)+no_mem]
                    tmp=dest.with_suffix('.'+uuid.uuid4().hex+'.npz')
                    try:
                        np.savez(tmp,**{'f'+str(i):t.numpy() for i,t in enumerate(features)})
                        tmp.replace(dest)
                    finally:
                        tmp.unlink(missing_ok=True)
                    # Bound local embedding storage. Never touch user images or annotation versions.
                    files=sorted(self.cache.glob('?'*64+'.'+self.key+'.npz'),key=lambda p:p.stat().st_mtime,reverse=True)
                    for old in files[32:]:
                        if len(old.stem.split('.')[0])==64 and all(c in '0123456789abcdef' for c in old.stem.split('.')[0]):
                            old.unlink(missing_ok=True)
            self.images[sha]=(size,features)
            while len(self.images)>4:
                self.images.popitem(last=False)
            return features,sha,source,round(1000*(time.monotonic()-start))

    def predict(self,path,size,points,box):
        start=time.monotonic()
        with self.lock:
            (h0,h1,low),sha,source,prep=self.prepare(path,size)
            w,h=size
            cpu=self.cpu
            torch=cpu.torch
            _,enc,dec,_=self.model
            pos=[p[:2] for p in points if p[2]==1]
            neg=[p[:2] for p in points if p[2]==0]
            prompts=([[box[0],box[1],2],[box[2],box[3],3]] if box else [])+points
            with torch.inference_mode():
                xy=torch.tensor([[p[:2] for p in prompts]],dtype=torch.float32)*torch.tensor([1008/w,1008/h])
                lab=torch.tensor([[int(p[2]) for p in prompts]],dtype=torch.int32)
                sp,de=enc(points=(xy,lab),boxes=None,masks=None)
                masks,q,_,_=dec.predict_masks(image_embeddings=low,image_pe=enc.get_dense_pe(),
                    sparse_prompt_embeddings=sp,dense_prompt_embeddings=de,repeat_image=False,high_res_features=[h0,h1])
                full=(cpu.F.interpolate(masks.float(),(h,w),mode='bilinear',align_corners=False)[0]>0).numpy()
                qs=q[0].float().tolist()
            out=[]
            for i,m in enumerate(full):
                rec=outline(m,pos,neg)
                if rec:
                    p=np.float32(rec['polygon'])
                    rec['missed']=sum(cv2.pointPolygonTest(p,(float(x),float(y)),False)<0 for x,y in pos)
                    rec['wrong']=sum(cv2.pointPolygonTest(p,(float(x),float(y)),False)>=0 for x,y in neg)
                    ok,png=cv2.imencode('.png',m.astype(np.uint8)*255)
                    if not ok:raise ValueError('掩膜编码失败')
                    rec.update(token=i,score=qs[i],raw_png=base64.b64encode(png).decode('ascii'))
                    out.append(rec)
            out.sort(key=lambda a:(a['wrong']+a['missed'],-a['score']))
            return dict(candidates=out,source=source,image_sha256=sha,prepare_ms=prep,
                        took_ms=round((time.monotonic()-start)*1000))
