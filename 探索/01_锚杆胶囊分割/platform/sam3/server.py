"""Isolated SAM3 workspace. Only read the eight samples; append paired revisions here."""
from pathlib import Path
import argparse, copy, io, json, math, os, re, sqlite3, sys, threading, time, uuid, zipfile
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
import cv2
import numpy as np
import uvicorn
from engine import BASE, CACHE, PLATFORM, PILOT, DATA, IMAGES, SIZES, FRAMES, Engine, digest, outline, simple_ring, raw_path
sys.path.insert(0,str(PLATFORM))
from platform_common import NEW, LABEL, readonly, read
from app.dataset.annotation.roi import claw_capsule
from app.dataset.annotation.geometry import enclosing_obb

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')
def check(ok,why):
    if not ok:raise HTTPException(422,why)
def geom(sid,kind,poly):
    w,h=SIZES[sid]
    obb=enclosing_obb(poly)
    pts=cv2.boxPoints(((obb['cx'],obb['cy']),(obb['width'],obb['height']),obb['angle']))
    rr=claw_capsule(obb,'rockbolt',w,h) if kind=='rockbolt' else None
    angle=(obb['angle']+(90 if obb['width']<obb['height'] else 0)+90)%180-90
    return dict(obb=obb,corners=pts.tolist(),direction=angle,capsule=rr,area=abs(cv2.contourArea(np.float32(poly))))
def clean_points(sid,pts,labels=False,limit=1800):
    check(isinstance(pts,list) and len(pts)<=limit,'点数超过限制')
    W,H=SIZES[sid]
    for p in pts:
        check(isinstance(p,list) and len(p)==(3 if labels else 2) and all(type(z) in (float,int) and math.isfinite(z) for z in p),'坐标异常')
        check(0<=p[0]<W and 0<=p[1]<H,'坐标超出原图')
        if labels:check(p[2] in (0,1),'点标签应为正点或负点')
    return pts
def box_of(sid,b):
    if b is None:return None
    check(isinstance(b,list) and len(b)==4,'提示框格式有误')
    clean_points(sid,[b[:2],b[2:]])
    check(b[2]-b[0]>2 and b[3]-b[1]>2,'提示框太小')
    return b
def canonical(sid,item,old=None):
    check(isinstance(item,dict),'实例异常')
    label=item.get('label')
    check(label in ['rockbolt','material'],'仅支持锚杆或煤粒')
    key=item.get('id')
    check(isinstance(key,str) and re.fullmatch('[a-zA-Z0-9_:-]{1,128}',key),'实例标识异常')
    pts=clean_points(sid,item.get('polygon'))
    check(len(pts)>=3 and cv2.contourArea(np.float32(pts))>=9,'轮廓太小，请重新选点')
    flags=[]
    if not simple_ring(pts):
        check(old is not None and old['polygon']==pts,'轮廓自交或有重合顶点，请撤销后调整')
        flags.append('check_boundary')
    geo=geom(sid,label,pts)
    check(min(geo['obb']['width'],geo['obb']['height'])>=1,'轮廓过窄')
    points=clean_points(sid,item.get('points',[]),True,48)
    box=box_of(sid,item.get('box'))
    source=item.get('source','manual')
    check(source in ('baseline','sam3','manual','adjusted'),'来源异常')
    if old is None and source=='baseline':source='manual'
    quality=item.get('quality')
    if not isinstance(quality,(float,int)) or not math.isfinite(quality):quality=None
    raw=item.get('raw_sha')
    if raw is not None:
        check(isinstance(raw,str) and bool(re.fullmatch('[0-9a-f]{64}',raw)),'掩膜标识错误')
    return dict(id=key,label=label,polygon=pts,points=points,box=box,source=source,quality=quality,
                token=item.get('token'),raw_sha=raw,flags=flags,**geo)

def snapshot():
    mp=read(DATA/'source_map.json')
    data={}
    with closing(readonly(DATA/'labels.db')) as db:
        db.execute('BEGIN')
        for f in FRAMES:
            sid=f['short']
            file_id=NEW+':'+sid
            row=db.execute('SELECT * FROM image_items WHERE id=? AND dataset_id=?',(file_id,NEW)).fetchone()
            assert row and row['source_checksum']==f['sha256']
            meta=mp['samples'][f['sample_id']]
            lut={a['linked_polygon_id']:a['ann_id'] for a in meta['annotations']}
            records=db.execute("""select a.*,c.name as cls from annotations a join class_labels c on a.class_id=c.id
                                where a.image_id=? and a.dataset_id=? and a.type='polygon' order by a.kind,a.created_at,a.id""",(file_id,NEW)).fetchall()
            num={a:i for i,a in enumerate(f['keys'])}
            items=[]
            for r in records:
                key=lut.get(r['id'],'new:'+r['id'])
                item=dict(id=key,label='rockbolt' if r['kind']=='foreign' else 'material',source='baseline',polygon=json.loads(r['polygon']))
                obj=canonical(sid,item,item)
                items.append(obj)
            items.sort(key=lambda x:num.get(x['id'],999))
            data[sid]=dict(sid=sid,image=f['file_name'],sha256=f['sha256'],source_id=f['sample_id'],source_version=row['version'],
                        width=f['width'],height=f['height'],old_capsule=f['cap'],originals={a['ann_id']:a['poly'] for a in f['annotations']},
                        ordinal=num,items=items,version=0,saved=None)
    return data

def masks(frame):
    for i,item in enumerate(frame['items']):
        mat=np.zeros((frame['height'],frame['width']),np.uint8)
        cv2.fillPoly(mat,[np.rint(item['polygon']).astype(np.int32)],255)
        ok,buf=cv2.imencode('.png',mat)
        assert ok
        yield f"masks/{i:03d}_{item['label']}.png",buf.tobytes()

def bundle(frame,work):
    meta={k:v for k,v in frame.items() if k not in ('items','originals','ordinal','old_capsule')}
    segmentation=[];obb=[]
    for i,it in enumerate(frame['items']):
        key=dict(id=it['id'],label=it['label'],source=it['source'])
        raw=it.get('raw_sha')
        filename=None
        if raw:
            filename=f'raw/{raw}.png'
            directory=work/frame['sid']
            existing=sorted(directory.glob('v[0-9]*/'+filename))
            path=existing[-1] if existing else raw_path(frame['sid'],raw)
            check(path.is_file() and digest(path)==raw,'原始预测丢失，请重新点选该对象')
            if not any(row['sam3_raw']==filename for row in segmentation):
                yield filename,path.read_bytes()
        segmentation.append(dict(**key,polygon=it['polygon'],mask=f"masks/{i:03d}_{it['label']}.png",sam3_raw=filename))
        obb.append(dict(**key,obb=it['obb'],corners=it['corners'],capsule=it['capsule']))
    for name,obj in [('frame.json',frame),('polygon.json',dict(**meta,items=segmentation)),('obb.json',dict(**meta,items=obb))]:
        yield name,json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    yield from masks(frame)

class Store:
    def __init__(self,work):
        self.work=work
        self.lock=threading.RLock()
        work.mkdir(exist_ok=True,parents=True)
        base=work/'reference.json'
        if not base.exists():
            data=snapshot()
            tmp=work/(uuid.uuid4().hex+'.tmp')
            tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8')
            if not base.exists():tmp.rename(base)
        self.data=read(base)
        if set(self.data)!=set(IMAGES):raise RuntimeError('样本清单不匹配')
        for f in FRAMES:assert self.data[f['short']]['sha256']==f['sha256']
    def get(self,sid):
        if sid not in IMAGES:raise HTTPException(404,'未找到该样本')
        with self.lock:
            paths=sorted((self.work/sid).glob('v[0-9]*/frame.json'))
            return read(paths[-1]) if paths else self.data[sid]
    def save(self,sid,payload):
        with self.lock:
            current=self.get(sid)
            if payload.get('version')!=current['version']:raise HTTPException(409,'磁盘版本已更新。请先保留本页内容，另开页面检查最新版本。')
            objs=payload.get('items')
            check(isinstance(objs,list) and len(objs)<=128,'对象过多')
            before={r['id']:r for r in current['items']}
            for orig in self.data[sid]['items']:before.setdefault(orig['id'],orig)
            clean=[canonical(sid,i,before.get(i.get('id')) if isinstance(i,dict) and isinstance(i.get('id'),str) else None) for i in objs]
            check(len({x['id'] for x in clean})==len(clean),'出现重复实例')
            check(sum(x['label']=='rockbolt' for x in clean)<=1,'本次试标每帧只保留一根锚杆')
            version=current['version']+1
            f=dict(current,items=clean,version=version,saved=stamp())
            folder=self.work/sid
            temp=folder/('.pending-'+uuid.uuid4().hex)
            temp.mkdir(parents=True)
            for name,body in bundle(f,self.work):
                p=temp/name
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(body)
            temp.rename(folder/f'v{version:06d}')
            return f

def make_app(work,port):
    model=Engine()
    store=Store(work)
    @asynccontextmanager
    async def lifespan(app):
        threading.Thread(target=model.warm,daemon=True).start()
        yield
    app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    @app.middleware("http")
    async def guard(request:Request,call_next):
        hosts={f'127.0.0.1:{port}',f'localhost:{port}'}
        if request.headers.get('host') not in hosts or (request.headers.get('origin') and request.headers.get('origin') not in {'http://'+h for h in hosts}):
            return JSONResponse({'detail':'仅限本机同源访问'},403)
        if request.method=='POST' and (request.headers.get('content-type','').split(';')[0]!='application/json' or request.headers.get('x-rod-ui')!='1'):
            return JSONResponse({'detail':'请求类型不匹配'},403)
        if int(request.headers.get('content-length','0'))>4000000:
            return JSONResponse({'detail':'请求过大'},413)
        resp=await call_next(request)
        resp.headers.update({'X-Content-Type-Options':'nosniff','Cache-Control':'no-store','Referrer-Policy':'no-referrer',
              'Content-Security-Policy':"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; connect-src 'self'"})
        return resp
    @app.get('/')
    def index():return FileResponse(BASE/'index.html')
    @app.get('/asset/{name}')
    def asset(name:str):
        if name not in ['editor.js','editor.css','icons.svg']:raise HTTPException(404)
        return FileResponse(BASE/name)
    @app.get('/image/{sid}')
    def image(sid:str):
        if sid not in IMAGES:raise HTTPException(404)
        return FileResponse(IMAGES[sid],media_type='image/jpeg')
    @app.get('/api/state')
    def state():
        return dict(app='rod-sam3',test=work!=BASE/'work',status=model.status,error=model.error,
                    ready=sorted(model.ready),loading=model.loading,cache=model.warm_log,
                    frames=[dict(sid=f['sid'],count=len(f['items']),version=f['version'],image=f['image']) for f in map(store.get,IMAGES)])
    @app.get('/api/frame/{sid}')
    def get_frame(sid:str):return dict(frame=store.get(sid),initial=store.data[sid]['items'])
    @app.get('/api/export')
    def export():
        b=io.BytesIO()
        with store.lock,zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for sid in IMAGES:
                frame=store.get(sid)
                for name,body in bundle(frame,store.work):z.writestr(sid+'/'+name,body)
        return Response(b.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="SAM3_8frames.zip"'})
    @app.post('/api/{sid}/save')
    def save(sid:str,payload:dict):return store.save(sid,payload)
    @app.post('/api/{sid}/fit')
    def fit(sid:str,payload:dict):
        store.get(sid)
        return canonical(sid,payload)
    @app.post('/api/{sid}/predict')
    def predict(sid:str,payload:dict):
        store.get(sid)
        points=clean_points(sid,payload.get('points',[]),True,48)
        b=box_of(sid,payload.get('box'))
        label=payload.get('label')
        check(label in ['rockbolt','material'],'对象类别有误')
        check(any(p[2] for p in points) or b,'请先添加正点或提示框')
        if model.status!='ready':raise HTTPException(503,model.error or '模型尚未加载')
        candidates,ms=model.predict(sid,points,b)
        return dict(took_ms=ms,candidates=[dict(**v,**geom(sid,label,v['polygon'])) for v in candidates])
    @app.post('/api/{sid}/brush')
    def brush(sid:str,payload:dict):
        store.get(sid)
        path=clean_points(sid,payload.get('path',[]),limit=6000)
        check(len(path)>0,'画笔轨迹为空')
        item=payload.get('item')
        check(isinstance(item,dict),'请选择对象')
        ring=clean_points(sid,item.get('polygon'))
        check(len(ring)>=3,'请先生成轮廓')
        mode=payload.get('mode');radius=payload.get('radius')
        check(mode in ('add','erase') and type(radius) is int and 1<=radius<=80,'画笔参数无效')
        w,h=SIZES[sid]
        m=np.zeros((h,w),np.uint8)
        cv2.fillPoly(m,[np.rint(ring).astype('int32')],1)
        stroke=np.rint(path).astype('int32')
        ink=np.zeros_like(m)
        cv2.polylines(ink,[stroke],False,1,radius*2-1)
        for p in [stroke[0],stroke[-1]]:cv2.circle(ink,tuple(p),radius,1,-1)
        if mode=='add':
            check(bool((m&ink).any()),'增加区域要与原轮廓相交')
            m|=ink
        else:m[ink>0]=0
        check(cv2.connectedComponents(m)[0]==2,'笔画会切断或清空实例，已保留原轮廓')
        _,tree=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        check(tree is not None and len(tree[0])==1,'单条多边形不能保存内孔，请从边缘擦除')
        v=outline(m,[],[],.6)
        check(v is not None,'请缩小画笔或调整边缘')
        return canonical(sid,dict(item,polygon=v['polygon'],source='adjusted',quality=None))
    return app

if __name__=='__main__':
    import asyncio
    parser=argparse.ArgumentParser()
    parser.add_argument('--qa',action='store_true')
    args=parser.parse_args()
    port=5209 if args.qa else 5199
    work=BASE/'.runtime'/'test'/uuid.uuid4().hex if args.qa else BASE/'work'
    server=uvicorn.Server(uvicorn.Config(make_app(work,port),host='127.0.0.1',port=port,access_log=False))
    async def run():
        flag=BASE/f'stop-{port}.signal'
        prev=flag.read_bytes() if flag.exists() else b''
        task=asyncio.create_task(server.serve())
        while not task.done():
            await asyncio.sleep(.4)
            if flag.exists() and flag.read_bytes()!=prev:
                server.should_exit=True
        await task
    asyncio.run(run())
