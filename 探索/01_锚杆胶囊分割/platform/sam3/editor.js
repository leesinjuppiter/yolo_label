'use strict';
const $=id=>document.getElementById(id), all=q=>Array.from(document.querySelectorAll(q));
const icons={
 logo:'M4 9V4h5 M15 4h5v5 M20 15v5h-5 M9 20H4v-5 M7 15l9-7 2 2-9 7z',
 point:'M4 3l15 8-7 2-3 7z M16 4v4 M14 6h4 M19 16v5 M16.5 18.5h5',
 nodes:'M5 5h4v4H5z M16 3h4v4h-4z M13 16h4v4h-4z M9 6l7-1 M18 7l-3 9 M7 9l6 8',
 brush:'M10 13L19 3q3-2 2 2l-8 11 M10 13C4 12 7 19 2 20q12 2 11-4z',
 eraser:'M8 20l-6-6L14 2l7 7-11 11H8z M7 9l7 7 M10 20h12',
 square:'M4 8V4h4 M16 4h4v4 M4 16v4h4 M20 16v4h-4 M11 4h2 M4 11v2 M20 11v2 M11 20h2',
 draw:'M3 6l10-3 8 9-8 9L4 17z M4 6h1 M12 3h1 M13 21h1 M20 12h1',
 hand:'M6 13V7a1.7 1.7 0 0 1 3.4 0v4-7a1.7 1.7 0 0 1 3.4 0v7-6a1.7 1.7 0 0 1 3.4 0v7-3.5a1.7 1.7 0 0 1 3.4 0V15c0 9-10 9-14 3l-3-4c-1-2 1-3 3.4-1z',
 undo:'M9 5L3 11l6 6 M3 11h11a6 6 0 0 1 6 6v2',
 redo:'M15 5l6 6-6 6 M21 11H10a6 6 0 0 0-6 6v2',
 help:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M9 9a3 3 0 1 1 4 3c-1 0-1 1-1 2 M12 17h.01',
 save:'M5 3h12l4 4v14H3V3z M8 3v6h8V3 M8 21v-7h8v7',
 export:'M12 3v12 M6 9l6 6 6-6 M4 15v5h16v-5',
 focus:'M3 9V3h6 M15 3h6v6 M21 15v6h-6 M3 15v6h6 M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
 trash:'M3 6h18 M6 6l1 15h10l1-15 M9 6V3h6v3 M10 10v7 M14 10v7',
 prev:'M15 5l-7 7 7 7',next:'M9 5l7 7-7 7',
 eye:'M2 12Q12-3 22 12Q12 27 2 12z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0'
};
for(const n of all('[data-ico]'))n.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[n.dataset.ico]+'"/></svg>';
const canvas=$('scene'),c=canvas.getContext('2d'),copy=structuredClone;
let server=null,frame=null,initial=[],image,enhanced,items=[],selected=null,label='rockbolt',tool='sam',prompt='1',points=[],box=null,drawn=[],candidates=[],pick=0;
let past=[],future=[],savedKey='',drag=null,cursor=null,space=false,raw=false,lock=false,waiting=false,requestId=0,lastMs=0,queued=false,timer,hasError='',fitMode='roi';
let view={s:1,x:0,y:0},W=0,H=0;
const active=()=>items.find(a=>a.id===selected),prev=()=>candidates[pick],pending=()=>!!(points.length||drawn.length||box);
const changed=()=>!!frame&&JSON.stringify(items)!==savedKey;
const dirty=()=>changed()||pending()||lock;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const toS=p=>[p[0]*view.s+view.x,p[1]*view.s+view.y];
const toI=p=>[(p[0]-view.x)/view.s,(p[1]-view.y)/view.s];
function inImg([x,y]){return x>=0&&y>=0&&x<frame.width&&y<frame.height}
function bound([x,y]){return [clamp(Math.round(x),0,frame.width-1),clamp(Math.round(y),0,frame.height-1)]}
const idOf=a=>{const n=frame.ordinal[a.id];return a.label==='rockbolt'?'R00':n!=null?'C'+String(n).padStart(2,'0'):'N'+a.id.slice(-4).toUpperCase()};
const kind=a=>a.label==='rockbolt'?'锚杆':'煤粒';
function toast(s,bad=false){clearTimeout(timer);$('toast').hidden=false;$('toast').textContent=s;$('toast').className=bad?'error':'';timer=setTimeout(()=>$('toast').hidden=true,bad?4500:2400)}
function busy(s=''){$('busy').textContent=s;$('busy').hidden=!s}
async function api(url,body){
 const r=await fetch('/api/'+url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Rod-UI':'1'},body:JSON.stringify(body)});
 const val=await r.json();if(!r.ok)throw Error(typeof val.detail==='string'?val.detail:'请求失败 '+r.status);return val
}
function rail(){
 $('rail').replaceChildren();
 for(const [i,t] of server.frames.entries()){
  const b=document.createElement('button');b.dataset.sid=t.sid;b.title=t.image;
  b.className=frame?.sid===t.sid?'chosen':'';
  b.innerHTML='<img alt="" src="/image/'+t.sid+'"><div class="meta">'+t.sid+(t.version?'<em>✓</em>':'')+'<small>'+t.count+' 个</small></div>';
  b.onclick=()=>open(i);$('rail').append(b)
 }
 $('count').textContent=server.frames.length+' 帧';
 const idx=server.frames.findIndex(t=>t.sid===frame?.sid);
 $('counter').textContent=(idx+1)+' / '+server.frames.length;
 $('prev').disabled=idx<1;$('next').disabled=idx>=server.frames.length-1;
 $('rail').querySelector('.chosen')?.scrollIntoView({block:'nearest',inline:'nearest'});
}
function step(n){if(frame)open(server.frames.findIndex(t=>t.sid===frame.sid)+n)}
async function open(i){
 if(lock||!server.frames[i]||server.frames[i].sid===frame?.sid)return;
 if(dirty()&&!confirm('当前帧还有未保存的更改。放弃更改并切换样本？'))return;
 lock=true;drag=null;requestId++;busy('读取样本…');
 try{
  const sid=server.frames[i].sid,newImg=new Image();newImg.src='/image/'+sid;
  const [r]=await Promise.all([api('frame/'+sid),newImg.decode()]);
  frame=r.frame;initial=r.initial;items=frame.items;image=newImg;
  enhanced=document.createElement('canvas');enhanced.width=frame.width;enhanced.height=frame.height;
  const ctx=enhanced.getContext('2d');ctx.filter='brightness(1.65)';ctx.drawImage(image,0,0);
  selected=items.find(a=>a.label==='rockbolt')?.id||null;label='rockbolt';tool='sam';prompt='1';cursor=null;
  past=[];future=[];savedKey=JSON.stringify(items);clearTemp();rail();
  $('filename').textContent=sid+'   /   '+frame.image;
  fit('roi')
 }catch(e){toast(e.message,true)}finally{lock=false;busy();sync()}
}
async function status(){
 try{
  const info=await api('state');const first=!server;
  if(first)server=info;
  Object.assign(server,{status:info.status,error:info.error,ready:info.ready,loading:info.loading});
  const h=$('health');h.className=info.status==='failed'?'bad':info.ready.length===8?'good':'';
  h.textContent=info.status==='failed'?'SAM3 不可用':info.ready.length===8?'SAM3 就绪 · 8/8':info.status==='loading'?'SAM3 加载中':'编码中 · '+info.ready.length+'/8';
  h.title=info.error||'CPU · 特征缓存 '+info.ready.join(' ');
  if(first){const chosen=new URLSearchParams(location.search).get('frame');await open(Math.max(0,info.frames.findIndex(f=>f.sid===chosen)))}
  if(info.status==='failed')toast(info.error,true);
  else if(info.ready.length<8)setTimeout(status,1500)
 }catch(e){$('health').textContent='连接中断';setTimeout(status,3000)}
}
function fit(which){
 if(!frame)return;
 fitMode=which;
 let bounds=[0,0,frame.width,frame.height];
 const a=prev()||active();
 if(which==='focus'&&a){const xs=a.polygon.map(p=>p[0]),ys=a.polygon.map(p=>p[1]);bounds=[Math.min(...xs)-30,Math.min(...ys)-30,Math.max(...xs)+30,Math.max(...ys)+30]}
 if(which==='roi'){
   const r=(label==='rockbolt'&&prev()?.capsule)||items.find(o=>o.capsule)?.capsule||frame.old_capsule;
   if(r){const b=r.bbox;bounds=[b.x-30,b.y-30,b.x+b.width+30,b.y+b.height+30]}
 }
 const [x,y,X,Y]=bounds;
 const s=Math.min((W-22)/(X-x),(H-48)/(Y-y),10);
 view={s,x:W/2-s*(X+x)/2,y:H/2-s*(Y+y)/2};paint()
}
function zoom(p,f){
 fitMode='';
 const [x,y]=toI(p),s=clamp(view.s*f,.12,30);
 view={x:p[0]-s*x,y:p[1]-s*y,s};paint()
}
function clearTemp(){
 requestId++;points=[];box=null;candidates=[];pick=0;drawn=[];waiting=false;hasError='';busy()
}
function snapshot(){return copy({items,selected,label,points,box,candidates,pick,drawn,tool,prompt,lastMs})}
function remember(before=snapshot()){
 past.push(before);if(past.length>80)past.shift();future=[]
}
function restore(src,dst){
 if(!src.length||lock||drag)return;
 dst.push(snapshot());const s=src.pop();clearTemp();
 ({items,selected,label,points,box,candidates,pick,drawn,tool,prompt,lastMs}=s);sync();
 if((points.length||box)&&!candidates.length)predict()
}
const undo=()=>restore(past,future),redo=()=>restore(future,past);
function cancel(){
 if(lock||!frame)return;
 if(drag){drag=null;paint();return}
 if(pending()){remember();clearTemp();prompt='1';sync()}
}
function choose(id,cl,action=tool){
 if(lock)return;
 if(pending()&&!confirm('放弃尚未确认的预览？'))return;
 clearTemp();selected=id;label=cl;tool=action;prompt='1';sync();
}
function useTool(t){
 if(lock||!frame)return;
 if(t===tool)return;
 if(pending()&&!confirm('当前预览尚未确认。放弃预览并换工具？'))return;
 clearTemp();tool=t;prompt='1';sync()
}
function list(){
 const el=$('list');const top=el.scrollTop;el.replaceChildren();
 for(const a of items){
  const b=document.createElement('button');
  b.className=(a.id===selected?'on ':'')+(a.flags?.length?'flag':'');b.dataset.id=a.id;
  const mark=document.createElement('i');mark.className='dot '+(a.label==='rockbolt'?'rod':'coal');
  const tip=document.createElement('span');tip.textContent=a.flags?.length?'检查边界':a.polygon.length+' 点';
  b.append(mark,document.createTextNode(idOf(a)+' '+kind(a)),tip);
  b.onclick=()=>{if(selected===a.id)fit('focus');else choose(a.id,a.label,tool==='draw'?'edit':tool)};
  b.title='选中，再点一次放大';el.append(b)
 }
 el.scrollTop=top;$('total').textContent=items.length
}
function sync(){
 if(!frame)return;
 all('[data-tool]').forEach(b=>b.setAttribute('aria-pressed',String(tool===b.dataset.tool)));
 all('[data-prompt]').forEach(b=>b.classList.toggle('on',b.dataset.prompt===prompt));
 $('prompts').hidden=tool!=='sam';$('edits').hidden=tool==='sam';
 $('brushSetting').hidden=!['add','erase'].includes(tool);
 const hint={edit:'拖动顶点 · 点边加点 · 右键删点 · Alt 拖动整体',add:'沿边缘补画',erase:'从边缘向内擦除',draw:'逐点绘制，点起点闭合，右键退一步',pan:'拖动平移，滚轮缩放'};
 $('hint').textContent=hint[tool]||'';
 $('undo').disabled=!past.length||lock;$('redo').disabled=!future.length||lock;
 const x=prev()||active(),rod=label==='rockbolt',a=active();
 $('rod').classList.toggle('on',rod);$('coal').classList.toggle('on',!rod&&!selected);
 $('version').textContent=frame.version?'版本 '+frame.version:'初始副本';
 $('instance').textContent=a?idOf(a)+'  '+kind(a):rod?'新锚杆':'新煤粒';
 $('num').textContent=tool==='sam'?points.filter(p=>p[2]).length+' 正 · '+points.filter(p=>!p[2]).length+' 负'+(box?' · 有框':''):x?.polygon?.length?x.polygon.length+' 顶点':'';
 $('tip').textContent=tool==='sam'?(a?'确认后更新当前实例。若要另标煤粒，请先点“新建煤粒”。':'直接点击目标，按 Enter 确认后可继续标下一颗。'):tool==='draw'?(a?'手绘确认后将替换当前轮廓。':'手绘新实例。'):tool==='edit'?'按 Shift 从边界拖到另一处边界，重描较短一段。右键删除顶点。':tool==='pan'?'按 F 聚焦胶囊，按 0 看全图。':'选好实例后沿边缘拖动。用 [ 和 ] 快速调整笔刷。';
 $('refine').hidden=!!(lock||pending()||!a||(!a.points?.length&&!a.box));
 if(a?.flags?.includes('check_boundary')&&!pending())$('tip').textContent='旧轮廓有边界相触或重合点。可重新点选或从边缘补画修复，未修改时按原样保存。';
 $('preview').hidden=tool!=='sam'||!pending();$('actions').hidden=!pending();
 $('accept').disabled=lock||waiting||!(prev()||drawn.length>=3);
 $('remove').disabled=!a||lock||pending();$('save').disabled=lock||waiting||!dirty()||(pending()&&$('accept').disabled);
 $('export').classList.toggle('disabled',dirty());$('export').setAttribute('aria-disabled',String(dirty()));
 $('timing').textContent=waiting?'推理中':candidates.length?lastMs+' ms':'';
 $('choices').replaceChildren();
 candidates.forEach((r,i)=>{const b=document.createElement('button');b.textContent=(i+1)+' · '+Math.round(r.score*100);b.title='候选 '+(i+1)+'，模型预测质量分 '+r.score.toFixed(3);b.classList.toggle('on',i===pick);b.onclick=()=>{pick=i;sync()};$('choices').append(b)});
 $('warn').textContent=hasError||(prev()&&(prev().missed||prev().wrong)?'有提示点未满足，可继续加点或改选候选。':prev()?.discarded>100?'存在分离区域，预览保留提示主轮廓。':'');
 $('dynamic').textContent=prev()?'候选预览':'自动拟合';
 const data=$('measure');data.replaceChildren();
 if(x){
  const o=x.obb,p=x.capsule;
  const rows=[['框中心',[o.cx,o.cy].map(v=>v.toFixed(1)).join(', ')],['长 × 宽',[Math.max(o.width,o.height),Math.min(o.width,o.height)].map(v=>v.toFixed(1)).join(' × ')+' px'],['长轴角',x.direction.toFixed(1)+'°']];
  if(p)rows.push(['胶囊',p.tier+' 档 · '+Math.round(p.width)+' × '+Math.round(p.height)+' px']);
  else rows.push(['轮廓面积',Math.round(x.area).toLocaleString()+' px²']);
  for(const [title,value] of rows){const k=document.createElement('dt'),v=document.createElement('dd');k.textContent=title;v.textContent=value;data.append(k,v)}
 }else data.textContent='确认轮廓后生成几何参数';
 $('progress').textContent=pending()?'等待确认':changed()?'有未保存修改':frame.version?'两套标注已保存':'未修改';
 $('progress').className=dirty()?'changed':'';
 list();paint()
}
async function predict(){
 const token=++requestId;
 candidates=[];pick=0;hasError='';
 if(!points.some(p=>p[2])&&!box){waiting=false;busy();sync();return}
 waiting=true;busy('SAM3 计算中…');sync();
 try{
   const res=await api(frame.sid+'/predict',{label,points,box});
   if(token!==requestId)return;
   lastMs=res.took_ms;
   candidates=res.candidates;
   if(!candidates.length)hasError='未找到合适轮廓，请补充正点或框选。'
 }catch(e){if(token===requestId)hasError=e.message}
 finally{if(token===requestId){waiting=false;busy();sync()}}
}
function addPoint(p,type){
 if(type===0&&!points.some(a=>a[2])&&!box){toast('先在目标内部加一个正点');return}
 if(points.length>=48){toast('本次提示最多 48 点');return}
 remember();points.push([...p,type]);predict()
}
function payload(o){return {id:o.id,label:o.label,polygon:o.polygon,points:o.points||[],box:o.box||null,source:o.source,quality:o.quality??null,token:o.token??null,raw_sha:o.raw_sha??null}}
function put(newObj,again=false){
 const index=items.findIndex(o=>o.id===newObj.id);
 if(index>=0)items[index]=newObj;else items.push(newObj);
 selected=again?null:newObj.id;label=newObj.label;
 clearTemp();prompt='1'
}
async function changePoly(poly,item=active(),before=snapshot(),fresh=false){
 if(!frame||lock)return false;
 const result={...(item&&tool!=='draw'?payload(item):{}),id:item?.id||'new:'+crypto.randomUUID(),label:item?.label||label,polygon:poly,source:item?'adjusted':'manual',quality:null};
 lock=true;
 try{
  const revised=await api(frame.sid+'/fit',result);
  remember(before);put(revised,fresh&&!item&&label==='material');return true
 }catch(e){toast(e.message,true);return false}
 finally{lock=false;sync()}
}
async function accept(){
 if(lock||waiting||!pending())return false;
 if(tool==='draw'){
  if(drawn.length<3){toast('至少需要 3 个顶点');return false}
  return changePoly(drawn,active(),snapshot(),true)
 }
 const v=prev();if(!v)return false;
 if((v.missed||v.wrong)&&!confirm('候选没有满足所有正负点，仍然使用此轮廓？'))return false;
 remember();const fresh=!selected;
 const obj={...v,label,id:selected||'new:'+crypto.randomUUID(),source:'sam3',quality:v.score,points:copy(points),box:copy(box),flags:[]};
 const out=payload(obj);Object.assign(out,{obb:v.obb,corners:v.corners,direction:v.direction,capsule:v.capsule,area:v.area,flags:[]});
 put(out,fresh&&label==='material');sync();toast(fresh&&label==='material'?'已添加 · 继续点下一颗煤粒':label==='rockbolt'?'已确认轮廓 · 胶囊与旋转框同步更新':'已更新煤粒轮廓与旋转框');
 return true
}
async function save(){
 if(!frame||lock||waiting||drag)return;
 if(pending()&&!(await accept()))return;
 if(!changed())return;
 lock=true;busy('写入独立试用库…');sync();
 try{
  const r=await api(frame.sid+'/save',{version:frame.version,items:items.map(payload)});
  frame=r;items=r.items;savedKey=JSON.stringify(items);
  const v=server.frames.find(o=>o.sid===r.sid);v.version=r.version;v.count=items.length;rail();toast('已保存 v'+r.version+' · 多边形、掩膜与 OBB')
 }catch(e){toast(e.message,true)}
 finally{lock=false;busy();sync()}
}
function remove(){
 const a=active();if(!a||lock||pending())return;
 if(!confirm('删除 '+idOf(a)+' '+kind(a)+'？可使用撤销恢复。'))return;
 remember();items=items.filter(o=>o.id!==selected);selected=null;clearTemp();sync()
}
async function strokeFinish(d){
 if(!active())return;lock=true;
 try{
  const result=await api(frame.sid+'/brush',{item:payload(active()),path:d.path,radius:d.r,mode:d.type});
  remember();put(result)
 }catch(e){toast(e.message,true)}
 finally{lock=false;sync()}
}
function polygon(ctx,points,close=true){
 ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));if(close)ctx.closePath()
}
function ring(ctx,shape,color,width,fill='',dash=[]){
 const p=shape.map(toS);polygon(ctx,p);ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);
 if(fill){ctx.fillStyle=fill;ctx.fill()}ctx.stroke();ctx.setLineDash([])
}
function dot(ctx,p,r,color,outline='#101d25'){
 ctx.beginPath();ctx.arc(...p,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.lineWidth=1.25;ctx.strokeStyle=outline;ctx.stroke()
}
function capsule(ctx,a,old){
 if(!a)return;
 ctx.save();ctx.translate(...toS([a.cx,a.cy]));ctx.rotate(a.angle*Math.PI/180);
 ctx.beginPath();ctx.roundRect(-a.width*view.s/2,-a.height*view.s/2,a.width*view.s,a.height*view.s,a.r*view.s);
 ctx.lineWidth=old?1.3:1.65;ctx.strokeStyle=old?'#e9ddfa':'#83cbff';ctx.setLineDash(old?[2,5]:[9,5]);ctx.stroke();ctx.restore()
}
function nearby(p,poly){
 let vd=Infinity,ed=Infinity,vi=-1,ei=-1,pt;
 const arr=poly.map(toS);
 for(let i=0;i<arr.length;i++){
  const a=arr[i],b=arr[(i+1)%arr.length],d=dist(a,p);
  if(d<vd){vd=d;vi=i}
  const dx=b[0]-a[0],dy=b[1]-a[1];
  const t=clamp(((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy||1),0,1);
  const proj=[a[0]+dx*t,a[1]+dy*t],e=dist(p,proj);
  if(e<ed){ed=e;ei=i;pt=proj}
 }
 return {vd,ed,vi,ei,pt}
}
function target(p){
 const hit=items.filter(a=>{polygon(c,a.polygon.map(toS));return c.isPointInPath(p[0]*ratio,p[1]*ratio)});
 return hit.sort((a,b)=>a.area-b.area)[0]
}
function live(){return drag?.poly||active()?.polygon}
function artwork(ctx,lens=false){
 const ctxImg=$('bright').checked&&!raw?enhanced:image;
 ctx.drawImage(ctxImg,view.x,view.y,frame.width*view.s,frame.height*view.s);
 if(raw)return;
 const solo=$('solo').checked,old=$('old').checked,mask=$('mask').checked,boxes=$('obb').checked;
 const cap=prev()?.capsule||items.find(o=>o.label==='rockbolt')?.capsule;
 if(old)capsule(ctx,frame.old_capsule,true);
 if($('cap').checked)capsule(ctx,cap,false);
 if(old)for(const [k,ps] of Object.entries(frame.originals))if(!solo||k===selected)ring(ctx,ps,'#f0dbfe',1.5,'',[2,4]);
 const editing=tool==='edit'||tool==='add'||tool==='erase';
 for(const a of items){
  const hi=a.id===selected;
  if(solo&&!hi||hi&&prev())continue;
  const color=a.label==='rockbolt'?'#37efd0':'#ffbd4d';
  if(boxes&&(!editing||!hi||!drag))ring(ctx,a.corners,hi?'#ffef98':'#ffe3a68c',hi?1.4:1,'',[5,4]);
  if(mask||hi)ring(ctx,hi?live():a.polygon,hi?(editing?'#8cfcff':color):color+'ce',hi?2:1.2,hi?color+'31':color+'0d')
 }
 if(prev()){
  const a=prev();
  if(boxes)ring(ctx,a.corners,'#ffda76',1.6,'',[6,4]);
  ring(ctx,a.polygon,'#6cffe2',2.1,'#12e4b951')
 }
 if(drag?.type==='trace'){
  polygon(ctx,drag.path.map(toS),false);ctx.strokeStyle='#fff48a';ctx.lineWidth=2.5;ctx.stroke();
  if(cursor){const h=nearby(cursor,active().polygon);if(h.ed<18)dot(ctx,h.pt,6,'#70ffc4')}
 }
 if(tool==='edit'&&active()&&!lens&&drag?.type!=='trace'){
  const line=live(),hit=cursor&&nearby(cursor,line);
  line.forEach((q,i)=>{
   const pt=toS(q);
   if((cursor&&dist(pt,cursor)<51)||(line.length<=12))dot(ctx,pt,hit?.vi===i&&hit.vd<11?5.6:3.4,hit?.vi===i&&hit.vd<11?'#ffe084':'#f4ffff')
  });
  if(hit&&hit.vd>10&&hit.ed<=9&&!drag)dot(ctx,hit.pt,4,'#60eda5')
 }
 if(brush()&&cursor&&!lens){
  const stroke=drag?.path?.map(toS),r=view.s*Number($('radius').value);
  const color=tool==='add'?'#4cf7cb':'#ff7488';
  if(stroke){
   ctx.save();ctx.strokeStyle=color+'aa';ctx.lineCap=ctx.lineJoin='round';ctx.lineWidth=r*2;
   polygon(ctx,stroke,false);ctx.stroke();ctx.restore()
  }
  ctx.beginPath();ctx.arc(...cursor,r,0,Math.PI*2);ctx.lineWidth=1.8;ctx.strokeStyle=color;ctx.stroke()
 }
 if(tool==='sam'){
  const b=drag?.type==='box'?rect(drag.start,drag.last):box;
  if(b)ring(ctx,[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]],'#fff4ac',1.7,'#fffcba13',[4,3]);
  for(const [x,y,t] of points){
    const p=toS([x,y]);dot(ctx,p,lens?3:7.8,t?'#007356':'#c53249','#fff');
    if(!lens){ctx.lineWidth=1.9;ctx.strokeStyle='#fff';ctx.beginPath();ctx.moveTo(p[0]-4,p[1]);ctx.lineTo(p[0]+4,p[1]);if(t){ctx.moveTo(p[0],p[1]-4);ctx.lineTo(p[0],p[1]+4)}ctx.stroke()}
  }
 }
 if(drawn.length){
  polygon(ctx,drawn.map(toS).concat(cursor?[cursor]:[]),false);ctx.strokeStyle='#88ffd7';ctx.lineWidth=2;ctx.stroke();
  drawn.forEach((p,i)=>dot(ctx,toS(p),i===0?5:3,'#fff'))
 }
}
let ratio=1;
function paint(){
 if(queued)return;queued=true;
 requestAnimationFrame(()=>{
  queued=false;if(!image||!W||!frame)return;
  c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,W,H);artwork(c);
  if(cursor&&$('magnify').checked&&!raw&&['sam','edit','add','erase','draw'].includes(tool)&&!space&&inImg(toI(cursor))&&W>400){
    const [cx,cy]=cursor,r=64;const x=cx>W-r*2-52?cx-r-33:cx+r+33,y=clamp(cy-60,r+9,H-r-9);
    c.save();c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.clip();c.fillStyle='#112029';c.fillRect(x-r,y-r,r*2,r*2);
    c.translate(x,y);c.scale(2.8,2.8);c.translate(-cx,-cy);artwork(c,true);c.restore();
    c.strokeStyle='#e7f5fe';c.lineWidth=2;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.stroke();
    c.beginPath();c.moveTo(x-10,y);c.lineTo(x+10,y);c.moveTo(x,y-10);c.lineTo(x,y+10);c.strokeStyle='#fff';c.lineWidth=1;c.stroke()
  }
  $('zoom').textContent=Math.round(view.s*100)+'%';
  $('coord').textContent=cursor&&inImg(toI(cursor))?bound(toI(cursor)).join(', '):'';
 })
}
new ResizeObserver(()=>{
 const box=canvas.getBoundingClientRect();const oldW=W,oldH=H;
 ratio=Math.min(window.devicePixelRatio||1,2);W=box.width;H=box.height;
 canvas.width=Math.round(W*ratio);canvas.height=Math.round(H*ratio);
 c.setTransform(ratio,0,0,ratio,0,0);
 if(frame&&fitMode)fit(fitMode);
 else if(frame){view.x+=(W-oldW)/2;view.y+=(H-oldH)/2}paint()
}).observe(canvas);
function screen(e){const b=canvas.getBoundingClientRect();return [e.clientX-b.left,e.clientY-b.top]}
function rect(p,q){return [Math.min(p[0],q[0]),Math.min(p[1],q[1]),Math.max(p[0],q[0]),Math.max(p[1],q[1])]}
const brush=()=>tool==='add'||tool==='erase';
function pointer(){
 let s=space||tool==='pan'?'grab':brush()?'none':'crosshair';
 if(drag?.type==='pan')s='grabbing';
 if(tool==='edit'&&cursor&&!space){
  const h=active()&&nearby(cursor,live());
  s=drag?'grabbing':h?.vd<=10?'grab':h?.ed<=9?'copy':target(cursor)?'pointer':'default';
 }
 canvas.style.cursor=s
}
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{
 if(!frame||lock||drag||raw||!e.isPrimary)return;
 canvas.focus({preventScroll:true});
 const s=screen(e),p=bound(toI(s)),right=e.button===2;
 cursor=s;
 canvas.setPointerCapture(e.pointerId);
 if(space||e.button===1||tool==='pan'){drag={type:'pan',s,x:view.x,y:view.y};pointer();return}
 if(!inImg(toI(s)))return;
 const a=active();
 if(tool==='sam'){
  if(right)addPoint(p,0);
  else drag={type:'box',s,start:p,last:p};
 }else if(tool==='draw'){
  if(right){if(drawn.length)undo();return}
  if(drawn.length>=3&&dist(s,toS(drawn[0]))<10)accept();
  else if(!drawn.length||dist(p,drawn.at(-1))>1){remember();drawn.push(p);sync()}
 }else if(brush()){
  if(!a){toast('先在右侧选择要修改的实例');return}
  if(!right)drag={type:tool,r:Number($('radius').value),path:[p]}
 }else if(tool==='edit'){
  const hit=a&&nearby(s,a.polygon);
  if(right){
   if(hit&&hit.vd<=12&&a.polygon.length>3)changePoly(a.polygon.filter((_,i)=>i!==hit.vi));
   else toast('请靠近要删除的顶点，至少保留三个点');
   return
  }
  if(e.shiftKey&&a){
    if(hit.ed>16){toast('请从选中轮廓的边缘开始重描');return}
    drag={type:'trace',path:[bound(toI(hit.pt))],start:hit.ei}
  }
  else if(e.altKey&&a){drag={type:'move',start:p,poly:copy(a.polygon)}}
  else if(hit&&(hit.vd<=10||hit.ed<=9)){
    const poly=copy(a.polygon),idx=hit.vd<=10?hit.vi:hit.ei+1;
    if(hit.vd>10)poly.splice(idx,0,bound(toI(hit.pt)));
    drag={type:'node',idx,poly,s}
  }else{
    const obj=target(s);if(obj){selected=obj.id;label=obj.label;sync()}
    else drag={type:'pan',s,x:view.x,y:view.y}
  }
 }
 pointer();paint()
};
canvas.onpointermove=e=>{
 if(!frame||!e.isPrimary)return;
 const s=screen(e),p=bound(toI(s));cursor=s;
 if(drag){
  if(drag.type==='pan'){fitMode='';view.x=drag.x+s[0]-drag.s[0];view.y=drag.y+s[1]-drag.s[1]}
  if(drag.type==='box')drag.last=p;
  if(drag.type==='node'&&dist(s,drag.s)>1)drag.poly[drag.idx]=p;
  if(drag.type==='move'){
    const original=active().polygon,xs=original.map(q=>q[0]),ys=original.map(q=>q[1]);
    const dx=clamp(p[0]-drag.start[0],-Math.min(...xs),frame.width-1-Math.max(...xs));
    const dy=clamp(p[1]-drag.start[1],-Math.min(...ys),frame.height-1-Math.max(...ys));
    drag.poly=original.map(q=>[q[0]+dx,q[1]+dy])
  }
  if(drag.path&&dist(p,drag.path.at(-1))>=1)drag.path.push(p)
 }
 pointer();paint()
};
canvas.onpointerup=e=>{
 if(!drag||!frame||!e.isPrimary)return;
 const s=screen(e),p=bound(toI(s)),d=drag;drag=null;
 if(d.type==='box'){
   const r=rect(d.start,p);
   if(dist(d.s,s)>6&&r[2]-r[0]>2&&r[3]-r[1]>2){
    remember();box=r;prompt='1';predict()
   }else if(prompt==='box')toast('请拖动鼠标画出提示框');
   else addPoint(p,Number(prompt))
 }
 if(d.poly&&JSON.stringify(d.poly)!==JSON.stringify(active()?.polygon))changePoly(d.poly);
 if(d.type==='trace'){
  const a=active().polygon,h=nearby(s,a);
  if(h.ed>18||d.path.length<3||h.ei===d.start){toast('请沿边缘拖动并在另一段边上松开');paint();return}
  const path=d.path.concat([bound(toI(h.pt))]);
  const part=(i,j)=>i<j?a.slice(i+1,j+1):a.slice(i+1).concat(a.slice(0,j+1));
  const length=ps=>ps.slice(1).reduce((z,p,i)=>z+dist(p,ps[i]),0);
  const f=part(d.start,h.ei),r=part(h.ei,d.start);
  const short=(arr,err)=>{
   if(arr.length<3)return arr;
   const A=arr[0],B=arr.at(-1),u=B[0]-A[0],v=B[1]-A[1];
   let best=err,index=0;
   for(let i=1;i<arr.length-1;i++){
    const q=arr[i],t=clamp(((q[0]-A[0])*u+(q[1]-A[1])*v)/(u*u+v*v||1),0,1);
    const x=dist(q,[A[0]+t*u,A[1]+t*v]);if(x>best){best=x;index=i}
   }
   return index?short(arr.slice(0,index+1),err).slice(0,-1).concat(short(arr.slice(index),err)):[A,B]
  };
  const curve=short(path,Math.max(.7,1.5/view.s));
  const keep=length([path[0],...f,path.at(-1)])<length([path.at(-1),...r,path[0]])?curve.concat(r):curve.reverse().concat(f);
  const poly=keep.filter((q,i)=>dist(q,keep[(i+1)%keep.length])>.3);
  changePoly(poly)
 }else if(d.path){d.path.push(p);strokeFinish(d)}
 pointer();paint()
};
canvas.onpointerleave=()=>{if(!drag){cursor=null;paint()}};
canvas.onpointercancel=()=>{drag=null;cursor=null;paint()};
canvas.addEventListener('wheel',e=>{e.preventDefault();if(!drag&&frame){cursor=screen(e);zoom(cursor,Math.exp(-Math.sign(e.deltaY)*.19))}},{passive:false});

all('[data-tool]').forEach(b=>b.onclick=()=>useTool(b.dataset.tool));
all('[data-prompt]').forEach(b=>b.onclick=()=>{prompt=b.dataset.prompt;sync()});
$('rod').onclick=()=>{const rod=items.find(a=>a.label==='rockbolt');choose(rod?.id||null,'rockbolt',tool==='draw'?'draw':'sam')};
$('coal').onclick=()=>choose(null,'material',tool==='draw'?'draw':'sam');
$('undo').onclick=undo;$('redo').onclick=redo;
$('accept').onclick=accept;$('cancel').onclick=cancel;
$('refine').onclick=()=>{
 const a=active();if(!a||pending()||lock)return;
 if(a.source==='adjusted'&&!confirm('重新分割将从原提示点生成新预览，确认后会替换手工修改，是否继续？'))return;
 remember();tool='sam';prompt='1';points=copy(a.points||[]);box=copy(a.box||null);predict()
};
$('remove').onclick=remove;$('save').onclick=save;
$('reset').onclick=()=>{
 if(!frame||lock||!confirm('恢复这张图最初载入的轮廓？还可以撤销，已保存的历史版本会保留。'))return;
 remember();clearTemp();items=copy(initial);selected=items.find(a=>a.label==='rockbolt')?.id||null;label='rockbolt';sync();fit('roi')
};
$('export').onclick=e=>{if(dirty()){e.preventDefault();toast('请先保存当前修改，再导出')}};
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('fit').onclick=()=>fit('full');$('roi').onclick=()=>fit('roi');$('focus').onclick=()=>fit('focus');
$('zoomIn').onclick=()=>zoom([W/2,H/2],1.35);$('zoomOut').onclick=()=>zoom([W/2,H/2],1/1.35);
$('radius').oninput=()=>{$('size').value=$('radius').value+' px';paint()};
for(const n of all('input[type=checkbox]'))n.onchange=paint;
$('help').onclick=()=>$('manual').showModal();$('closeHelp').onclick=()=>$('manual').close();
$('raw').onpointerdown=e=>{raw=true;e.currentTarget.setPointerCapture(e.pointerId);paint()};
$('raw').onpointerup=$('raw').onpointercancel=()=>{raw=false;paint()};
window.onkeydown=e=>{
 if($('manual').open||!frame)return;
 const k=e.key.toLowerCase(),ctrl=e.ctrlKey||e.metaKey;
 if(e.code==='Space'){e.preventDefault();space=true;pointer();paint();return}
 if(k==='h'&&!ctrl){raw=true;paint();return}
 if(e.repeat&&k!=='['&&k!==']')return;
 if(ctrl&&k==='s'){e.preventDefault();save();return}
 if(ctrl&&k==='z'){e.preventDefault();e.shiftKey?redo():undo();return}
 if(ctrl&&k==='y'){e.preventDefault();redo();return}
 if(ctrl||e.altKey||lock)return;
 if(k==='escape'){cancel();return}
 if(drag)return;
 if(k==='tab'&&candidates.length){e.preventDefault();pick=(pick+(e.shiftKey?-1:1)+candidates.length)%candidates.length;sync();return}
 if(k==='enter'&&pending()){e.preventDefault();accept();return}
 if(k==='backspace'&&pending()){e.preventDefault();undo();return}
 if(k==='delete'){e.preventDefault();remove();return}
 const map={s:'sam',v:'edit',b:'add',e:'erase',p:'draw'};
 if(map[k])useTool(map[k]);
 if(k==='a'||k==='d')step(k==='a'?-1:1);
 if(k==='0'||k==='f'||k==='z')fit(k==='f'?'roi':k==='z'?'focus':'full');
 if(k==='['||k===']'){$('radius').value=Number($('radius').value)+(k==='['?-1:1);$('radius').oninput()}
};
window.onkeyup=e=>{if(e.code==='Space'){space=false;pointer()}if(e.key.toLowerCase()==='h')raw=false;paint()};
window.onblur=()=>{space=false;raw=false;drag=null;cursor=null;paint()};
window.addEventListener('beforeunload',e=>{if(dirty()){e.preventDefault();e.returnValue=''}});
status();
