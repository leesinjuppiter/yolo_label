import {useEffect, useLayoutEffect, useRef, useState} from 'react';
import {apiUrl} from '../api/client';
import type {Annotation, ClassLabel, ImageItem, OBB, Protocol, TaskType} from '../types';
import type {AnnotationDraft} from './AnnotationCanvas';
import {clamp,obbCorners} from '../utils/geometry';
import {clawCapsule,enclosingOBB,foreignRegions,instanceKey,linkedContourBoxes,type CapsuleRoi} from '../utils/regions';
import './sam.css';

type Pt=[number,number];
type Point=[number,number,0|1];
type Box=[number,number,number,number];
type Prompt={points:Point[],box?:Box};
type Candidate={polygon:Pt[],score:number,token:number,missed:number,wrong:number,discarded:number,raw_png:string};
type Tool='sam'|'select'|'nodes'|'add'|'erase'|'draw'|'pan';
type Props={
 image:ImageItem;datasetId:string;task:TaskType;protocol:Protocol;classes:ClassLabel[];
 classId:string;kind:AnnotationDraft['kind'];items:Annotation[];all:AnnotationDraft[];selected:string|null;
 highlightIds?:string[];
 onSelect:(id:string|null)=>void;onCommit:(v:AnnotationDraft)=>void;onPending:(p:boolean)=>void;
 onMaskSelect?:(id:string|null)=>void;
 onNewInstance?:()=>void;onNewMaterial?:(classId:string)=>void;
 showRoi:boolean;showCrop:boolean;busy:boolean;dirty:boolean;notice:(s:string,error?:boolean)=>void;
};
type Gesture={mode:string;start:Pt;current:Pt;vertex?:number;poly?:Pt[];stroke?:Pt[]};
type Fit={x:number;y:number;s:number};
const distance=(a:Pt,b:Pt)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const pristine=():Prompt=>({points:[]});
const rect=(p:Pt,q:Pt):Box=>[Math.min(p[0],q[0]),Math.min(p[1],q[1]),Math.max(p[0],q[0]),Math.max(p[1],q[1])];
export const samPath=(datasetId:string,imageId:string)=>apiUrl('/api/datasets/'+encodeURIComponent(datasetId)+'/images/'+encodeURIComponent(imageId)+'/sam3/');
const names:Record<Tool,string>={sam:'SAM3 点选',select:'选择',nodes:'修顶点',add:'补画',erase:'擦除',draw:'手绘',pan:'平移'};
const modes=Object.keys(names) as Tool[];
const desc:Record<Tool,string>={sam:'左键加正点或拖框，右键单击加负点、拖动平移。Enter 确认，B 选择，N 新建。',select:'左键选择掩码，点空白取消选择。选中后可用上方工具精修，按 N 新建。',nodes:'点边加点 · 拖顶点移动 · 右键删点 · Shift 拖动局部重描 · Alt 平移轮廓',add:'从轮廓边缘向外补画，按 [ 和 ] 调整笔刷。',erase:'从外部向内擦除，保留一个连续轮廓。',draw:'逐点绘制，点起点或按 Enter 闭合。右键撤回一点。',pan:'拖动平移，滚轮缩放。'};
function nearest(poly:Pt[],p:Pt){
 let ed=Infinity,vd=Infinity,ei=-1,vi=-1,projected:Pt=[0,0];
 poly.forEach((a,i)=>{
  const b=poly[(i+1)%poly.length],dx=b[0]-a[0],dy=b[1]-a[1];
  const t=clamp(((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy||1),0,1);
  const pt:Pt=[a[0]+dx*t,a[1]+dy*t],e=distance(p,pt),v=distance(a,p);
  if(v<vd){vd=v;vi=i}
  if(e<ed){ed=e;ei=i;projected=pt}
 });
 return {ed,vd,ei,vi,projected};
}
function trimStroke(ps:Pt[],tol:number):Pt[]{
 if(ps.length<=2)return ps;
 const a=ps[0],b=ps[ps.length-1];let max=tol,k=0;
 for(let i=1;i<ps.length-1;i++){
  const d=nearest([a,b],ps[i]).ed;
  if(d>max){k=i;max=d}
 }
 return k?trimStroke(ps.slice(0,k+1),tol).slice(0,-1).concat(trimStroke(ps.slice(k),tol)):[a,b];
}
function retrace(poly:Pt[],path:Pt[],i:number,j:number,scale:number){
 const part=(i:number,j:number)=>i<j?poly.slice(i+1,j+1):poly.slice(i+1).concat(poly.slice(0,j+1));
 const length=(p:Pt[])=>p.slice(1).reduce((z,q,k)=>z+distance(q,p[k]),0);
 const f=part(i,j),r=part(j,i),a=path[0],b=path[path.length-1];
 const curve=trimStroke(path,Math.max(.7,1.5/scale));
 const merged=length([a,...f,b])<length([b,...r,a])?curve.concat(r):curve.reverse().concat(f);
 return merged.filter((p,h)=>distance(p,merged[(h+1)%merged.length])>.35);
}

export function SamCanvas(props:Props){
 const {image,task,items,classes,selected,onPending,notice}=props;
 const url=samPath(props.datasetId,image.id);
 const selectedItem=items.find(a=>a.id===selected);
 const guide=task==='segment'&&selectedItem?.type==='obb'&&selectedItem.attributes?.sam3_guide===true;
 const allowed=guide||(selectedItem&&selectedItem.type===(task==='obb'?'obb':'polygon')&&!selectedItem.attributes?.clipped_quadrilateral&&selectedItem.attributes?.original_type!=='obb');
 const [tool,setTool]=useState<Tool>('sam'),[sign,setSign]=useState<0|1>(1);
 const [prompt,setPrompt]=useState<Prompt>(pristine),[manual,setManual]=useState<Pt[]>([]);
 const [refining,setRefining]=useState(false);
 const [choices,setChoices]=useState<Candidate[]>([]),[index,setIndex]=useState(0);
 const [preparing,setPreparing]=useState('图像编码中…'),[latency,setLatency]=useState(0);
 const [waiting,setWaiting]=useState(false),[editing,setEditing]=useState(false);
 const [radius,setRadius]=useState(8),[lens,setLens]=useState(false),[bright,setBright]=useState(true);
 const [showObb,setShowObb]=useState(false),[solo,setSolo]=useState(false);
 const [msg,setMsg]=useState(''),[zoom,setZoom]=useState(100);
 const screen=useRef<HTMLCanvasElement>(null),photo=useRef<HTMLImageElement|null>(null);
 const live=useRef(true),id=useRef(0),gesture=useRef<Gesture|null>(null);
 const cur=useRef<Pt|null>(null),raw=useRef(false),space=useRef(false);
 const view=useRef<Fit>({x:0,y:0,s:1}),anim=useRef(0);
 const autoFit=useRef(true);
 const past=useRef<Prompt[]>([]),future=useRef<Prompt[]>([]);
 const preview=choices[index];
 const pending=!!(prompt.box||prompt.points.length||manual.length||editing);
 const selectedPoly=selectedItem?.polygon;
 const canEdit=!!(allowed&&selectedPoly);
 // Keep selection available for vertex and brush edits without reusing a
 // finished contour's ID or mask for the next independent drawing.
 const fresh=task==='segment'&&selectedItem?.type==='polygon'&&(tool==='draw'||(tool==='sam'&&!refining));
 const target=fresh?undefined:selectedItem;
 const currentClass=target?.class_id??props.classId;
 const group=target?.kind??props.kind;
 const className=classes.find(o=>o.id===currentClass)?.name??'未选择类别';
 const material=classes.find(o=>o.name==='surrounding_material'||o.name==='material');
 const byClass=Object.fromEntries(classes.map(c=>[c.id,c.name]));
 const oldPrompts=selectedItem?.attributes?.sam3 as Prompt|undefined;
 // Only the edited part changes in a preview. Its siblings still contribute to the shared geometry.
 const all=preview&&target?.type==='polygon'
  ?props.all.map(a=>a.id===target.id?{...a,polygon:preview.polygon,obb:undefined}:a):props.all;
 const linked=task==='segment'?linkedContourBoxes(all):new Map<string,OBB>();
 const regions=foreignRegions(all,props.protocol,byClass,image,linked);
 const selectedKey=selectedItem&&instanceKey(selectedItem);
 const selectedBox=selectedKey?linked.get(selectedKey):undefined;
 const polyObb=preview?(target&&selectedBox)||enclosingOBB(preview.polygon):selectedBox??selectedItem?.obb;
 const currentCapsule=preview
  ?polyObb&&group==='foreign'&&!target?.ignore?clawCapsule(polyObb,className,image.width,image.height):null
  :regions.find(r=>r.instance_id===selectedKey)?.capsule;
 const highlighted=new Set(props.highlightIds);
 const visible=(a:Annotation)=>!solo||!selectedKey||instanceKey(a)===selectedKey||highlighted.has(a.id);
 const oldRef=useRef({selection:selected,classId:props.classId,kind:props.kind});
 const size=()=>[screen.current!.clientWidth,screen.current!.clientHeight];
 const toScreen=([x,y]:Pt):Pt=>[x*view.current.s+view.current.x,y*view.current.s+view.current.y];
 const toImage=([x,y]:Pt):Pt=>[(x-view.current.x)/view.current.s,(y-view.current.y)/view.current.s];
 const bound=([x,y]:Pt):Pt=>[clamp(Math.round(x),0,image.width-1),clamp(Math.round(y),0,image.height-1)];
 const pixel=(p:Pt)=>bound(toImage(p));
 const repaint=useRef(()=>{});
 function paint(){if(!anim.current)anim.current=requestAnimationFrame(()=>{anim.current=0;repaint.current()})}
 function changeZoom(anchor:Pt,factor:number){
   autoFit.current=false;
   const p=toImage(anchor),s=clamp(view.current.s*factor,.08,32);
   view.current={s,x:anchor[0]-p[0]*s,y:anchor[1]-p[1]*s};setZoom(Math.round(s*100));paint();
 }
 function fit(mode:'full'|'roi'|'item'){
   if(!screen.current)return;
   const [w,h]=size();let a=0,b=0,c=image.width,d=image.height;
   const roi=currentCapsule??regions.find(x=>x.id===selected)?.capsule??regions[0]?.capsule;
   const points=preview?.polygon||selectedPoly||(selectedItem?.obb?obbCorners(selectedItem.obb):null);
   autoFit.current=!(mode==='item'&&points||mode==='roi'&&roi);
   if(mode==='item'&&points){
     const x=points.map(p=>p[0]),y=points.map(p=>p[1]);
     a=Math.min(...x)-18;b=Math.min(...y)-18;c=Math.max(...x)+18;d=Math.max(...y)+18
   }else if(mode==='roi'&&roi){
     const k=roi.bbox;a=k.x-22;b=k.y-22;c=k.x+k.width+22;d=k.y+k.height+22;
   }
   const s=Math.max(.08,Math.min((w-16)/(c-a),(h-16)/(d-b),14));
   view.current={s,x:(w-s*(a+c))/2,y:(h-s*(b+d))/2};setZoom(Math.round(s*100));paint()
 }
 async function post<T>(name:string,data:unknown):Promise<T>{
   const r=await fetch(url+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
   const payload=await r.json();
   if(!r.ok)throw Error(typeof payload.detail==='string'?payload.detail:payload?.error?.message??'请求失败，请检查标注和服务');
   return payload;
 }
 function reset(){
   id.current++;setWaiting(false);setChoices([]);setIndex(0);setPrompt(pristine());setManual([]);setMsg('');setSign(1);setRefining(false);
   past.current=[];future.current=[];gesture.current=null;
 }
 function chooseTool(t:Tool){
   if(t===tool||editing)return;
   if(pending&&!window.confirm('放弃尚未确认的预览？'))return;
   reset();setTool(t)
 }
 function newItem(){
   if(editing||pending&&!window.confirm('放弃预览并新建实例？'))return;
   reset();setSolo(false);props.onSelect(null);props.onNewInstance?.();setTool('sam')
 }
 async function run(p:Prompt,remember=true){
   if(p.points.length>48){setMsg('每次分割最多添加 48 个点');return}
   if(remember){past.current.push(prompt);future.current=[]}
   const token=++id.current;
   setPrompt(p);setChoices([]);setIndex(0);setMsg('');
   if(!p.box&&!p.points.some(q=>q[2])){setWaiting(false);setRefining(false);return}
   setWaiting(true);
   try{
     const r=await post<{candidates:Candidate[],took_ms:number}>('predict',p);
     if(live.current&&token===id.current){
       setChoices(r.candidates);setLatency(r.took_ms);
       if(!r.candidates.length)setMsg('未找到合适轮廓，请补充正点或拖框。')
     }
   }catch(e){if(token===id.current&&live.current)setMsg((e as Error).message)}
   finally{if(token===id.current&&live.current)setWaiting(false)}
 }
 function rollback(redo=false){
   if(tool==='draw'){if(!redo)setManual(manual.slice(0,-1));return}
   const h=redo?future:past,v=h.current.pop();if(v){(redo?past:future).current.push(prompt);void run(v,false)}
 }
 function promptPoint(p:Pt,t:0|1){
   if(t===0&&!prompt.box&&!prompt.points.some(q=>q[2])){setMsg('请先在目标内部点一个正点');return}
   void run({...prompt,points:[...prompt.points,[...p,t]]})
 }
 async function commit(poly:Pt[],candidate?:Candidate){
   if(editing||props.busy||!currentClass||poly.length<3)return;
   if(selected&&!allowed){setMsg('该参照不可覆盖，请取消选择或新建。');return}
   if(candidate&&(candidate.wrong||candidate.missed)&&!window.confirm('部分提示与当前掩膜不符，仍采用这个轮廓？'))return;
   setEditing(true);setMsg('');const token=++id.current;
   try{
     const {obb}=await post<{obb:OBB}>('fit',{polygon:poly});
     if(!live.current||id.current!==token)return;
     const attrs:AnnotationDraft['attributes']=guide?{sam3_guide_id:selectedItem!.id}:{...(target?.attributes??{})};
     if(target?.obb&&!attrs.before_segmentation_obb&&!target.polygon)attrs.before_segmentation_obb=target.obb;
     if(candidate)attrs.sam3={...prompt,score:candidate.score,token:candidate.token,raw_png:candidate.raw_png,edited:false};
     else if(attrs.sam3)attrs.sam3={...(attrs.sam3 as object),edited:true};
     const base=target;
     let fitted=obb;
     if(task==='obb'&&obbCorners(obb).some(([x,y])=>x<-.001||y<-.001||x>image.width+.001||y>image.height+.001)){
       const xs=poly.map(q=>q[0]),ys=poly.map(q=>q[1]),x0=Math.min(...xs),y0=Math.min(...ys),x1=Math.max(...xs),y1=Math.max(...ys);
       fitted={cx:(x0+x1)/2,cy:(y0+y1)/2,width:x1-x0,height:y1-y0,angle:0};
       if(!window.confirm('拟合旋转框超出了原图。保留轮廓并用轴对齐外框保存 OBB？'))return;
     }
     if(task==='obb'&&Math.min(fitted.width,fitted.height)<3)throw Error('框过窄，请检查所选区域。');
     const item:AnnotationDraft={id:guide?crypto.randomUUID():base?.id??crypto.randomUUID(),class_id:currentClass,instance_id:base?.instance_id,
         type:task==='obb'?'obb':'polygon',kind:group,source:candidate?'sam':'manual',polygon:poly,obb:fitted,
         ignore:base?.ignore,occluded:base?.occluded,visible_fraction:base?.visible_fraction,attributes:attrs};
     props.onCommit(item);reset();
     if(!base)setSolo(false);
     notice(base?'已更新轮廓与 OBB，请按 Ctrl+S 保存。':'已新增独立轮廓，可继续绘制。按 Ctrl+S 保存。')
   }catch(e){if(live.current)setMsg((e as Error).message)}
   finally{if(live.current)setEditing(false)}
 }
 function accept(){if(tool==='draw')void commit(manual);else if(preview)void commit(preview.polygon,preview)}
 async function brush(path:Pt[],mode:'add'|'erase'){
   if(!canEdit)return;
   setEditing(true);const token=++id.current;
   try{
     const v=await post<{polygon:Pt[]}>('brush',{polygon:selectedPoly,path,radius,mode});
     if(live.current&&id.current===token)await commit(v.polygon)
   }catch(e){if(live.current)setMsg((e as Error).message)}
   finally{if(live.current)setEditing(false)}
 }
 useEffect(()=>{
  live.current=true;let disposed=false;
  const img=new Image();img.onload=()=>{if(!disposed){photo.current=img;paint()}};img.src=apiUrl(image.file_url);
  // The editing toolbar can reflow during a commit. Only refit in full-image mode.
  const resize=new ResizeObserver(()=>autoFit.current?fit('full'):paint());resize.observe(screen.current!);
  const el=screen.current!;
  function wheel(e:WheelEvent){e.preventDefault();if(gesture.current)return;const b=el.getBoundingClientRect();changeZoom([e.clientX-b.left,e.clientY-b.top],Math.exp(-Math.sign(e.deltaY)*.18))}
  el.addEventListener('wheel',wheel,{passive:false});
  const timer=setTimeout(()=>post<{source:string}>('prepare',{}).then(r=>{if(!disposed)setPreparing(r.source==='encoder'?'已编码':'缓存就绪')}).catch(e=>{if(!disposed)setPreparing(e.message)}),100);
  return()=>{disposed=true;live.current=false;id.current++;clearTimeout(timer);cancelAnimationFrame(anim.current);anim.current=0;resize.disconnect();el.removeEventListener('wheel',wheel);onPending(false)}
 },[]);
 useLayoutEffect(()=>{onPending(pending)},[pending,onPending]);
 useLayoutEffect(()=>{
   const o=oldRef.current;
   if(o.selection!==selected||(!selected&&(o.classId!==props.classId||o.kind!==props.kind)))reset();
   oldRef.current={selection:selected,classId:props.classId,kind:props.kind}
 },[selected,props.classId,props.kind]);
 function draw(){
   const el=screen.current;if(!el||!photo.current)return;
   const ctx=el.getContext('2d')!,ratio=Math.min(devicePixelRatio,2),[w,h]=size();
   if(el.width!==Math.round(w*ratio)||el.height!==Math.round(h*ratio)){el.width=Math.round(w*ratio);el.height=Math.round(h*ratio)}
   const v=view.current,g=gesture.current,pointer=cur.current;
   ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
   function ring(poly:Pt[],color:string,fill='',width=1.4,dash:number[]=[]){
    ctx.beginPath();poly.map(toScreen).forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
    if(fill){ctx.fillStyle=fill;ctx.fill()}ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([])
   }
   function dot(p:Pt,r:number,fill:string){
    ctx.beginPath();ctx.arc(...p,r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle='#f0fcff';ctx.lineWidth=1.3;ctx.stroke();
   }
   function roi(r:CapsuleRoi){
    if(props.showRoi){
     ctx.save();ctx.translate(...toScreen([r.cx,r.cy]));ctx.rotate(r.angle*Math.PI/180);
     ctx.beginPath();ctx.roundRect(-r.width*v.s/2,-r.height*v.s/2,r.width*v.s,r.height*v.s,r.r*v.s);
     ctx.lineWidth=1.8;ctx.strokeStyle='#80c6ff';ctx.setLineDash([9,5]);ctx.stroke();ctx.restore()
    }
    if(props.showCrop){const b=r.crop_box,xy=toScreen([b.x,b.y]);ctx.save();ctx.setLineDash([3,4]);ctx.strokeStyle='#d6c5fc';ctx.strokeRect(...xy,b.width*v.s,b.height*v.s);ctx.restore()}
   }
   function artwork(magnified=false){
    if(bright&&!raw.current)ctx.filter='brightness(1.65)';
    ctx.drawImage(photo.current!,v.x,v.y,image.width*v.s,image.height*v.s);ctx.filter='none';
    if(raw.current)return;
    for(const r of regions)if(!(target&&preview&&r.instance_id===selectedKey))roi(r.capsule);
    if(preview&&currentCapsule)roi(currentCapsule);
    const drawn=new Set<string>();
    for(const a of items){
     const hi=a.id===selected;
     if(!visible(a)||(preview&&hi&&!fresh))continue;
     const ink=a.ignore?'#b0b7c0':a.kind==='foreign'?'#32e5c0':'#ffbd50';
     const key=instanceKey(a),shared=linked.get(key);
     if(shared){
       if(showObb&&!drawn.has(key)&&!(preview&&target&&selectedKey===key)){
         ring(obbCorners(shared),key===selectedKey?'#ffeb84':'#ffda68','',1.6,[6,4]);
         drawn.add(key);
       }
     }else if(a.obb&&(showObb||!a.polygon))ring(obbCorners(a.obb),hi?'#ffeb84':a.polygon?'#ffe9b591':ink,'',hi?2:1.3,a.polygon?[5,4]:[]);
     if(a.polygon){
       const poly=hi&&g?.poly?g.poly:a.polygon;
       if(highlighted.has(a.id))ring(poly,'#ffda68','#ffda6844',3);
       else ring(poly,hi?'#8afff3':ink,ink+(hi?'4a':'18'),hi?2.2:1.2)
     }
    }
    if(preview){
     if(showObb&&polyObb)ring(obbCorners(polyObb),'#ffda68','',1.6,[6,4]);
     ring(preview.polygon,'#73ffe4','#00e8bb53',2)
    }
    if(tool==='nodes'&&canEdit&&pointer&&!magnified){
     const q=(g?.poly??selectedPoly!).map(toScreen),n=nearest(q,pointer);
     q.forEach((pt,i)=>{if(distance(pt,pointer)<53||q.length<12)dot(pt,i===n.vi&&n.vd<9?5.5:3.4,i===n.vi?'#ee9424':'#006b63')});
     if(n.ed<9&&n.vd>9&&!g)dot(n.projected,4,'#15a85f')
    }
    if(!magnified&&pointer&&(tool==='erase'||tool==='add')){
     ctx.beginPath();ctx.arc(...pointer,radius*v.s,0,2*Math.PI);ctx.lineWidth=1.5;
     ctx.strokeStyle=tool==='add'?'#60f5cb':'#ff768b';ctx.stroke()
    }
    if(g?.stroke){
     ctx.save();ctx.lineCap=ctx.lineJoin='round';ctx.beginPath();g.stroke.map(toScreen).forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
     ctx.strokeStyle=g.mode==='trace'?'#fff684':g.mode==='add'?'#43ffb789':'#ff71758a';
     ctx.lineWidth=g.mode==='trace'?2:2*radius*v.s;ctx.stroke();ctx.restore()
    }
    if(manual.length){
     const ps=manual.map(toScreen);ctx.beginPath();ps.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));if(pointer)ctx.lineTo(...pointer);
     ctx.lineWidth=2;ctx.strokeStyle='#8bfde1';ctx.stroke();ps.forEach((x,i)=>dot(x,i?3:5,'#027467'))
    }
    const b=g?.mode==='box'?rect(pixel(g.start),pixel(g.current)):prompt.box;
    if(b)ring([[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]],'#ffe788','#ffec8620',1.8,[6,4]);
    for(const [x,y,s] of prompt.points){
     const q=toScreen([x,y]);dot(q,magnified?3:7.5,s?'#008660':'#d6324c');
     if(!magnified){
       ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(q[0]-4,q[1]);ctx.lineTo(q[0]+4,q[1]);
       if(s){ctx.moveTo(q[0],q[1]-4);ctx.lineTo(q[0],q[1]+4)}ctx.stroke();
     }
    }
   }
   artwork();
   if(pointer&&lens&&w>390&&!space.current&&!raw.current&&tool!=='pan'&&g?.mode!=='pan'){
     const [a,b]=pointer,x=a>w-160?a-91:a+91,y=clamp(b-56,69,h-69);
     ctx.save();ctx.beginPath();ctx.arc(x,y,60,0,Math.PI*2);ctx.clip();ctx.fillStyle='#102633';ctx.fillRect(x-60,y-60,120,120);
     ctx.translate(x,y);ctx.scale(2.7,2.7);ctx.translate(-a,-b);artwork(true);ctx.restore();
     ctx.beginPath();ctx.arc(x,y,60,0,Math.PI*2);ctx.moveTo(x-9,y);ctx.lineTo(x+9,y);ctx.moveTo(x,y-9);ctx.lineTo(x,y+9);
     ctx.strokeStyle='white';ctx.lineWidth=1.5;ctx.stroke();
   }
 }
 repaint.current=draw;
 useLayoutEffect(()=>paint());
 function position(e:React.PointerEvent<HTMLCanvasElement>):Pt{
  const r=e.currentTarget.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]
 }
 function pickAt(p:Pt){
  const x=toImage(p);
  return items.filter(a=>visible(a)&&(tool!=='select'||a.polygon?.length)).map(a=>{
   const poly=a.polygon||a.obb&&obbCorners(a.obb)||[];
   let inside=false,area=0;
   poly.forEach((q,i)=>{
     const next=poly[(i+1)%poly.length];
     if((q[1]>x[1])!==(next[1]>x[1])&&x[0]<(next[0]-q[0])*(x[1]-q[1])/(next[1]-q[1])+q[0])inside=!inside;
     area+=q[0]*next[1]-q[1]*next[0];
   });
   return {a,inside,area:Math.abs(area)}
  }).filter(r=>r.inside).sort((a,b)=>a.area-b.area)[0]?.a;
 }
 function down(e:React.PointerEvent<HTMLCanvasElement>){
  if(!photo.current||props.busy||editing||gesture.current||!e.isPrimary)return;
  const s=position(e),p=pixel(s),xy=toImage(s),right=e.button===2;
  cur.current=s;e.currentTarget.focus({preventScroll:true});e.currentTarget.setPointerCapture(e.pointerId);
  const start=(mode:string,other:Partial<Gesture>={})=>{gesture.current={mode,start:s,current:s,...other};paint()};
  if(space.current||e.button===1||tool==='pan'){start('pan');return}
  if(tool==='select'){
    if(right)start('pan');
    else if(e.button===0&&!props.highlightIds)(props.onMaskSelect??props.onSelect)(pickAt(s)?.id??null);
    return;
  }
  if(tool==='sam'&&right){start('right');return}
  if(xy[0]<0||xy[1]<0||xy[0]>=image.width||xy[1]>=image.height)return;
  if(tool==='nodes'){
    const near=canEdit?nearest(selectedPoly!.map(toScreen),s):null;
    if(right){
      if(near&&near.vd<=12&&selectedPoly!.length>3)void commit(selectedPoly!.filter((_,i)=>i!==near.vi));
      else setMsg('请靠近要删除的顶点。轮廓至少保留 3 个点。');
    }else if(near&&e.altKey)start('move',{poly:selectedPoly!});
    else if(near&&e.shiftKey&&near.ed<16)start('trace',{vertex:near.ei,stroke:[pixel(near.projected)]});
    else if(near&&(near.ed<9||near.vd<=10)){
      const poly=selectedPoly!.slice(),vertex=near.vd<=10?near.vi:near.ei+1;
      if(near.vd>10)poly.splice(vertex,0,pixel(near.projected));
      start('node',{poly,vertex})
    }else{
      const a=pickAt(s);props.onSelect(a?.id??null);if(!a)start('pan')
    }
    return;
  }
  if(!currentClass||selected&&!allowed){setMsg('先选择绘制类别并新建，或选中可编辑实例。');return}
  if(tool==='sam')start('box');
  else if(tool==='draw'){
    if(right)rollback();
    else if(manual.length>2&&distance(s,toScreen(manual[0]))<10)accept();
    else setManual([...manual,p])
  }else if(canEdit&&!right)start(tool,{stroke:[p]});
  else setMsg('先用“修顶点”选中已有轮廓，或为当前框分割并确认。')
 }
 function pan(g:Gesture,s:Pt){
  // Ignore click jitter in screen pixels. Once dragging, returning to the start is still a pan.
  if(g.mode==='right'){
    if(distance(g.start,s)<=4)return;
    g.mode='pan'
  }
  if(s[0]===g.current[0]&&s[1]===g.current[1])return;
  autoFit.current=false;
  view.current.x+=s[0]-g.current[0];view.current.y+=s[1]-g.current[1];
  g.current=s
 }
 function move(e:React.PointerEvent<HTMLCanvasElement>){
  if(!e.isPrimary)return;
  const s=position(e),g=gesture.current,p=pixel(s);cur.current=s;
  if(g?.mode==='pan'||g?.mode==='right')pan(g,s);
  else if(g){
    if(g.mode==='node'&&distance(g.start,s)>1)g.poly![g.vertex!]=p;
    if(g.mode==='move'&&selectedPoly){
      const xs=selectedPoly.map(a=>a[0]),ys=selectedPoly.map(a=>a[1]);
      const dx=clamp(p[0]-pixel(g.start)[0],-Math.min(...xs),image.width-1-Math.max(...xs));
      const dy=clamp(p[1]-pixel(g.start)[1],-Math.min(...ys),image.height-1-Math.max(...ys));
      g.poly=selectedPoly.map(([x,y])=>[x+dx,y+dy])
    }
    if(g.stroke&&distance(g.stroke[g.stroke.length-1],p)>=1)g.stroke.push(p);
    g.current=s
  }
  paint()
 }
 function up(e:React.PointerEvent<HTMLCanvasElement>){
  const g=gesture.current;if(!g||!e.isPrimary)return;
  gesture.current=null;const s=position(e),p=pixel(s);
  if(g.mode==='pan'||g.mode==='right'){
    pan(g,s);
    if(g.mode==='right'){
      const [x,y]=toImage(g.start);
      if(x>=0&&y>=0&&x<image.width&&y<image.height){
        if(!currentClass||selected&&!allowed)setMsg('先选择绘制类别并新建，或选中可编辑实例。');
        else promptPoint(pixel(g.start),0)
      }
    }
  }else if(g.mode==='box'){
    const b=rect(pixel(g.start),p);
    if(distance(s,g.start)>6&&Math.min(b[2]-b[0],b[3]-b[1])>=3)void run({...prompt,box:b});
    else promptPoint(p,sign)
  }else if(g.poly&&JSON.stringify(g.poly)!==JSON.stringify(selectedPoly))void commit(g.poly);
  else if(g.mode==='trace'&&selectedPoly&&g.stroke){
    const near=nearest(selectedPoly.map(toScreen),s);
    if(near.ed>18||near.ei===g.vertex||g.stroke.length<3)setMsg('请从边界拖到另一处边界松开。');
    else void commit(retrace(selectedPoly,g.stroke.concat([pixel(near.projected)]),g.vertex!,near.ei,view.current.s));
  }else if(g.stroke&&(g.mode==='erase'||g.mode==='add'))void brush(g.stroke.concat([p]),g.mode);
  paint()
 }
 useEffect(()=>{
   function key(e:KeyboardEvent){
    if(e.isComposing||e.target instanceof Element&&e.target.closest('input, select, textarea, [contenteditable]:not([contenteditable=false])'))return;
    const k=e.key.toLowerCase(),ctrl=e.ctrlKey||e.metaKey;
    if(e.code==='Space'){e.preventDefault();space.current=true;paint();return}
    if(!ctrl&&k==='h'){raw.current=true;paint();return}
    if(editing||props.busy||e.altKey||e.repeat)return;
    if(k==='escape'){gesture.current=null;reset();paint();return}
    if(k==='tab'&&choices.length){e.preventDefault();setIndex((index+(e.shiftKey?-1:1)+choices.length)%choices.length);return}
    if(k==='enter'&&pending){e.preventDefault();accept();return}
    if(ctrl&&(k==='z'||k==='y')&&(pending||future.current.length)){e.preventDefault();e.stopImmediatePropagation();rollback(k==='y'||e.shiftKey);return}
    if(ctrl)return;
   if(k==='delete'&&allowed&&!pending){e.preventDefault();props.notice('请在右侧实例列表删除，或使用常规画布。');return}
    if(k==='0')fit('full');if(k==='z')fit('item');if(k==='r')fit('roi');
    if(k==='['||k===']')setRadius(clamp(radius+(k==='['?-1:1),2,48));
    if((k==='b'||k==='n')&&!gesture.current&&!props.highlightIds){
      e.preventDefault();
      if(pending){notice('请先按 Enter 确认当前轮廓，或按 Esc 取消预览。',true);return}
      if(k==='n')newItem();else chooseTool('select');
    }
   }
   function up(e:KeyboardEvent){if(e.code==='Space')space.current=false;if(e.key.toLowerCase()==='h')raw.current=false;paint()}
   function blur(){space.current=false;raw.current=false;gesture.current=null;cur.current=null;paint()}
   window.addEventListener('keydown',key,true);window.addEventListener('keyup',up);window.addEventListener('blur',blur);
   return()=>{window.removeEventListener('keydown',key,true);window.removeEventListener('keyup',up);window.removeEventListener('blur',blur)}
 });
 const brushMode=tool==='add'||tool==='erase';
 const zoomCenter=(f:number)=>{const [w,h]=size();changeZoom([w/2,h/2],f)};
 return <div className="samStudio" data-tool={tool}>
  <div className="samTools">
   {modes.map(k=><button key={k} disabled={editing||(k==='select'&&!!props.highlightIds)} aria-pressed={tool===k}
    aria-keyshortcuts={k==='select'?'B':undefined} title={k==='select'?'选择掩码 (B)':undefined} onClick={()=>chooseTool(k)}>{names[k]}</button>)}
   <button type="button" disabled={editing||!!props.highlightIds} title="新建实例 (N)" aria-keyshortcuts="N" onClick={newItem}>＋ 新实例</button>
   {material&&<button type="button" disabled={editing||pending} onClick={()=>{newItem();props.onNewMaterial?.(material.id)}}>＋ 煤粒</button>}
   <span className="samStatus" role="status">{waiting?'正在分割…':editing?'正在更新…':preparing}</span>
  </div>
  <div className="samTools samDetails">
    {tool==='sam'&&<>
     <button onClick={()=>setSign(1)} aria-pressed={sign===1}>＋ 正点</button>
     <button onClick={()=>setSign(0)} aria-pressed={sign===0}>− 负点</button>
     {allowed&&!pending&&oldPrompts&&(oldPrompts.box||oldPrompts.points?.length>0)&&<button onClick={()=>{setRefining(true);void run({points:oldPrompts.points??[],box:oldPrompts.box})}}>继续补点</button>}
     {allowed&&!pending&&selectedItem?.obb&&<button onClick={()=>{
       const p=obbCorners(selectedItem.obb!),xs=p.map(v=>v[0]),ys=p.map(v=>v[1]);
       const a=bound([Math.min(...xs),Math.min(...ys)]),b=bound([Math.max(...xs),Math.max(...ys)]);
       const [x,y]=bound([selectedItem.obb!.cx,selectedItem.obb!.cy]);
       setRefining(true);void run({points:[[x,y,1]],box:rect(a,b)})
     }}>用选中框分割</button>}
    </>}
    {brushMode&&<label>半径 <input type="range" min="2" max="48" value={radius} onChange={e=>setRadius(+e.target.value)}/>{radius} px</label>}
    <strong>{tool==='select'?(selectedItem?'已选 · '+className:'请选择掩码'):(target?'更新':'新增')+' · '+className}</strong>
    <label><input type="checkbox" checked={showObb} onChange={e=>setShowObb(e.target.checked)}/>OBB</label>
    <label><input type="checkbox" checked={solo} onChange={e=>setSolo(e.target.checked)}/>仅选中</label>
    <label><input type="checkbox" checked={lens} onChange={e=>setLens(e.target.checked)}/>放大镜</label>
    <label><input type="checkbox" checked={bright} onChange={e=>setBright(e.target.checked)}/>提亮</label>
  </div>
  <div className="samStage">
   <canvas ref={screen} aria-label="SAM3 分割画布" tabIndex={0} onContextMenu={e=>e.preventDefault()}
    onPointerDown={down} onPointerMove={move} onPointerUp={up}
    onPointerLeave={()=>{if(!gesture.current){cur.current=null;paint()}}}
    onLostPointerCapture={()=>{if(gesture.current){gesture.current=null;paint()}}}
    onPointerCancel={()=>{gesture.current=null;paint()}}/>
   <div className="samZoom">
    <button onClick={()=>zoomCenter(.8)}>−</button><span>{zoom}%</span><button onClick={()=>zoomCenter(1.25)}>＋</button>
    <button onClick={()=>fit('full')}>全图</button><button onClick={()=>fit('roi')}>胶囊</button><button onClick={()=>fit('item')}>聚焦</button>
   </div>
  </div>
  <div className="samTools">
    {pending?<><button onClick={()=>rollback()} disabled={editing||!manual.length&&!past.current.length}>撤回一点</button>
      {choices.map((a,i)=><button key={a.token} aria-pressed={index===i} onClick={()=>setIndex(i)} title="模型估计质量分">{i+1} · {Math.round(a.score*100)}</button>)}
      {preview&&<span>{latency} ms</span>}
      <button onClick={reset} disabled={editing}>取消 Esc</button>
      <button className="primary" disabled={editing||waiting||!preview&&manual.length<3} onClick={accept}>确认轮廓 ↵</button></>:<>
      {polyObb&&<span>{Math.round(Math.max(polyObb.width,polyObb.height))} × {Math.round(Math.min(polyObb.width,polyObb.height))} px</span>}
      {currentCapsule&&<span>胶囊 · {currentCapsule.tier??'通用'} 档</span>}
      {props.dirty?<small>保存后可导出本帧双标</small>:<a href={url+'pairs.zip'} download>下载本帧双标</a>}
      <span>滚轮缩放 · 空格平移 · 按住 H 看原图</span></>}
    {pending&&<small>{prompt.points.filter(p=>p[2]).length} 正 · {prompt.points.filter(p=>!p[2]).length} 负</small>}
  </div>
  <div className={'samNotice'+(msg?' issue':'')} role="status">{msg||(preview&&(preview.wrong||preview.missed)?'当前候选未满足全部正负点，请继续修正。':preview?.discarded?'含分离区域，预览仅保留主轮廓。':desc[tool])}</div>
 </div>
}
