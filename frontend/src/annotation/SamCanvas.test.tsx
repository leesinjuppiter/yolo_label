// @vitest-environment jsdom

import {act} from 'react';
import {createRoot} from 'react-dom/client';
import {expect,it,vi} from 'vitest';
import type {Annotation} from '../types';
import {SamCanvas} from './SamCanvas';

it('selects visible masks with B and starts a separate instance with N without dropping a preview',async()=>{
 const container=document.createElement('div'),root=createRoot(container);
 const onSelect=vi.fn(),onNewInstance=vi.fn(),onCommit=vi.fn(),notice=vi.fn();
 const shape:Annotation={id:'big',type:'polygon',class_id:'c',kind:'foreign',label:'rod',color:'#fff',
  polygon:[[10,10],[90,10],[90,90],[10,90]],obb:null,bbox:null,source:'manual'};
 const small:Annotation={...shape,id:'small',polygon:[[20,20],[35,20],[35,35],[20,35]]};
 const box:Annotation={...shape,id:'box',type:'obb',polygon:null,obb:{cx:120,cy:40,width:20,height:20,angle:0}};
 const predict=vi.fn(async()=>({ok:true,json:async()=>({candidates:[],took_ms:1})}));
 vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT',true);
 vi.stubGlobal('ResizeObserver',class {observe(){} disconnect(){}});
 vi.stubGlobal('Image',class {onload=()=>{};set src(_value:string){this.onload()}});
 vi.stubGlobal('requestAnimationFrame',()=>1);
 vi.stubGlobal('fetch',predict);
 try{
  act(()=>root.render(<SamCanvas datasetId="d" task="segment" protocol="coarse"
   image={{id:'i',file_name:'i.jpg',file_url:'/i.jpg',width:400,height:320,split:'train',status:'pending_capsule',version:0,review:{}}}
   classes={[]} classId="c" kind="foreign" items={[shape,small,box]} all={[]} selected="big"
   onSelect={onSelect} onNewInstance={onNewInstance} onCommit={onCommit} onPending={vi.fn()} notice={notice}
   showRoi={false} showCrop={false} busy={false} dirty={false}/>));
  const canvas=container.querySelector('canvas')!;
  canvas.setPointerCapture=vi.fn();
  const press=(key:string)=>act(()=>{window.dispatchEvent(new KeyboardEvent('keydown',{key}))});
  const point=async(x:number,y:number)=>act(async()=>{
   for(const type of ['pointerdown','pointerup'])canvas.dispatchEvent(Object.assign(
     new MouseEvent(type,{bubbles:true,clientX:x,clientY:y}),{isPrimary:true,pointerId:1}));
  });
  const mode=()=>container.querySelector('.samStudio')?.getAttribute('data-tool');
  press('B');expect(mode()).toBe('select');
  for(const k of ['a','s','v','e','p'])press(k);
  expect(mode()).toBe('select');
  await point(25,25);expect(onSelect).toHaveBeenLastCalledWith('small');
  await point(50,50);expect(onSelect).toHaveBeenLastCalledWith('big');
  await point(120,40);expect(onSelect).toHaveBeenLastCalledWith(null);
  expect(predict).not.toHaveBeenCalled();expect(onCommit).not.toHaveBeenCalled();
  press('n');expect(mode()).toBe('sam');expect(onNewInstance).toHaveBeenCalledOnce();
  await point(30,30);press('b');press('n');
  expect(mode()).toBe('sam');expect(onNewInstance).toHaveBeenCalledOnce();
  expect(notice).toHaveBeenCalledWith(expect.stringContaining('Enter'),true);
 }finally{
  act(()=>root.unmount());
  vi.unstubAllGlobals();
 }
});

it('fits a single box and capsule without filling the occluded gap, including when refining the second part',async()=>{
 const first:Annotation={id:'one',instance_id:'rod',type:'polygon',kind:'foreign',class_id:'c',label:'rockbolt',color:'#0f0',
  source:'sam',bbox:null,polygon:[[10,20],[40,20],[40,30],[10,30]],obb:{cx:25,cy:25,width:30,height:10,angle:0}};
 const second:Annotation={...first,id:'two',polygon:[[120,20],[150,20],[150,30],[120,30]],
  obb:{cx:135,cy:25,width:30,height:10,angle:0},attributes:{sam3:{points:[[130,24,1]]}}};
 const updated=[[120,20],[175,20],[175,30],[120,30]];
 const items=[first,second],container=document.createElement('div'),root=createRoot(container),onCommit=vi.fn();
 let frame:FrameRequestCallback,paths:number[][]=[],xs:number[]=[];
 const ctx={
  setTransform:vi.fn(),drawImage:vi.fn(),clearRect:vi.fn(),save:vi.fn(),restore:vi.fn(),translate:vi.fn(),
  rotate:vi.fn(),roundRect:vi.fn(),setLineDash:vi.fn(),stroke:vi.fn(),closePath:vi.fn(),arc:vi.fn(),
  moveTo:(x:number)=>xs.push(x),lineTo:(x:number)=>xs.push(x),beginPath:()=>{xs=[]},
  fill:()=>{if(xs.length)paths.push(xs)}
 };
 vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT',true);
 vi.stubGlobal('ResizeObserver',class {observe(){} disconnect(){}});
 vi.stubGlobal('Image',class {onload=()=>{};set src(_value:string){this.onload()}});
 vi.stubGlobal('requestAnimationFrame',(cb:FrameRequestCallback)=>{frame=cb;return 1});
 vi.stubGlobal('fetch',async()=>({ok:true,json:async()=>({obb:second.obb,candidates:[{polygon:updated,score:1,token:7}],took_ms:1})}));
 try{
  act(()=>root.render(<SamCanvas datasetId="d" task="segment" protocol="claw_capsule_v2"
   image={{id:'i',file_name:'i.jpg',file_url:'/i.jpg',width:400,height:320,split:'train',status:'pending_capsule',version:0,review:{}}}
   classes={[{id:'c',name:'rockbolt',color:'#0f0',class_index:0}]} classId="c" kind="foreign"
   items={items} all={items.map(a=>({...a,bbox:undefined,obb:a.obb!,polygon:a.polygon!}))} selected={second.id}
   highlightIds={['one','two']} onSelect={vi.fn()} onCommit={onCommit} onPending={vi.fn()} notice={vi.fn()}
   showRoi={true} showCrop={false} busy={false} dirty={false}/>));
  const canvas=container.querySelector('canvas')!;
  Object.defineProperty(canvas,'getContext',{value:()=>ctx});
  const click=async(text:string)=>act(async()=>Array.from(container.querySelectorAll('button')).find(b=>b.textContent===text)!.click());
  const check=(right:number,boxes=1)=>{
   paths=[];ctx.roundRect.mockClear();ctx.setLineDash.mockClear();
   frame(0);
   expect(ctx.roundRect).toHaveBeenCalledOnce();
   expect(ctx.setLineDash.mock.calls.filter(([dash])=>dash.length&&dash[0]!==9)).toHaveLength(boxes);
   expect(paths).toEqual([[10,40,40,10],[120,right,right,120]]);
  };
  const toggle=Array.from(container.querySelectorAll('label')).find(l=>l.textContent==='OBB')!.querySelector('input')!;
  expect(toggle.checked).toBe(false);
  check(150,0);
  act(()=>toggle.click());
  check(150);
  expect(container.textContent).toContain('140 × 10 px');
  await click('继续补点');check(175);
  await click('确认轮廓 ↵');
  expect(onCommit).toHaveBeenCalledWith(expect.objectContaining({id:'two',instance_id:'rod',polygon:updated}));
 }finally{
  act(()=>root.unmount());
  vi.unstubAllGlobals();
 }
});

it('uses a new segment ID for each fresh prompt and keeps the selected ID for explicit refinement',async()=>{
 const polygon:Annotation['polygon']=[[12,12],[60,12],[60,60],[12,60]];
 const obb={cx:36,cy:36,width:48,height:48,angle:0};
 const item:Annotation={id:'prior',instance_id:'prior-instance',type:'polygon',class_id:'old',label:'foreign',color:'#ff0',
   kind:'foreign',source:'sam',polygon,bbox:null,obb,attributes:{sam3_guide_id:'old-guide',sam3:{points:[[30,30,1]]}}};
 const container=document.createElement('div'),root=createRoot(container),onCommit=vi.fn();
 vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT',true);
 vi.stubGlobal('ResizeObserver',class {observe(){} disconnect(){}});
 vi.stubGlobal('Image',class {onload=()=>{};set src(_value:string){this.onload()}});
 vi.stubGlobal('requestAnimationFrame',()=>1);
 vi.stubGlobal('fetch',async()=>({ok:true,json:async()=>({obb,candidates:[{polygon,score:1,token:7}],took_ms:1})}));
 try{
  act(()=>root.render(<SamCanvas datasetId="d" task="segment" protocol="coarse"
    image={{id:'i',file_name:'i.jpg',file_url:'/i.jpg',width:400,height:320,split:'train',status:'pending_capsule',version:0,review:{}}}
    classes={[]} classId="next" kind="material" items={[item]} all={[{...item,bbox:undefined,obb,polygon}]} selected={item.id}
    onSelect={vi.fn()} onCommit={onCommit} onPending={vi.fn()} notice={vi.fn()}
    showRoi={false} showCrop={false} busy={false} dirty={false}/>));
  const canvas=container.querySelector('canvas')!;
  canvas.setPointerCapture=vi.fn();
  const click=async(text:string)=>act(async()=>Array.from(container.querySelectorAll('button')).find(b=>b.textContent===text)!.click());
  const point=async(x:number,y:number)=>act(async()=>{
   for(const type of ['pointerdown','pointerup']){
    const event=new MouseEvent(type,{bubbles:true,clientX:x,clientY:y});
    canvas.dispatchEvent(Object.assign(event,{isPrimary:true,pointerId:1}));
   }
  });
  await point(140,100);await click('确认轮廓 ↵');
  await click('继续补点');await click('确认轮廓 ↵');
  await click('手绘');await point(120,110);await point(170,110);await point(130,160);await click('确认轮廓 ↵');
  const [first,refined,last]=onCommit.mock.calls.map(([a])=>a);
  expect(new Set([first.id,refined.id,last.id]).size).toBe(3);
  expect(refined).toMatchObject({id:item.id,instance_id:item.instance_id,class_id:'old',kind:'foreign'});
  for(const added of [first,last]){
   expect(added).toMatchObject({class_id:'next',kind:'material'});
   expect(added.instance_id).toBeUndefined();
   expect(added.attributes.sam3_guide_id).toBeUndefined();
  }
 }finally{
  act(()=>root.unmount());
  vi.unstubAllGlobals();
 }
});

it('keeps vertex coordinates and zoom when the editing toolbar resizes the canvas',async()=>{
 let resize:()=>void;
 vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT',true);
 vi.stubGlobal('ResizeObserver',class {
   constructor(callback:()=>void){resize=callback}
   observe(){} disconnect(){}
 });
 vi.stubGlobal('Image',class {onload=()=>{};set src(_value:string){this.onload()}});
 vi.stubGlobal('requestAnimationFrame',()=>1);
 vi.stubGlobal('fetch',async()=>({ok:true,json:async()=>({obb:{cx:160,cy:140,width:80,height:80,angle:0}})}));
 const container=document.createElement('div'),root=createRoot(container);
 const item:Annotation={id:'a',class_id:'c',label:'material',color:'#0f0',kind:'material',
   type:'polygon',source:'manual',bbox:null,obb:null,polygon:[[120,100],[200,100],[200,180],[120,180]]};
 const onCommit=vi.fn();
 try{
   act(()=>root.render(<SamCanvas datasetId="d" task="segment" protocol="coarse"
     image={{id:'i',file_name:'i.jpg',file_url:'/i.jpg',width:400,height:320,split:'train',status:'pending_capsule',version:0,review:{}}}
     classes={[]} classId="c" kind="material" items={[item]} all={[]} selected="a"
     onSelect={vi.fn()} onCommit={onCommit} onPending={vi.fn()} notice={vi.fn()}
     showRoi={false} showCrop={false} busy={false} dirty={false}/>));
   const canvas=container.querySelector('canvas')!;
   canvas.setPointerCapture=vi.fn();
   Object.defineProperty(canvas,'clientWidth',{value:416});
   const height=(value:number)=>{
     Object.defineProperty(canvas,'clientHeight',{value,configurable:true});
     act(()=>resize());
   };
   const zoom=()=>container.querySelector('.samZoom span')!.textContent;
   const click=(text:string)=>act(()=>Array.from(container.querySelectorAll('button')).find(b=>b.textContent===text)!.click());
   function pointer(type:string,x:number,y:number,button=0){
     const event=new MouseEvent(type,{bubbles:true,clientX:x,clientY:y,button});
     canvas.dispatchEvent(Object.assign(event,{isPrimary:true,pointerId:1}));
   }
   height(336);
   expect(zoom()).toBe('100%');
   click('修顶点');click('＋');
   act(()=>{
     pointer('pointerdown',50,50,1);pointer('pointermove',70,65);pointer('pointerup',70,65);
   });
   // At 125% and a pan of (+20,+15), image (120,100) is at canvas (128,108).
   height(304);
   expect(zoom()).toBe('125%');
   await act(async()=>{
     pointer('pointerdown',128,108);pointer('pointermove',138,113);pointer('pointerup',138,113);
   });
   expect(onCommit).toHaveBeenCalledWith(expect.objectContaining({polygon:[[128,104],[200,100],[200,180],[120,180]]}));
   height(336);
   expect(zoom()).toBe('125%');
   click('全图');
   height(304);
   expect(zoom()).toBe('90%');
 }finally{
   act(()=>root.unmount());
   vi.unstubAllGlobals();
 }
});
