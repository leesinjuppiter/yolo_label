// @vitest-environment jsdom

import {act} from 'react';
import {createRoot} from 'react-dom/client';
import {expect,it,vi} from 'vitest';
import {SamCanvas} from './SamCanvas';

it('pans with a right drag and only adds a negative point on a short right click',async()=>{
 let resize:()=>void;
 const predictions:{points:number[][]}[]=[];
 vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT',true);
 vi.stubGlobal('ResizeObserver',class {
  constructor(callback:()=>void){resize=callback}
  observe(){} disconnect(){}
 });
 vi.stubGlobal('Image',class {onload=()=>{};set src(_value:string){this.onload()}});
 vi.stubGlobal('requestAnimationFrame',()=>1);
 vi.stubGlobal('fetch',async(url:string,req:{body:string})=>{
  if(url.endsWith('/predict'))predictions.push(JSON.parse(req.body));
  return {ok:true,json:async()=>({candidates:[],took_ms:1})};
 });
 const container=document.createElement('div'),root=createRoot(container);
 try{
  act(()=>root.render(<SamCanvas datasetId="d" task="segment" protocol="coarse"
   image={{id:'im',file_name:'im.jpg',file_url:'/im.jpg',width:400,height:320,split:'train',status:'pending_capsule',version:0,review:{}}}
   classes={[]} classId="c" kind="material" items={[]} all={[]} selected={null}
   onSelect={vi.fn()} onCommit={vi.fn()} onPending={vi.fn()} notice={vi.fn()}
   showRoi={false} showCrop={false} busy={false} dirty={false}/>));
  const canvas=container.querySelector('canvas')!;
  canvas.setPointerCapture=vi.fn();
  Object.defineProperty(canvas,'clientWidth',{value:416});
  Object.defineProperty(canvas,'clientHeight',{value:336});
  act(()=>resize());
  function pointer(type:string,x:number,y:number,button=2){
   const event=new MouseEvent(type,{bubbles:true,clientX:x,clientY:y,button});
   canvas.dispatchEvent(Object.assign(event,{isPrimary:true,pointerId:1}));
  }
  await act(async()=>{
   pointer('pointerdown',58,58,0);pointer('pointerup',58,58,0);
  });
  expect(predictions).toEqual([{points:[[50,50,1]]}]);
  await act(async()=>{
   pointer('pointerdown',120,100);pointer('pointermove',123,102);
   pointer('pointermove',140,115);pointer('pointerup',144,118);
  });
  expect(predictions).toHaveLength(1);
  expect(canvas.setPointerCapture).toHaveBeenCalledWith(1);
  // Panning (+24,+18) moves image pixel (100,100) to canvas pixel (132,126).
  await act(async()=>{
   pointer('pointerdown',132,126);pointer('pointercancel',132,126);
   pointer('pointerdown',132,126);pointer('pointermove',134,127);
  });
  expect(predictions).toHaveLength(1);
  await act(async()=>pointer('pointerup',134,127));
  expect(predictions[1]).toEqual({points:[[50,50,1],[100,100,0]]});
  await act(async()=>{
   pointer('pointerdown',80,70);pointer('pointermove',110,90);pointer('pointerup',80,70);
  });
  expect(predictions).toHaveLength(2);
 }finally{
  act(()=>root.unmount());
  vi.unstubAllGlobals();
 }
});
