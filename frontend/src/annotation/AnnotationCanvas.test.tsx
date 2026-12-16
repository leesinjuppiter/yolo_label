// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AnnotationCanvas, type AnnotationDraft } from "./AnnotationCanvas";
import type { Annotation, ClassLabel, ImageItem } from "../types";

vi.mock("react-konva", async () => {
  const { forwardRef, useImperativeHandle } = await import("react");
  const { default: Konva } = await import("konva");
  return {
    Stage: ({ children, ...props }: any) => <div data-testid="stage" {...props}>{children}</div>,
    Layer: ({ children }: any) => <div>{children}</div>,
    Group: ({ children }: any) => <div>{children}</div>,
    Image: () => <div data-testid="image" />,
    Line: ({draggable,onDragEnd,onMouseDown,...props}:any) => <div data-testid="line" onMouseDown={event=>{if(onMouseDown){(event as any).cancelBubble=true;event.stopPropagation();onMouseDown({cancelBubble:true});}}}>{draggable&&<button aria-label="移动多边形" onClick={()=>onDragEnd({target:{x:()=>5,y:()=>2,position:()=>undefined}})}>移动</button>}</div>,
    Circle: ({draggable,onDragEnd,onDblClick,onClick,onMouseDown,listening,radius,x,y}:any) => listening===false?<div data-testid="roi" data-radius={radius} data-x={x} data-y={y}/>:<button aria-label={draggable?"多边形顶点":"边中点"} onMouseDown={e=>{e.stopPropagation();onMouseDown?.({cancelBubble:true});}} onClick={()=>{if(draggable)onDragEnd({target:{x:()=>20,y:()=>15}});else onClick?.({cancelBubble:true});}} onDoubleClick={()=>onDblClick?.({cancelBubble:true})}>点</button>,
    Rect: forwardRef((_props: any, ref) => {
      const { draggable, onClick, onTransformEnd, onDragMove, onDragEnd, dragBoundFunc } = _props;
      useImperativeHandle(ref, () => null);
      return <div data-testid="rect" data-radius={_props.cornerRadius} data-rotation={_props.rotation} data-stroke={_props.strokeWidth} data-width={_props.width} data-fill={_props.fill}>
        {onDragMove && <button aria-label="拖动OBB预览" onClick={()=>onDragMove({target:{x:()=>60,y:()=>50}})}>拖动预览</button>}
        {draggable && <button aria-label="选择 OBB" onClick={onClick}>OBB</button>}
        {onDragEnd && <button aria-label="向右下拖动框" onClick={event=>{
          const stage = event.currentTarget.closest("[data-testid='stage']")!;
          const node = new Konva.Rect({x:_props.x,y:_props.y,width:_props.width,height:_props.height,rotation:_props.rotation,offsetX:_props.offsetX,offsetY:_props.offsetY});
          Object.defineProperty(node, "getStage", {value:()=>({
            width:()=>Number(stage.getAttribute("width")), height:()=>Number(stage.getAttribute("height")), batchDraw:()=>undefined,
          })});
          const proposed = { x: 200, y: 200 };
          node.setAbsolutePosition(dragBoundFunc?.call(node, proposed) ?? proposed);
          const bounds = node.getClientRect({ skipStroke: true });
          event.currentTarget.dataset.right = String(bounds.x + bounds.width);
          event.currentTarget.dataset.bottom = String(bounds.y + bounds.height);
          onDragEnd({ target: node });
        }}>拖动框</button>}
        {onTransformEnd && <button aria-label="旋转 OBB" onClick={() => onTransformEnd({ target: transformTarget() })}>变换</button>}
      </div>;
    }),
    Transformer: forwardRef(({ rotateEnabled }: any, ref) => {
      useImperativeHandle(ref, () => ({ nodes: () => undefined, getLayer: () => ({ batchDraw: () => undefined }) }));
      return <div data-testid="obb-transformer" data-rotate-enabled={String(rotateEnabled)} />;
    }),
  };
});

function transformTarget() {
  return {
    x: () => 50,
    y: () => 40,
    width: () => 40,
    height: () => 20,
    rotation: () => 45,
    scaleX: (value?: number) => value === undefined ? 1.5 : undefined,
    scaleY: (value?: number) => value === undefined ? 2 : undefined,
  };
}

const image: ImageItem = {
  id: "img-1",

  file_name: "vehicle.png",
  width: 100,
  height: 80,
  split: "train",
  status: "annotated",
  review: {}, version:0,
  file_url: "/api/images/img-1/file",


};

const classes: ClassLabel[] = [{ id: "cls-1", class_index: 0, name: "vehicle", color: "#22c55e" }];

const annotation: Annotation = {
  id: "ann-1",


  class_id: classes[0].id,

  label: "vehicle",
  color: classes[0].color,
  type: "obb",
  bbox: null,
  polygon: null,
  obb: { cx: 45, cy: 35, width: 30, height: 20, angle: 20 },
  source: "manual",
  kind:"foreign", instance_id:"inst-1", occluded:true, visible_fraction:.8, attributes:{original_type:"obb"},


};

let root: Root | undefined;
let container: HTMLDivElement | undefined;
const originalImage = window.Image;

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  class ReadyImage {
    onload: (() => void) | null = null;
    set src(_value: string) { this.onload?.(); }
  }
  Object.defineProperty(window, "Image", { configurable: true, writable: true, value: ReadyImage });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
  Object.defineProperty(window, "Image", { configurable: true, writable: true, value: originalImage });
});

describe("AnnotationCanvas OBB interactions", () => {
  it("keeps a newly drawn rotated box inside the image on two consecutive outward drags", async () => {
    let annotations: Annotation[] = [];
    const render = () => root?.render(<AnnotationCanvas image={image} classes={classes} annotations={annotations} activeClassId="cls-1" taskType="obb" onChange={onChange} />);
    const onChange = vi.fn((drafts: AnnotationDraft[]) => {
      annotations = drafts.map(draft => ({
        ...annotation, ...draft,
        id: draft.id ?? annotation.id, bbox: draft.bbox ?? null, polygon: draft.polygon ?? null, obb: draft.obb ?? null,
      }));
      render();
    });
    await act(async () => { render(); });
    const angle = container!.querySelector<HTMLInputElement>("[aria-label='OBB angle']")!;
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(angle, "30");
      angle.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const stage = container!.querySelector<HTMLElement>("[data-testid='stage']")!;
    let point = {x:20,y:20};
    Object.assign(stage,{getStage:()=>stage,getClassName:()=>"Stage",getPointerPosition:()=>point});
    act(() => stage.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })));
    point = {x:50,y:40};
    act(() => stage.dispatchEvent(new MouseEvent("mouseup", { bubbles: true })));
    expect(annotations[0].obb?.angle).toBe(30);

    const drag = container!.querySelector<HTMLButtonElement>("[aria-label='向右下拖动框']")!;
    const renderedEdges = [];
    const centers = [];
    for (let i = 0; i < 2; i++) {
      act(() => drag.click());
      renderedEdges.push([Number(drag.dataset.right),Number(drag.dataset.bottom)]);
      centers.push([annotations[0].obb!.cx,annotations[0].obb!.cy]);
    }
    for (const [right,bottom] of renderedEdges) {
      expect(right).toBeCloseTo(image.width);
      expect(bottom).toBeCloseTo(image.height);
    }
    expect(centers[1]).toEqual(centers[0]);
  });

  it("pans with the right button in drawing mode without sending mouse edits to the canvas", async () => {
    const onChange = vi.fn();
    await act(async () => {
      root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation]} activeClassId="cls-1" taskType="obb" onChange={onChange} />);
    });
    const viewport = container!.querySelector<HTMLElement>(".stage-wrap")!;
    const stage = container!.querySelector<HTMLElement>("[data-testid='stage']")!;
    const mouse = (type: string, button: number, buttons: number, x: number, y: number) =>
      Object.assign(new MouseEvent(type, {button, buttons, clientX:x, clientY:y, bubbles:true, cancelable:true}), {pointerId:1});
    viewport.scrollLeft = 100;
    viewport.scrollTop = 80;
    const press = mouse("pointerdown", 2, 2, 120, 130);
    act(() => {
      stage.dispatchEvent(press);
      stage.dispatchEvent(mouse("mousedown", 2, 2, 120, 130));
      stage.dispatchEvent(mouse("pointermove", -1, 2, 90, 110));
    });
    expect(press.defaultPrevented).toBe(true);
    expect(viewport.style.cursor).toBe("grabbing");
    expect([viewport.scrollLeft, viewport.scrollTop]).toEqual([130, 100]);
    const contextMenu = mouse("contextmenu", 2, 0, 90, 110);
    act(() => {
      stage.dispatchEvent(mouse("pointerup", 2, 0, 90, 110));
      stage.dispatchEvent(mouse("mouseup", 2, 0, 90, 110));
      stage.dispatchEvent(contextMenu);
      stage.dispatchEvent(mouse("pointerdown", 0, 1, 90, 110));
      stage.dispatchEvent(mouse("pointermove", -1, 1, 70, 80));
    });
    expect(contextMenu.defaultPrevented).toBe(true);
    expect(viewport.style.cursor).toBe("crosshair");
    expect([viewport.scrollLeft, viewport.scrollTop]).toEqual([130, 100]);
    expect(onChange).not.toHaveBeenCalled();
  });

  it("selects an existing OBB, applies a transform and angle edit, then removes it", async () => {
    const onChange = vi.fn();
    await act(async () => {
      root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation]} activeClassId="cls-1" taskType="obb" onChange={onChange} />);
    });

    const select = container?.querySelector<HTMLButtonElement>("[aria-label='选择 OBB']");
    expect(select).toBeTruthy();
    act(() => select?.click());
    expect(container?.textContent).toContain("已选中 OBB");
    expect(container?.querySelector("[data-testid='obb-transformer']")?.getAttribute("data-rotate-enabled")).toBe("true");

    const transform = container?.querySelector<HTMLButtonElement>("[aria-label='旋转 OBB']");
    act(() => transform?.click());
    expect(onChange).toHaveBeenLastCalledWith([
      expect.objectContaining({ obb: { cx: 50, cy: 40, width: 60, height: 40, angle: 45 },kind:"foreign",instance_id:"inst-1",occluded:true,visible_fraction:.8,attributes:{original_type:"obb"} }),
    ]);

    const angle = container?.querySelector<HTMLInputElement>("[aria-label='OBB angle']");
    const valueSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    act(() => {
      valueSetter?.call(angle, "30");
      angle?.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(onChange).toHaveBeenLastCalledWith([
      expect.objectContaining({ obb: expect.objectContaining({ angle: 30 }) }),
    ]);

    const remove = Array.from(container?.querySelectorAll<HTMLButtonElement>("button") ?? []).find((item) => item.textContent === "删除所选 OBB");
    act(() => remove?.click());
    expect(onChange).toHaveBeenLastCalledWith([]);
  });

  it("does not cancel a normal drag when pointerup precedes mouseup", async () => {
    const onChange = vi.fn();
    await act(async () => {
      root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[]} activeClassId="cls-1" taskType="detect" onChange={onChange} />);
    });

    const stage = container?.querySelector<HTMLDivElement>("[data-testid='stage']") as (HTMLDivElement & { getStage?: () => unknown; getClassName?: () => string; getPointerPosition?: () => { x: number; y: number } }) | null;
    expect(stage).toBeTruthy();
    let position = { x: 10, y: 10 };
    stage!.getStage = () => stage;
    stage!.getClassName = () => "Stage";
    stage!.getPointerPosition = () => position;

    act(() => stage?.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })));
    position = { x: 60, y: 50 };
    act(() => stage?.dispatchEvent(new MouseEvent("mousemove", { bubbles: true })));
    act(() => window.dispatchEvent(new Event("pointerup", { bubbles: true })));
    act(() => stage?.dispatchEvent(new MouseEvent("mouseup", { bubbles: true })));

    expect(onChange).toHaveBeenCalledWith([expect.objectContaining({ class_id: "cls-1", type: "bbox", bbox: { x: 10, y: 10, width: 50, height: 40 }, source: "manual" })]);
  });

  it("clears every local draft after confirmation", async () => {
    const onChange = vi.fn();
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    await act(async () => {
      root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation]} activeClassId="cls-1" taskType="obb" onChange={onChange} />);
    });

    const clear = Array.from(container?.querySelectorAll<HTMLButtonElement>("button") ?? []).find((item) => item.textContent === "清空当前任务草稿");
    act(() => clear?.click());
    expect(confirm).toHaveBeenCalledOnce();
    expect(onChange).toHaveBeenCalledWith([]);
    confirm.mockRestore();
  });

  it("blocks drawing until a class is selected", async () => {
    const onChange = vi.fn();
    await act(async () => {
      root?.render(<AnnotationCanvas image={image} classes={[]} annotations={[]} activeClassId="" taskType="detect" onChange={onChange} />);
    });

    const stage = container?.querySelector<HTMLDivElement>("[data-testid='stage']") as (HTMLDivElement & { getStage?: () => unknown; getClassName?: () => string; getPointerPosition?: () => { x: number; y: number } }) | null;
    expect(container?.textContent).toContain("请先在右侧新增一个类别");
    stage!.getStage = () => stage;
    stage!.getClassName = () => "Stage";
    stage!.getPointerPosition = () => ({ x: 10, y: 10 });
    act(() => stage?.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })));
    act(() => stage?.dispatchEvent(new MouseEvent("mouseup", { bubbles: true })));

    expect(onChange).not.toHaveBeenCalled();
  });
});

describe("Polygon editing",()=>{
 it("highlights the chosen parts, draws one shared OBB and capsule, and edits only one contour",async()=>{
  const left:Annotation={...annotation,id:"left",type:"polygon",attributes:{},obb:null,polygon:[[5,10],[30,10],[30,20],[5,20]]};
  const right:Annotation={...left,id:"right",polygon:[[65,10],[95,10],[95,20],[65,20]]};
  const onChange=vi.fn();
  const render=(highlightIds:string[])=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[left,right]}
    activeClassId="cls-1" selectedAnnotationId="right" taskType="segment" highlightIds={highlightIds} onChange={onChange}/>);
  await act(async()=>render(["left","right"]));
  expect(container!.querySelectorAll('[data-testid="line"]')).toHaveLength(4);
  const boxes=container!.querySelectorAll('[data-testid="rect"][data-stroke="1.6"]');
  expect(boxes).toHaveLength(1);
  expect(Number(boxes[0].getAttribute('data-width'))).toBeCloseTo(90);
  expect(container!.querySelectorAll('[data-testid="rect"][data-stroke="1.5"]')).toHaveLength(1);
  await act(async()=>render([]));
  expect(container!.querySelectorAll('[data-testid="line"]')).toHaveLength(2);
  act(()=>container!.querySelector<HTMLButtonElement>('[aria-label="多边形顶点"]')!.click());
  expect(onChange).toHaveBeenCalledWith([
   expect.objectContaining({id:'left',polygon:left.polygon,instance_id:'inst-1'}),
   expect.objectContaining({id:'right',polygon:[[20,15],[95,10],[95,20],[65,20]],instance_id:'inst-1'})
  ]);
 });
 it("moves a selected vertex while preserving OBB and instance metadata",async()=>{
  const polygon:Annotation={...annotation,id:"poly-1",type:"polygon",obb:null,attributes:{},polygon:[[10,10],[40,10],[40,30]],kind:"material",instance_id:"particle-1"};
  const onChange=vi.fn();
  await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation,polygon]} activeClassId="cls-1" selectedAnnotationId="poly-1" taskType="segment" onChange={onChange}/>));
  const vertex=container?.querySelector<HTMLButtonElement>('[aria-label="多边形顶点"]');
  act(()=>{vertex?.dispatchEvent(new MouseEvent('mousedown',{bubbles:true}));vertex?.click();});
  expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({id:"ann-1",type:"obb"}),expect.objectContaining({id:"poly-1",instance_id:"particle-1",polygon:[[20,15],[40,10],[40,30]]})]);
  expect(onChange.mock.calls.every(([items])=>items.length===2)).toBe(true);
 });
 it("inserts a midpoint and prevents removing the last three vertices",async()=>{
  const polygon:Annotation={...annotation,id:"poly-1",type:"polygon",obb:null,attributes:{},polygon:[[10,10],[40,10],[40,30]]};const onChange=vi.fn();
  await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[polygon]} activeClassId="cls-1" selectedAnnotationId="poly-1" taskType="segment" onChange={onChange}/>));
  const vertex=container?.querySelector<HTMLButtonElement>('[aria-label="多边形顶点"]');act(()=>vertex?.dispatchEvent(new MouseEvent('dblclick',{bubbles:true})));
  expect(onChange).not.toHaveBeenCalled();
  const midpoint=container?.querySelector<HTMLButtonElement>('[aria-label="边中点"]');act(()=>midpoint?.click());
  expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({polygon:[[10,10],[25,10],[40,10],[40,30]]})]);
 });
});

describe("task isolation and viewport",()=>{
 it("keeps contours read-only in OBB mode and deletes only an editable selection",async()=>{
  const polygon:Annotation={...annotation,id:"poly-readonly",type:"polygon",obb:null,polygon:[[10,10],[40,10],[40,30]]};const onChange=vi.fn();
  await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation,polygon]} activeClassId="cls-1" selectedAnnotationId="poly-readonly" taskType="obb" onChange={onChange}/>));
  expect(Array.from(container!.querySelectorAll('button')).some(b=>b.textContent==='Polygon')).toBe(false);
  expect(container?.querySelector('[aria-label="多边形顶点"]')).toBeNull();
  act(()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'Delete'})));
  expect(onChange).not.toHaveBeenCalled();
  await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation,polygon]} activeClassId="cls-1" selectedAnnotationId="ann-1" taskType="obb" onChange={onChange}/>));
  act(()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'Delete'})));
  expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({id:'poly-readonly'})]);
 });
 it("updates capsule ROI preview during a drag without saving",async()=>{
  const onChange=vi.fn();await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation]} activeClassId="cls-1" taskType="obb" onChange={onChange}/>));
  const drag=container?.querySelector<HTMLButtonElement>('[aria-label="拖动OBB预览"]');act(()=>drag?.click());
  const rois=container?.querySelectorAll('[data-testid="rect"][data-stroke="1.5"]');
  expect(rois?.length).toBeGreaterThan(0);expect(onChange).not.toHaveBeenCalled();
 });
 it("changes display scale around the pointer without modifying annotation pixels",async()=>{
  const onChange=vi.fn();const large={...image,width:1000,height:800};
  vi.stubGlobal('requestAnimationFrame',(callback:FrameRequestCallback)=>{callback(0);return 1;});
  await act(async()=>root?.render(<AnnotationCanvas image={large} classes={classes} annotations={[annotation]} activeClassId="cls-1" taskType="obb" onChange={onChange}/>));
  const native=Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='原尺寸')!;act(()=>native.click());
  expect(container?.querySelector('[data-testid="stage"]')?.getAttribute('width')).toBe('1000');
  const scroll=container?.querySelector<HTMLElement>('.stage-wrap')!;Object.defineProperty(scroll,'clientWidth',{value:600});Object.defineProperty(scroll,'clientHeight',{value:400});scroll.scrollLeft=100;scroll.scrollTop=50;
  act(()=>scroll.dispatchEvent(new WheelEvent('wheel',{ctrlKey:true,deltaY:-100,clientX:200,clientY:100,bubbles:true,cancelable:true})));
  expect(Number(container?.querySelector('[data-testid="stage"]')?.getAttribute('width'))).toBeCloseTo(1150);
  expect(scroll.scrollLeft).toBeCloseTo(145);expect(scroll.scrollTop).toBeCloseTo(72.5);expect(onChange).not.toHaveBeenCalled();vi.unstubAllGlobals();
 });
});

describe("explicit OBB reconstruction and angle increments",()=>{
 it("rebuilds a historical box only after explicit confirmation while retaining its original corners",async()=>{
  const original:[number,number][]=[[0,10],[50,10],[40,30],[0,30]];
  const clipped:Annotation={...annotation,id:"historical",type:"polygon",obb:null,polygon:original,attributes:{clipped_quadrilateral:true,segmentation_ground_truth:false}};
  const onChange=vi.fn(),confirm=vi.spyOn(window,"confirm").mockReturnValue(true);
  await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[clipped]} activeClassId="cls-1" selectedAnnotationId="historical" taskType="obb" onChange={onChange}/>));
  expect(container?.querySelector('[aria-label="多边形顶点"]')).toBeNull();
  const rebuild=Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='按 OBB 重建历史框')!;act(()=>rebuild.click());
  expect(confirm).toHaveBeenCalledOnce();expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({id:'historical',type:'obb',attributes:expect.objectContaining({original_polygon:original,clipped_quadrilateral:false,reconstructed_from:'clipped_obb',segmentation_ground_truth:false})})]);confirm.mockRestore();
 });
 it("changes selected OBB angle by the selected step",async()=>{
  const onChange=vi.fn();await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation]} activeClassId="cls-1" selectedAnnotationId="ann-1" taskType="obb" onChange={onChange}/>));
  const step=container?.querySelector<HTMLSelectElement>('[aria-label="角度步长"]')!;act(()=>{Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value')!.set!.call(step,'5');step.dispatchEvent(new Event('change',{bubbles:true}));});
  const plus=Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='＋5°')!;act(()=>plus.click());
  expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({obb:expect.objectContaining({angle:25}),instance_id:'inst-1'})]);
 });
});


it("uses B for selection and N for the current task in both task modes",async()=>{
 const onChange=vi.fn();
 for(const mode of ['obb','segment'] as const){
  await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[]} activeClassId="cls-1" taskType={mode} onChange={onChange}/>));
  act(()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'b'})));
  expect(Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='选择')?.className).toContain('active');
  act(()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'n'})));
  expect(Array.from(container!.querySelectorAll('button')).find(b=>b.textContent===(mode==='obb'?'OBB':'Polygon'))?.className).toContain('active');
  act(()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'})));
  expect(Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='选择')?.className).toContain('active');
 }
 expect(onChange).not.toHaveBeenCalled();
});


it("uses the full remaining height on a tall viewport and follows window resize",async()=>{
 const descriptor=Object.getOwnPropertyDescriptor(window,'innerHeight');
 Object.defineProperty(window,'innerHeight',{configurable:true,value:1241});
 const onChange=vi.fn();
 try{
  await act(async()=>root?.render(<AnnotationCanvas image={{...image,width:1600,height:1800}} classes={classes} annotations={[]} activeClassId="cls-1" taskType="obb" onChange={onChange}/>));
  const viewport=container?.querySelector<HTMLElement>('.stage-wrap')!;
  expect(viewport.style.height).toBe('1176px');expect(viewport.style.maxHeight).toBe('');
  Object.defineProperty(window,'innerHeight',{configurable:true,value:1000});
  act(()=>window.dispatchEvent(new Event('resize')));
  expect(viewport.style.height).toBe('935px');expect(onChange).not.toHaveBeenCalled();
 }finally{if(descriptor)Object.defineProperty(window,'innerHeight',descriptor);}
});

it("auto-creates a 29x29 min box on click for material and switches to select mode",async()=>{
 const onChange=vi.fn(),onSelectAnnotation=vi.fn();
 await act(async()=>root?.render(<AnnotationCanvas image={{...image,width:400,height:300}} classes={classes} annotations={[]} activeClassId="cls-1" taskType="obb" protocol="claw_capsule_v2" activeKind="material" onSelectAnnotation={onSelectAnnotation} onChange={onChange}/>));
 const stage=container?.querySelector<HTMLElement>('[data-testid="stage"]')!;
 let ptr={x:80,y:60};
 Object.defineProperty(stage,'getStage',{configurable:true,value:()=>({getPointerPosition:()=>ptr})});
 Object.defineProperty(stage,'getClassName',{configurable:true,value:()=>'Stage'});
 await act(async()=>{
  ptr={x:80,y:60};
  stage.dispatchEvent(new MouseEvent('mousedown',{bubbles:true}));
 });
 await act(async()=>{
  ptr={x:80,y:60};
  stage.dispatchEvent(new MouseEvent('mouseup',{bubbles:true}));
 });
 expect(onChange).toHaveBeenCalledTimes(1);
 expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({obb:{cx:80,cy:60,width:29,height:29,angle:0}})]);
 expect(onSelectAnnotation).toHaveBeenCalledTimes(1);
 expect(Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='选择')?.className).toContain('active');

 act(()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'n'})));
 expect(Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='OBB')?.className).toContain('active');

 await act(async()=>{
  ptr={x:20,y:20};
  stage.dispatchEvent(new MouseEvent('mousedown',{bubbles:true}));
 });
 await act(async()=>{
  ptr={x:60,y:45};
  stage.dispatchEvent(new MouseEvent('mouseup',{bubbles:true}));
 });
 expect(onChange).toHaveBeenCalledTimes(2);
 expect(onChange).toHaveBeenLastCalledWith([expect.objectContaining({obb:{cx:40,cy:32.5,width:40,height:25,angle:0}})]);
 expect(onSelectAnnotation).toHaveBeenCalledTimes(2);
 expect(Array.from(container!.querySelectorAll('button')).find(b=>b.textContent==='选择')?.className).toContain('active');
});

it("uses transparent fill when selecting a surrounding_material box and keeps translucent fill for foreign",async()=>{
 const matAnn:Annotation={...annotation,id:'mat-1',kind:'material',label:'surrounding_material',color:'#22c55e'};
 const onChange=vi.fn();
 await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[matAnn]} activeClassId="cls-1" selectedAnnotationId="mat-1" taskType="obb" onChange={onChange}/>));
 expect(container?.querySelector('[data-testid="rect"]')?.getAttribute('data-fill')).toBe('transparent');

 await act(async()=>root?.render(<AnnotationCanvas image={image} classes={classes} annotations={[annotation]} activeClassId="cls-1" selectedAnnotationId="ann-1" taskType="obb" onChange={onChange}/>));
 expect(container?.querySelector('[data-testid="rect"][data-width="30"]')?.getAttribute('data-fill')).toBe('#22c55e22');
});
