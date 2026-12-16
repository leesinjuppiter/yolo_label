import { useEffect, useMemo, useRef, useState } from "react";
import Konva from "konva";
import { Image as KonvaImage, Layer, Line, Rect, Stage, Transformer, Circle, Group } from "react-konva";
import { foreignRegions, enclosingOBB, instanceKey, linkedContourBoxes } from "../utils/regions";
import { apiUrl } from "../api/client";
import type { Annotation, BBox, ClassLabel, ImageItem, OBB, Protocol, SamCapabilities, TaskType } from "../types";
import { clamp, clampBBoxToImage, clampOBBToImage, MIN_MATERIAL_LONG_SIDE, MIN_SHAPE_SIZE, normalizeAngle, normalizeBBox, toOriginalPoint, zoomScrollOffset } from "../utils/geometry";

export type AnnotationDraft = {
  id?: string;
  instance_id?: string; kind?: "foreign" | "material" | "ignore"; occluded?: boolean; ignore?: boolean; visible_fraction?: number|null; attributes?: Record<string,unknown>;
  class_id: string;
  type: "bbox" | "polygon" | "obb" | "classify";
  bbox?: BBox;
  polygon?: [number, number][];
  obb?: OBB;
  source: "manual" | "imported" | "sam" | "auto";
};

interface Props {
  image: ImageItem;
  classes: ClassLabel[];
  annotations: Annotation[];
  activeClassId: string;
  selectedAnnotationId?: string | null;
  highlightIds?: string[];
  onSelectAnnotation?: (id: string | null) => void;
  taskType: TaskType;
  onChange: (annotations: AnnotationDraft[]) => void;
  onStartSam?: () => void;
  onSamBox?: (box: BBox) => Promise<void>;
  onSamPoints?: (points: [number, number][]) => Promise<void>;
  showRoi?: boolean; showCrop?: boolean; protocol?: Protocol; activeKind?: "foreign" | "material" | "ignore"; onNotice?: (message: string, isError?: boolean) => void; regionAnnotations?: AnnotationDraft[];
  samBusy?: boolean;
  samCapabilities?: SamCapabilities;
}

const MAX_WIDTH = 900;
const MAX_HEIGHT = 620;

type DrawingTool = "bbox" | "polygon" | "obb" | "sam" | "sam_point" | "pan" | "select";

const taskTool = (taskType: TaskType): DrawingTool => ({ detect: "bbox", segment: "polygon", obb: "obb", classify: "bbox" } satisfies Record<TaskType, DrawingTool>)[taskType];

export function AnnotationCanvas({ image, classes, annotations, activeClassId, selectedAnnotationId, highlightIds, onSelectAnnotation, taskType, onChange, onStartSam, onSamBox, onSamPoints, samBusy = false, samCapabilities, showRoi = true, showCrop = false, protocol, activeKind = "material", regionAnnotations }: Props) {
  const [previewObb,setPreviewObb]=useState<{id:string;obb:OBB}>();
  const classNames=useMemo(()=>Object.fromEntries(classes.map(c=>[c.id,c.name])),[classes]);
  const isAutoMinMaterial = classNames[activeClassId]?.toLowerCase() === "surrounding_material" || activeKind === "material";
  const all=(regionAnnotations??annotations).map(a=>previewObb&&a.id===previewObb.id?{...a,obb:previewObb.obb}:a);
  const linked=taskType==="segment"?linkedContourBoxes(all):new Map<string,OBB>();
  const visibleInstances=new Set(annotations.map(instanceKey));
  const regions=foreignRegions(all,protocol,classNames,image,linked);
  const [imageElement, setImageElement] = useState<HTMLImageElement>();
  const [tool, setTool] = useState<DrawingTool>(() => taskTool(taskType));
  const [dragStart, setDragStart] = useState<[number, number]>();
  const [dragEnd, setDragEnd] = useState<[number, number]>();
  const [polygonPoints, setPolygonPoints] = useState<[number, number][]>([]);
  const [angle, setAngle] = useState(0);
  const [angleStep,setAngleStep]=useState(1);
  const [selectedObbId, setSelectedObbId] = useState<string>();
  const [selectedBboxId, setSelectedBboxId] = useState<string>();
  const [viewport,setViewport]=useState({width:MAX_WIDTH,height:MAX_HEIGHT});
  const [viewMode,setViewMode]=useState<"fit"|"width"|"native"|"manual">("fit");
  const [manualScale,setManualScale]=useState(1);
  const fitScale=Math.min(viewport.width/image.width,viewport.height/image.height,1);
  const viewScale=viewMode==="fit"?fitScale:viewMode==="width"?viewport.width/image.width:viewMode==="native"?1:manualScale;
  const displaySize={width:image.width*viewScale,height:image.height*viewScale};
  const scrollRef = useRef<HTMLDivElement>(null);
  const panRef = useRef<{pointerId:number;buttonMask:number;x:number;y:number;left:number;top:number}>();
  const [isPanning, setIsPanning] = useState(false);
  const finishPan = (pointerId: number) => {
    if (panRef.current?.pointerId !== pointerId) return;
    panRef.current = undefined;
    const viewportElement = scrollRef.current;
    if (viewportElement?.hasPointerCapture?.(pointerId)) viewportElement.releasePointerCapture(pointerId);
    setIsPanning(false);
  };
  const transformerRef = useRef<Konva.Transformer>(null);
  const obbRefs = useRef<Record<string, Konva.Rect | null>>({});
  const bboxRefs = useRef<Record<string, Konva.Rect | null>>({});

  useEffect(() => {
    const element = new window.Image();
    element.onload = () => {
      setImageElement(element);

    };
    element.src = image.file_url.startsWith("http") ? image.file_url : apiUrl(image.file_url);
  }, [image.id,image.file_url]);

  useEffect(() => {
    setViewMode("fit");
    setPreviewObb(undefined);
    setTool(taskTool(taskType));
    setPolygonPoints([]);
    setDragStart(undefined);
    setDragEnd(undefined);
    setSelectedObbId(undefined);
    setSelectedBboxId(undefined);
  }, [taskType, image.id]);

  useEffect(() => {
    if (tool === "sam_point" && !samCapabilities?.point_prompt_available) setTool("polygon");
  }, [samCapabilities?.point_prompt_available, tool]);

  useEffect(()=>{
    const element=scrollRef.current;if(!element)return;
    const measure=()=>{const top=element.getBoundingClientRect().top;setViewport({width:element.clientWidth||MAX_WIDTH,height:Math.max(240,window.innerHeight-top-65)});};
    measure();const observer=typeof ResizeObserver!=="undefined"?new ResizeObserver(measure):undefined;observer?.observe(element);
    window.addEventListener("resize",measure);return()=>{observer?.disconnect();window.removeEventListener("resize",measure);};
  },[]);
  const zoomAt=(next:number,clientX?:number,clientY?:number)=>{
    const element=scrollRef.current;if(!element)return;
    const bounds=element.getBoundingClientRect();const x=clientX===undefined?element.clientWidth/2:clientX-bounds.left,y=clientY===undefined?element.clientHeight/2:clientY-bounds.top;
    const scale=clamp(next,.05,8);
    const left=zoomScrollOffset(element.scrollLeft,x,element.clientWidth,displaySize.width,image.width*scale,true),top=zoomScrollOffset(element.scrollTop,y,element.clientHeight,displaySize.height,image.height*scale);
    setManualScale(scale);setViewMode("manual");
    requestAnimationFrame(()=>{element.scrollLeft=left;element.scrollTop=top;});
  };
  useEffect(()=>{
    const element=scrollRef.current;if(!element)return;
    const wheel=(event:WheelEvent)=>{if(!event.ctrlKey)return;event.preventDefault();zoomAt(viewScale*(event.deltaY<0?1.15:1/1.15),event.clientX,event.clientY);};
    element.addEventListener("wheel",wheel,{passive:false});return()=>element.removeEventListener("wheel",wheel);
  },[viewScale]);
  const editable=(annotation:Annotation)=>annotation.type===(taskType==="segment"?"polygon":taskType==="obb"?"obb":"bbox")&&!(annotation.type==="polygon"&&(annotation.attributes?.clipped_quadrilateral||annotation.attributes?.original_type==="obb"));
  const scale = useMemo(() => ({ x: displaySize.width / image.width, y: displaySize.height / image.height }), [displaySize, image]);
  const effectiveSelectedAnnotationId = selectedAnnotationId !== undefined ? selectedAnnotationId : selectedObbId ?? selectedBboxId;
  const selectedObb = annotations.find((item) => item.id === effectiveSelectedAnnotationId && item.type === "obb" && taskType === "obb");
  const selectedHistorical=taskType==="obb"?annotations.find(item=>item.id===effectiveSelectedAnnotationId&&(item.attributes?.clipped_quadrilateral||item.attributes?.original_type==="obb")&&item.polygon):undefined;
  const selectedBbox = annotations.find((item) => item.id === effectiveSelectedAnnotationId && item.type === "bbox" && taskType === "detect");

  useEffect(() => {
    const node = selectedObb ? obbRefs.current[selectedObb.id] : selectedBbox ? bboxRefs.current[selectedBbox.id] : null;
    transformerRef.current?.nodes(node ? [node] : []);
    transformerRef.current?.getLayer()?.batchDraw();
  }, [annotations, selectedBbox, selectedObb]);

  useEffect(() => {
    if (!dragStart) return;
    const cancelDrawing = () => {
      setDragStart(undefined);
      setDragEnd(undefined);
    };
    window.addEventListener("mouseup", cancelDrawing);
    return () => {
      window.removeEventListener("mouseup", cancelDrawing);
    };
  }, [dragStart]);

  const toOriginal = (point: [number, number]) => toOriginalPoint(point, displaySize.width, displaySize.height, image.width, image.height);
  const pointer = (event: { target: { getStage: () => { getPointerPosition: () => { x: number; y: number } | null } | null } }): [number, number] | undefined => {
    const stage = event.target.getStage();
    const position = stage?.getPointerPosition();
    if (!position) return undefined;
    return [clamp(position.x, 0, displaySize.width), clamp(position.y, 0, displaySize.height)];
  };
  const toStageObb = (obb: OBB): OBB => ({ ...obb, cx: obb.cx * scale.x, cy: obb.cy * scale.y, width: obb.width * scale.x, height: obb.height * scale.y });
  const toImageObb = (obb: OBB): OBB => clampOBBToImage(
    { ...obb, cx: obb.cx / scale.x, cy: obb.cy / scale.y, width: obb.width / scale.x, height: obb.height / scale.y, angle: normalizeAngle(obb.angle) },
    image.width,
    image.height,
  );

  const replaceBbox = (id: string, stageBox: BBox) => {
    const updated = clampBBoxToImage(
      { x: stageBox.x / scale.x, y: stageBox.y / scale.y, width: stageBox.width / scale.x, height: stageBox.height / scale.y },
      image.width,
      image.height,
    );
    onChange(annotations.map((item) => item.id === id && item.type === "bbox" ? { ...toDraft(item), bbox: updated } : toDraft(item)));
  };

  const replaceObb = (id: string, stageObb: OBB) => {
    const updated = toImageObb(stageObb);
    onChange(annotations.map((item) => item.id === id && item.type === "obb" ? { ...toDraft(item), obb: updated } : toDraft(item)));
  };
  const removeSelectedObb = () => {
    if (!selectedObb?.id) return;
    onChange(annotations.filter((item) => item.id !== selectedObb.id).map(toDraft));
    setSelectedObbId(undefined);
    onSelectAnnotation?.(null);
  };
  const finishPolygon = () => {
    if (polygonPoints.length < 3) return;
    const id=newDraftId();
    onChange([...annotations.map(toDraft), { id, class_id: activeClassId, type: "polygon", polygon: polygonPoints.map(toOriginal), source: "manual" }]);
    onSelectAnnotation?.(id);
    setTool("select");
    setPolygonPoints([]);
  };
  const clearAllDrafts = () => {
    if (!annotations.length || !window.confirm("清空当前任务可编辑标注？只读参考将保留，删除结果会在点击保存后写入。")) return;
    onChange(annotations.filter(a=>!editable(a)).map(toDraft));
    setPolygonPoints([]);
    setDragStart(undefined);
    setDragEnd(undefined);
    setSelectedBboxId(undefined);
    setSelectedObbId(undefined);
    onSelectAnnotation?.(null);
  };
  useEffect(()=>{
    const keydown=(event:KeyboardEvent)=>{
      if(event.ctrlKey||event.metaKey||event.altKey||["INPUT","TEXTAREA","SELECT"].includes((event.target as HTMLElement)?.tagName))return;
      const key=event.key.toLowerCase();
      if(key==="b"){event.preventDefault();setTool("select");setPolygonPoints([]);setDragStart(undefined);setDragEnd(undefined);}
      else if(key==="n"){event.preventDefault();setTool(taskTool(taskType));setPolygonPoints([]);setDragStart(undefined);setDragEnd(undefined);}
      else if(key==="escape"){event.preventDefault();setTool("select");setPolygonPoints([]);setDragStart(undefined);setDragEnd(undefined);setSelectedObbId(undefined);setSelectedBboxId(undefined);onSelectAnnotation?.(null);}
      else if(key==="delete"&&effectiveSelectedAnnotationId){const selected=annotations.find(a=>a.id===effectiveSelectedAnnotationId);if(selected&&editable(selected)){event.preventDefault();onChange(annotations.filter(a=>a.id!==selected.id).map(toDraft));onSelectAnnotation?.(null);setSelectedObbId(undefined);setSelectedBboxId(undefined);}}
    };
    window.addEventListener("keydown",keydown);return()=>window.removeEventListener("keydown",keydown);
  },[annotations,taskType,effectiveSelectedAnnotationId,onChange]);
  const changeAngle=(next:number)=>{if(!Number.isFinite(next))return;if(selectedObb?.obb)replaceObb(selectedObb.id,{...toStageObb(selectedObb.obb),angle:next});else setAngle(normalizeAngle(next));};
  const rebuildHistorical=()=>{
    if(!selectedHistorical?.polygon||!window.confirm("按最小外接矩形重建可编辑 OBB？原始四点将保存在属性与历史中，保存后生效。"))return;
    const enclosing=enclosingOBB(selectedHistorical.polygon);if(!enclosing)return;
    const obb=clampOBBToImage(enclosing,image.width,image.height);
    onChange(annotations.map(item=>item.id===selectedHistorical.id?{...toDraft(item),type:"obb",polygon:undefined,obb,attributes:{...item.attributes,original_polygon:item.polygon,clipped_quadrilateral:false,reconstructed_from:"clipped_obb",segmentation_ground_truth:false}}:toDraft(item)));
  };
  const samConfigured = samCapabilities?.model_configured ?? false;
  const pointPromptAvailable = samCapabilities?.point_prompt_available ?? false;
  const canAnnotate = Boolean(activeClassId);
  const selectedAngle = selectedObb?.obb?.angle ?? angle;
  const draftObb = dragStart && dragEnd && tool === "obb" ? normalizeBBox(dragStart, dragEnd) : undefined;

  return (
    <section className="canvas-card">
      <div className="canvas-toolbar">
        <div>
          <span className="eyebrow">ANNOTATION</span>
          <h2>{image.file_name}</h2>
          <div className="canvas-ruler"><span aria-hidden="true" style={{width:MIN_MATERIAL_LONG_SIDE * scale.x}}/>29 px (≈28 mm) 临界标尺</div>
        </div>
        <div className="tool-group">
          <button className={tool === "select" ? "button active":"button"} onClick={()=>{setTool("select");setPolygonPoints([]);}}>选择</button>
          {taskType === "detect" && <button className={tool === "bbox" ? "button active" : "button"} disabled={!canAnnotate} onClick={() => { setTool("bbox"); setPolygonPoints([]); }}>BBox</button>}
          {taskType === "segment" && <><button className={tool === "polygon" ? "button active" : "button"} disabled={!canAnnotate} onClick={() => { setTool("polygon"); setDragStart(undefined); }}>Polygon</button>{onStartSam?<button type="button" className="button" onClick={onStartSam}>智能点选 / 框选</button>:<><button className={tool === "sam" ? "button active" : "button"} disabled={!canAnnotate || samBusy || !samCapabilities?.box_prompt_available} onClick={() => { setTool("sam"); setPolygonPoints([]); }}>{samConfigured ? "SAM 框选" : "框形建议"}</button><button className={tool === "sam_point" ? "button active" : "button"} disabled={!canAnnotate || samBusy || !pointPromptAvailable} title={pointPromptAvailable ? undefined : "配置 YWA_SAM_MODEL 后可用"} onClick={() => { setTool("sam_point"); setPolygonPoints([]); }}>{pointPromptAvailable ? "SAM 点选" : "SAM 点选（需配置）"}</button></>}</>}
          {taskType === "obb" && <><button className={tool === "obb" ? "button active" : "button"} disabled={!canAnnotate} onClick={() => { setTool("obb"); setPolygonPoints([]); }}>OBB</button><label className="angle-input">角度<input aria-label="OBB angle" type="number" value={selectedAngle} step={angleStep} onChange={(event)=>changeAngle(Number(event.target.value))} /></label><label className="angle-input">步长<select aria-label="角度步长" value={angleStep} onChange={event=>setAngleStep(Number(event.target.value))}><option value="0.1">0.1°</option><option value="1">1°</option><option value="5">5°</option></select></label><button title="逆时针微调" onClick={()=>changeAngle(selectedAngle-angleStep)}>−{angleStep}°</button><button title="顺时针微调" onClick={()=>changeAngle(selectedAngle+angleStep)}>＋{angleStep}°</button>{selectedObb && <button className="button danger" onClick={removeSelectedObb}>删除所选 OBB</button>}</>}
          {selectedHistorical&&<button className="button" onClick={rebuildHistorical}>按 OBB 重建历史框</button>}
          {tool === "polygon" && <button className="button primary" disabled={!canAnnotate} onClick={finishPolygon}>完成多边形</button>}
          <button className={tool === "pan" ? "button active":"button"} onClick={()=>setTool("pan")}>平移</button><button className="button" onClick={()=>zoomAt(viewScale/1.25)}>−</button><span>{Math.round(viewScale*100)}%</span><button className="button" onClick={()=>zoomAt(viewScale*1.25)}>＋</button><button className={viewMode==="fit"?"button active":"button"} onClick={()=>setViewMode("fit")}>自适应</button><button className={viewMode==="width"?"button active":"button"} onClick={()=>setViewMode("width")}>适宽</button><button className={viewMode==="native"?"button active":"button"} onClick={()=>setViewMode("native")}>原尺寸</button>
          <button className="button danger" disabled={!annotations.length} onClick={clearAllDrafts}>清空当前任务草稿</button>
        </div>
      </div>
      <p className="hint">当前类别：{classes.find((item) => item.id === activeClassId)?.name ?? "未选择"}。{!canAnnotate ? "请先在右侧新增一个类别，再开始绘制。" : tool === "select" ? (selectedObb ? "已选中 OBB：拖动可移动，八向手柄可调大小，顶部圆形手柄或工具栏可调方向；按 N 新建下一个框。" : "选择实例后拖动顶点或框；点击 Polygon 或 OBB 可绘制新实例。") : tool === "polygon" ? "点击轮廓顶点并完成多边形；选中已有轮廓可拖顶点，双击顶点删除，点击边中点插点。" : tool === "pan" ? "拖动画面平移，使用缩放按钮查看小颗粒。" : tool === "obb" ? (selectedObb ? "已选中 OBB：拖动可移动，四角手柄可缩放，顶部圆形手柄可旋转。" : isAutoMinMaterial ? "单击即在落点生成 29×29 px 最小框（或直接拖出 ≥29 px 大框），生成后自动切到选择模式调整方向与大小；按 N 新建下一个。" : "拖拽创建 OBB；点击既有框即可选择、旋转、缩放或删除。") : taskType === "detect" && selectedBbox ? "已选中框：拖动可移动，四角手柄可调整大小；BBox 不支持旋转。" : tool === "sam" ? samConfigured ? "拖拽一个提示框，SAM 会返回可确认的多边形建议。" : "未配置 SAM：框选只会生成可审阅的矩形建议，不会运行模型推理。" : tool === "sam_point" ? "点击一个前景点，SAM 会返回可确认的多边形建议。" : taskType === "segment" && !samConfigured ? "SAM 未配置；可使用 Polygon，或使用仅供审阅的框形建议。" : "坐标以原图像素保存。"}</p>
      <div
        className={isPanning ? "stage-wrap is-panning" : "stage-wrap"}
        ref={scrollRef}
        style={{overflow:"auto",height:viewport.height,cursor:isPanning?"grabbing":tool==="pan"?"grab":tool==="select"?"default":"crosshair"}}
        onContextMenu={event => event.preventDefault()}
        onMouseDownCapture={event => { if (event.button === 2) event.stopPropagation(); }}
        onMouseUpCapture={event => { if (event.button === 2) event.stopPropagation(); }}
        onPointerDownCapture={event => {
          const rightButton = event.button === 2;
          if (panRef.current || (!rightButton && (tool !== "pan" || event.button !== 0))) return;
          if (rightButton) event.preventDefault();
          const el = event.currentTarget;
          panRef.current = {pointerId:event.pointerId,buttonMask:rightButton?2:1,x:event.clientX,y:event.clientY,left:el.scrollLeft,top:el.scrollTop};
          el.setPointerCapture?.(event.pointerId);
          setIsPanning(true);
        }}
        onPointerMove={event => {
          const pan = panRef.current;
          if (!pan || pan.pointerId !== event.pointerId) return;
          if (!(event.buttons & pan.buttonMask)) {
            finishPan(event.pointerId);
            return;
          }
          event.currentTarget.scrollLeft = pan.left - (event.clientX - pan.x);
          event.currentTarget.scrollTop = pan.top - (event.clientY - pan.y);
        }}
        onPointerUp={event => finishPan(event.pointerId)}
        onPointerCancel={event => finishPan(event.pointerId)}
        onLostPointerCapture={event => finishPan(event.pointerId)}
      >
        {imageElement ? (
          <Stage
            style={{width:displaySize.width,height:displaySize.height,marginInline:"auto"}}
            width={displaySize.width}
            height={displaySize.height}
            onMouseDown={(event) => {
              if (!activeClassId || tool === "pan" || tool === "select") return;
              const point = pointer(event);
              if (!point) return;
              if (tool !== "polygon" && !["Stage", "Layer"].includes(event.target.getClassName())) return;
              if (tool === "sam_point" && onSamPoints) {
                void onSamPoints([toOriginal(point)]);
                return;
              }
              if (tool !== "polygon") setDragStart(point);
              else setPolygonPoints((current) => [...current, point]);
            }}
            onMouseMove={(event) => {
              if (tool === "polygon" || tool === "sam_point" || !dragStart) return;
              const point = pointer(event);
              if (point) setDragEnd(point);
            }}
            onMouseUp={(event) => {
              if (!activeClassId || tool === "polygon" || tool === "sam_point" || !dragStart) return;
              const point = pointer(event);
              if (!point) {
                setDragStart(undefined);
                setDragEnd(undefined);
                return;
              }
              const displayBox = normalizeBBox(dragStart, point);
              const box = { x: displayBox.x / scale.x, y: displayBox.y / scale.y, width: displayBox.width / scale.x, height: displayBox.height / scale.y };
              if ((tool === "bbox" || tool === "obb") && isAutoMinMaterial) {
                const cx = box.x + box.width / 2;
                const cy = box.y + box.height / 2;
                const isClickOrSmall = Math.max(box.width, box.height) < MIN_MATERIAL_LONG_SIDE;
                const w = isClickOrSmall ? MIN_MATERIAL_LONG_SIDE : Math.max(box.width, MIN_SHAPE_SIZE);
                const h = isClickOrSmall ? MIN_MATERIAL_LONG_SIDE : Math.max(box.height, MIN_SHAPE_SIZE);
                const boxAngle = isClickOrSmall ? 0 : angle;
                if (tool === "bbox") {
                  const id = newDraftId();
                  const clamped = clampBBoxToImage({ x: cx - w / 2, y: cy - h / 2, width: w, height: h }, image.width, image.height);
                  onChange([...annotations.map(toDraft), { id, class_id: activeClassId, type: "bbox", bbox: clamped, source: "manual" }]);
                  setSelectedBboxId(id);
                  onSelectAnnotation?.(id);
                } else {
                  const id = `draft-obb-${Date.now()}-${Math.random().toString(16).slice(2)}`;
                  const clamped = clampOBBToImage({ cx, cy, width: w, height: h, angle: boxAngle }, image.width, image.height);
                  onChange([...annotations.map(toDraft), { id, class_id: activeClassId, type: "obb", obb: clamped, source: "manual" }]);
                  setSelectedObbId(id);
                  onSelectAnnotation?.(id);
                }
                setTool("select");
              } else if (box.width >= MIN_SHAPE_SIZE && box.height >= MIN_SHAPE_SIZE) {
                if (tool === "bbox") {
                  const id = newDraftId();
                  onChange([...annotations.map(toDraft), { id, class_id: activeClassId, type: "bbox", bbox: box, source: "manual" }]);
                  setSelectedBboxId(id);
                  onSelectAnnotation?.(id);
                }
                if (tool === "obb") {
                  const id = `draft-obb-${Date.now()}-${Math.random().toString(16).slice(2)}`;
                  onChange([...annotations.map(toDraft), { id, class_id: activeClassId, type: "obb", obb: clampOBBToImage({ cx: box.x + box.width / 2, cy: box.y + box.height / 2, width: box.width, height: box.height, angle }, image.width, image.height), source: "manual" }]);
                  setSelectedObbId(id);
                  onSelectAnnotation?.(id);
                }
                if (tool === "sam" && onSamBox) void onSamBox(box);
              }
              setDragStart(undefined);
              setDragEnd(undefined);
            }}
            onMouseLeave={() => {
              if (tool !== "polygon" && tool !== "sam_point") {
                setDragStart(undefined);
                setDragEnd(undefined);
              }
            }}
          >
            <Layer>
              <KonvaImage image={imageElement} width={displaySize.width} height={displaySize.height} listening={false} />
              {[...linked].map(([id,b])=>visibleInstances.has(id)&&<Rect key={"linked-"+id}
                x={b.cx*scale.x} y={b.cy*scale.y} width={b.width*scale.x} height={b.height*scale.y}
                offsetX={b.width*scale.x/2} offsetY={b.height*scale.y/2} rotation={b.angle}
                stroke="#ffda68" strokeWidth={1.6} dash={[6,4]} listening={false}/>)}
              {showRoi && regions.map(a=><Rect key={"roi-"+a.id} x={a.capsule.cx*scale.x} y={a.capsule.cy*scale.y} width={a.capsule.width*scale.x} height={a.capsule.height*scale.y} offsetX={a.capsule.width*scale.x/2} offsetY={a.capsule.height*scale.y/2} rotation={a.capsule.angle} cornerRadius={a.capsule.r*scale.x} stroke="#36c5ab" strokeWidth={1.5} dash={[8,5]} listening={false}/>)}
              {showCrop && regions.map(a=><Rect key={"crop-"+a.id} x={a.capsule.crop_box.x*scale.x} y={a.capsule.crop_box.y*scale.y} width={a.capsule.crop_box.width*scale.x} height={a.capsule.crop_box.height*scale.y} stroke="#9aa4b2" strokeWidth={1.2} dash={[6,4]} listening={false}/>)}
              <Group listening={tool!=="polygon" && tool!=="pan"}>{annotations.map((annotation) => !editable(annotation)? <AnnotationShape key={annotation.id} annotation={annotation} scale={scale} onSelect={()=>onSelectAnnotation?.(annotation.id)} /> : annotation.type === "obb" && annotation.obb ? <EditableObb key={annotation.id} annotation={annotation} stageObb={toStageObb(annotation.obb)} selected={annotation.id === effectiveSelectedAnnotationId} setNodeRef={(node) => { obbRefs.current[annotation.id] = node; }} onSelect={() => { setSelectedObbId(annotation.id); setSelectedBboxId(undefined); onSelectAnnotation?.(annotation.id); }} onPreview={updated=>setPreviewObb({id:annotation.id,obb:toImageObb(updated)})} onChange={(updated) => {replaceObb(annotation.id, updated);setPreviewObb(undefined);}} /> : annotation.type === "bbox" && annotation.bbox ? <EditableBbox key={annotation.id} annotation={annotation} scale={scale} selected={annotation.id === effectiveSelectedAnnotationId} setNodeRef={(node) => { bboxRefs.current[annotation.id] = node; }} onSelect={() => { setSelectedBboxId(annotation.id); setSelectedObbId(undefined); onSelectAnnotation?.(annotation.id); }} onChange={(updated) => replaceBbox(annotation.id, updated)} /> : annotation.polygon ? <EditablePolygon key={annotation.id} annotation={annotation} scale={scale} selected={annotation.id===effectiveSelectedAnnotationId} onSelect={()=>onSelectAnnotation?.(annotation.id)} width={image.width} height={image.height} onChange={polygon=>onChange(annotations.map(a=>a.id===annotation.id?{...toDraft(a),polygon}:toDraft(a)))}/> : <AnnotationShape key={annotation.id} annotation={annotation} scale={scale} onSelect={() => onSelectAnnotation?.(annotation.id)} />)}</Group>
              {highlightIds?.length ? annotations.map(a=>a.polygon&&highlightIds.includes(a.id)&&
                <Line key={"highlight-"+a.id} points={a.polygon.flatMap(([x,y])=>[x*scale.x,y*scale.y])}
                  closed fill="#ffda6844" stroke="#ffda68" strokeWidth={3} listening={false}/>) : null}
              {dragStart && dragEnd && tool !== "obb" && <Rect {...displayBox(normalizeBBox(dragStart, dragEnd))} stroke="#f97316" dash={[6, 4]} />}
              {draftObb && <Rect x={draftObb.x + draftObb.width / 2} y={draftObb.y + draftObb.height / 2} width={draftObb.width} height={draftObb.height} offsetX={draftObb.width / 2} offsetY={draftObb.height / 2} rotation={angle} stroke="#f97316" dash={[6, 4]} />}
              {polygonPoints.length > 0 && <Line points={polygonPoints.flat()} stroke="#f97316" strokeWidth={2} closed={false} dash={[6, 4]} />}
              <Transformer ref={transformerRef}  keepRatio={false} shiftBehavior="none" rotateEnabled={Boolean(selectedObb)} flipEnabled={false} enabledAnchors={["top-left","top-center", "top-right", "middle-left", "middle-right","bottom-left", "bottom-center","bottom-right"]} rotateAnchorOffset={28} boundBoxFunc={(previous, next) => {
                if (next.width < MIN_SHAPE_SIZE * scale.x || next.height < MIN_SHAPE_SIZE * scale.y) return previous;
                const currentSelected = annotations.find((a) => a.id === effectiveSelectedAnnotationId);
                const isMaterialBox = Boolean(currentSelected && (currentSelected.label.toLowerCase() === "surrounding_material" || currentSelected.kind === "material"));
                if (isMaterialBox) {
                  const minLong = MIN_MATERIAL_LONG_SIDE * scale.x;
                  const prevLong = Math.max(previous.width, previous.height);
                  const nextLong = Math.max(next.width, next.height);
                  if (nextLong < minLong && nextLong < prevLong) return previous;
                }
                return next;
              }} />
            </Layer>
          </Stage>
        ) : <div className="loading">正在载入图片…</div>}
      </div>
      <div className="canvas-meta">
        <span>{image.width} × {image.height}px</span>
        <span>{annotations.length} 个当前草稿</span><span>任务外几何及历史裁边框只读 · 右键拖动平移 · Ctrl+滚轮缩放 · B 选择 / N 新建当前任务 / Esc 取消 / Delete 删除</span>
        {polygonPoints.length > 0 && <span>{polygonPoints.length} 个多边形点</span>}
      </div>
    </section>
  );
}

// Konva moves the node before React sees the draft. Bound each drag position
// using the actual rotated rectangle, even when the saved position is unchanged.
function boundRectDrag(this: Konva.Node, position: { x: number; y: number }) {
  const stage = this.getStage()!;
  const bounds = this.getClientRect({ skipStroke: true, skipShadow: true });
  const anchor = this.getAbsolutePosition();
  const minX = anchor.x - bounds.x;
  const minY = anchor.y - bounds.y;
  return {
    x: clamp(position.x, minX, minX + stage.width() - bounds.width),
    y: clamp(position.y, minY, minY + stage.height() - bounds.height),
  };
}

function isMaterialAnnotation(annotation: Annotation): boolean {
  return annotation.label.toLowerCase() === "surrounding_material" || annotation.kind === "material";
}

function EditableObb({ annotation, stageObb, selected, setNodeRef, onSelect, onChange, onPreview }: { annotation: Annotation; stageObb: OBB; selected: boolean; setNodeRef: (node: Konva.Rect | null) => void; onSelect: () => void; onChange: (obb: OBB) => void; onPreview:(obb:OBB)=>void }) {
  return <Rect ref={setNodeRef} x={stageObb.cx} y={stageObb.cy} width={stageObb.width} height={stageObb.height} offsetX={stageObb.width / 2} offsetY={stageObb.height / 2} rotation={stageObb.angle} stroke={annotation.color} strokeWidth={selected ? 3 : 2} fill={selected && !isMaterialAnnotation(annotation) ? `${annotation.color}22` : "transparent"} draggable dragBoundFunc={boundRectDrag} onMouseEnter={event=>{event.target.getStage()!.container().style.cursor="move";}} onMouseLeave={event=>{event.target.getStage()!.container().style.cursor="default";}} onMouseDown={(event) => { event.cancelBubble = true; onSelect(); }} onClick={onSelect} onTap={onSelect} onDragMove={event=>onPreview({...stageObb,cx:event.target.x(),cy:event.target.y()})} onTransform={event=>{const node=event.target;onPreview({cx:node.x(),cy:node.y(),width:Math.abs(node.width()*node.scaleX()),height:Math.abs(node.height()*node.scaleY()),angle:node.rotation()});}} onDragEnd={(event) => onChange({ ...stageObb, cx: event.target.x(), cy: event.target.y() })} onTransformEnd={(event) => { const node = event.target; const scaleX = node.scaleX(); const scaleY = node.scaleY(); node.scaleX(1); node.scaleY(1); onChange({ cx: node.x(), cy: node.y(), width: Math.abs(node.width() * scaleX), height: Math.abs(node.height() * scaleY), angle: node.rotation() }); }} />;
}

function EditableBbox({ annotation, scale, selected, setNodeRef, onSelect, onChange }: { annotation: Annotation; scale: { x: number; y: number }; selected: boolean; setNodeRef: (node: Konva.Rect | null) => void; onSelect: () => void; onChange: (bbox: BBox) => void }) {
  const bbox = annotation.bbox;
  if (!bbox) return null;
  const stageBox = { x: bbox.x * scale.x, y: bbox.y * scale.y, width: bbox.width * scale.x, height: bbox.height * scale.y };
  return <Rect ref={setNodeRef} {...stageBox} stroke={annotation.color} strokeWidth={selected ? 3 : 2} fill={selected && !isMaterialAnnotation(annotation) ? `${annotation.color}22` : "transparent"} draggable dragBoundFunc={boundRectDrag} onMouseEnter={event=>{event.target.getStage()!.container().style.cursor="move";}} onMouseLeave={event=>{event.target.getStage()!.container().style.cursor="default";}} onMouseDown={(event) => { event.cancelBubble = true; onSelect(); }} onClick={onSelect} onTap={onSelect} onDragEnd={(event) => onChange({ ...stageBox, x: event.target.x(), y: event.target.y() })} onTransformEnd={(event) => { const node = event.target; const scaleX = node.scaleX(); const scaleY = node.scaleY(); node.scaleX(1); node.scaleY(1); onChange({ x: node.x(), y: node.y(), width: Math.abs(node.width() * scaleX), height: Math.abs(node.height() * scaleY) }); }} />;
}

function displayBox(box: BBox) {
  return { x: box.x, y: box.y, width: box.width, height: box.height };
}

function toDraft(annotation: Annotation): AnnotationDraft {
  return { id: annotation.id, class_id: annotation.class_id, type: annotation.type, bbox: annotation.bbox ?? undefined, polygon: annotation.polygon ?? undefined, obb: annotation.obb ?? undefined, source: annotation.source, instance_id:annotation.instance_id,kind:annotation.kind,occluded:annotation.occluded,ignore:annotation.ignore,visible_fraction:annotation.visible_fraction,attributes:annotation.attributes };
}

function AnnotationShape({ annotation, scale, onSelect }: { annotation: Annotation; scale: { x: number; y: number }; onSelect: () => void }) {
  if(annotation.obb){const b=annotation.obb;return <Rect x={b.cx*scale.x} y={b.cy*scale.y} width={b.width*scale.x} height={b.height*scale.y} offsetX={b.width*scale.x/2} offsetY={b.height*scale.y/2} rotation={b.angle} stroke={annotation.color} strokeWidth={1} dash={[4,3]} opacity={.5} onClick={onSelect}/>;}
  if (annotation.type === "bbox" && annotation.bbox) {
    return <Rect x={annotation.bbox.x * scale.x} y={annotation.bbox.y * scale.y} width={annotation.bbox.width * scale.x} height={annotation.bbox.height * scale.y} stroke={annotation.color} strokeWidth={2} />;
  }
  if (annotation.polygon) {
    return <Line points={annotation.polygon.flatMap(([x, y]) => [x * scale.x, y * scale.y])} closed stroke={annotation.color} fill={isMaterialAnnotation(annotation) ? "transparent" : `${annotation.color}33`} strokeWidth={2} onMouseDown={(event) => { event.cancelBubble = true; onSelect(); }} onClick={onSelect} onTap={onSelect} />;
  }
  return null;
}

function newDraftId(): string { return `draft-${Date.now()}-${Math.random().toString(16).slice(2)}`; }

function EditablePolygon({annotation,scale,selected,onSelect,onChange,width,height}:{annotation:Annotation;scale:{x:number;y:number};selected:boolean;onSelect:()=>void;onChange:(p:[number,number][])=>void;width:number;height:number}) {
 const points=annotation.polygon!;
 return <><Line points={points.flatMap(([x,y])=>[x*scale.x,y*scale.y])} closed stroke={annotation.color} fill={isMaterialAnnotation(annotation) ? "transparent" : `${annotation.color}22`} strokeWidth={selected?3:2} draggable={selected} onMouseEnter={event=>{event.target.getStage()!.container().style.cursor="move";}} onMouseLeave={event=>{event.target.getStage()!.container().style.cursor="default";}} onMouseDown={event=>{event.cancelBubble=true;onSelect();}} onDragEnd={event=>{const dx=event.target.x()/scale.x,dy=event.target.y()/scale.y;event.target.position({x:0,y:0});const safeX=clamp(dx,-Math.min(...points.map(p=>p[0])),width-Math.max(...points.map(p=>p[0])));const safeY=clamp(dy,-Math.min(...points.map(p=>p[1])),height-Math.max(...points.map(p=>p[1])));onChange(points.map(([x,y])=>[x+safeX,y+safeY]));}}/>
 {selected&&points.map(([x,y],index)=><Circle key={index} x={x*scale.x} y={y*scale.y} radius={5} hitStrokeWidth={12} fill="white" stroke={annotation.color} draggable onMouseDown={e=>{e.cancelBubble=true;}} onDragStart={e=>{e.cancelBubble=true;}} onDragEnd={e=>{const next:[number,number]=[clamp(e.target.x()/scale.x,0,width),clamp(e.target.y()/scale.y,0,height)];onChange(points.map((p,i)=>i===index?next:p));}} onDblClick={e=>{e.cancelBubble=true;if(points.length>3)onChange(points.filter((_,i)=>i!==index));}}/>)}
 {selected&&points.map((p,index)=>{const q=points[(index+1)%points.length];const mid:[number,number]=[(p[0]+q[0])/2,(p[1]+q[1])/2];return <Circle key={"mid-"+index} x={mid[0]*scale.x} y={mid[1]*scale.y} radius={4} hitStrokeWidth={10} fill={annotation.color} opacity={.7} onMouseDown={e=>{e.cancelBubble=true;}} onClick={e=>{e.cancelBubble=true;onChange([...points.slice(0,index+1),mid,...points.slice(index+1)]);}}/>;})}</>;
}
