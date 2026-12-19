import {useEffect,useRef,useState} from 'react';
import {api,apiUrl} from './api/client';
import type {Annotation,ClassLabel,Dataset,ImageItem,LabelState,Protocol,Review,SplitName,TaskType} from './types';
import {SamCanvas} from './annotation/SamCanvas';
import {AnnotationCanvas,type AnnotationDraft} from './annotation/AnnotationCanvas';
import {InstanceList,editable,isLegacyClip,linkBlockReason,recoveryPending} from './annotation/InstanceList';
import {clampBBoxToImage,clampOBBToImage,MIN_MATERIAL_LONG_SIDE} from './utils/geometry';
import {foreignRegions} from './utils/regions';

const protocols:Record<Protocol,string>={claw_capsule_v2:'抓爪胶囊精标',coarse:'原始粗标'};
const stateLabels:Record<LabelState,string>={unreadable:'不可判读',pending_foreign:'待异物复核',negative:'无异物',pending_capsule:'待胶囊精标',capsule_ready:'胶囊精标完成'};
const deriveLabelState=(r?:Review,status?:string):LabelState=>{
 if(r?.unreadable)return 'unreadable';
 if(r?.label_state&&r.label_state in stateLabels)return r.label_state;
 if(status&&status in stateLabels)return status as LabelState;
 if(!r?.foreign_reviewed)return 'pending_foreign';
 if(r?.negative)return 'negative';
 if(r?.roi_reviewed)return 'capsule_ready';
 return 'pending_capsule';
};
const applyLabelState=(r:Review,state:LabelState):Review=>({
 ...r,
 label_state:state,
 unreadable:state==='unreadable',
 ...(state==='unreadable'?{segmentation_reviewed:false}:{}),
 foreign_reviewed:state!=='pending_foreign'&&state!=='unreadable',
 negative:state==='negative',
 roi_reviewed:state==='capsule_ready',
});
const PAGE_SIZE=24;
const explicitRebuild=(previous:AnnotationDraft,next:AnnotationDraft,task:TaskType)=>task==='obb'&&isLegacyClip(previous)&&next.type==='obb'&&next.attributes?.reconstructed_from==='clipped_obb'&&JSON.stringify(next.attributes?.original_polygon)===JSON.stringify(previous.polygon);
const splits:SplitName[]=['train','val','test','unassigned'];
const splitLabel=(s:string)=>({train:'训练',val:'验证',test:'测试',unassigned:'未分配'}[s]??s);
const draft=(a:Annotation):AnnotationDraft=>({...a,bbox:a.bbox??undefined,polygon:a.polygon??undefined,obb:a.obb??undefined});
const clone=<T,>(v:T):T=>JSON.parse(JSON.stringify(v));
// The API replaces temporary draft IDs on the first save. The shared instance ID must survive it.
const instanceForLink=(a:AnnotationDraft)=>a.instance_id||(a.id&&!a.id.startsWith('draft-')?a.id:crypto.randomUUID());
type ReviewFlags=Pick<Review,'unreadable'|'label_state'|'foreign_reviewed'|'negative'|'roi_reviewed'|'segmentation_reviewed'>;
type EditSnapshot={drafts:AnnotationDraft[];reviewFlags:ReviewFlags};
const reviewFlags=(r:Review):ReviewFlags=>({unreadable:r.unreadable,label_state:r.label_state,foreign_reviewed:r.foreign_reviewed,negative:r.negative,roi_reviewed:r.roi_reviewed,segmentation_reviewed:r.segmentation_reviewed});
const emptyReview:Review={label_state:'pending_foreign',foreign_reviewed:false,negative:false,roi_reviewed:false,segmentation_reviewed:false,note:'',reviewer:''};

type VisitClock={seconds:number;started:number|null};
const elapsed=(clock:VisitClock)=>clock.seconds+(clock.started===null?0:(performance.now()-clock.started)/1000);
function ElapsedTime({clock}:{clock:VisitClock}){
 const [,tick]=useState(0);
 useEffect(()=>{const timer=window.setInterval(()=>tick(n=>n+1),1000);return()=>window.clearInterval(timer);},[]);
 return <span>累计耗时 {Math.floor(elapsed(clock))} 秒</span>;
}

export default function App(){
 const [datasets,setDatasets]=useState<Dataset[]>([]),[dataset,setDataset]=useState<Dataset>(),[showLegacy,setShowLegacy]=useState(false);
 const [datasetTypeFilter,setDatasetTypeFilter]=useState<''|'obb'|'segment'>('');
 const [classes,setClasses]=useState<ClassLabel[]>([]),[images,setImages]=useState<ImageItem[]>([]),[image,setImage]=useState<ImageItem>();
 const [samMode,setSamMode]=useState(false),[samPending,setSamPending]=useState(false);
 const [drafts,setDrafts]=useState<AnnotationDraft[]>([]),[review,setReview]=useState<Review>(emptyReview),[activeClass,setActiveClass]=useState(''),[selected,setSelected]=useState<string|null>(null);
 const [maskSelection,setMaskSelection]=useState<{imageId:string;id:string}>();
 const [baseline,setBaseline]=useState(''),[busy,setBusy]=useState(false),[message,setMessage]=useState(''),[error,setError]=useState(false);
 const [search,setSearch]=useState(''),[split,setSplit]=useState(''),[status,setStatus]=useState(''),[classFilter,setClassFilter]=useState(''),[imageClassFilter,setImageClassFilter]=useState('');
 const [railCollapsed,setRailCollapsed]=useState(false),[propertiesCollapsed,setPropertiesCollapsed]=useState(false);
 const [showRoi,setShowRoi]=useState(true),[showCrop,setShowCrop]=useState(false),[hidden,setHidden]=useState<string[]>([]);
 const [linkIds,setLinkIds]=useState<string[]|null>(null);
 const [autoNext,setAutoNext]=useState(()=>{try{return localStorage.getItem('label.autoNextAfterSave')==='1';}catch{return false;}});
 const toggleAutoNext=(checked:boolean)=>{setAutoNext(checked);try{localStorage.setItem('label.autoNextAfterSave',checked?'1':'0');}catch{}};
 const [newName,setNewName]=useState(''),[task,setTask]=useState<TaskType>('obb'),[protocol,setProtocol]=useState<Protocol>('claw_capsule_v2'),[format,setFormat]=useState('yolo'),[dialog,setDialog]=useState<'create'|'import'|'upload'|null>(null);
 const [secondReviewer,setSecondReviewer]=useState('');
 const [page,setPage]=useState(0),[railPage,setRailPage]=useState(0),[sampleIds,setSampleIds]=useState<string[]|null>(null),[exportScope,setExportScope]=useState('foreign'),[exportFormat,setExportFormat]=useState('yolo'),[classMode,setClassMode]=useState('detailed'),[showExport,setShowExport]=useState(false),[distribution,setDistribution]=useState<{class_id:string;count:number;image_count?:number}[]>([]);
 const [exportDirectory,setExportDirectory]=useState('');
 const [exporting,setExporting]=useState(false);
 const [exportedPath,setExportedPath]=useState('');
 const [exportError,setExportError]=useState('');
 const [deleteTarget,setDeleteTarget]=useState<Dataset>();
 const [deleteName,setDeleteName]=useState('');
 const [deleting,setDeleting]=useState(false);
 const [deleteError,setDeleteError]=useState('');
 const [descriptionEdit,setDescriptionEdit]=useState<{target:Dataset;text:string;error:string}>();
 const [className,setClassName]=useState(''),[color,setColor]=useState('#e2ae5a'),[kind,setKind]=useState<'foreign'|'material'|'ignore'>('material'),[linkInstance,setLinkInstance]=useState('');
 const [classEdit,setClassEdit]=useState<ClassLabel>();
 const [classEditError,setClassEditError]=useState('');
 const [report,setReport]=useState<unknown>(),[path,setPath]=useState(''),[uploadSplit,setUploadSplit]=useState<SplitName>('unassigned');
 const undo=useRef<EditSnapshot[]>([]),redo=useRef<EditSnapshot[]>([]);
 const clock=useRef<VisitClock>({seconds:0,started:null});
 useEffect(()=>{
  if(!image||busy)return;
  const visit=clock.current;
  const pause=()=>{visit.seconds=elapsed(visit);visit.started=null;};
  const sync=()=>{if(document.hidden)pause();else if(visit.started===null)visit.started=performance.now();};
  sync();document.addEventListener('visibilitychange',sync);
  return()=>{pause();document.removeEventListener('visibilitychange',sync);};
 },[image?.id,busy]);
 const dirty=!!image&&(samPending||JSON.stringify({drafts,review})!==baseline);
 const announce=(text:string,isError=false)=>{setMessage(text);setError(isError);};
 async function run(action:()=>Promise<void>){setBusy(true);try{await action();}catch(e){announce(e instanceof Error?e.message:String(e),true);}finally{setBusy(false);}}
 async function refresh(){setDatasets(await api.listDatasets());}
 async function saveDescription(){
  if(!descriptionEdit||busy)return;
  const {target,text}=descriptionEdit;
  setBusy(true);
  try{
   const saved=await api.updateDataset(target.id,{description:text.trim()||null});
   // The patch response does not include the list's computed annotation counts.
   setDatasets(current=>current.map(d=>d.id===target.id?{...d,description:saved.description}:d));
   setDescriptionEdit(undefined);
   announce(`「${target.name}」的描述已保存`);
  }catch(e){
   setDescriptionEdit({...descriptionEdit,error:e instanceof Error?e.message:String(e)});
  }finally{setBusy(false);}
 }
 async function saveClassEdit(){
  if(!dataset||!classEdit||busy||!classEdit.name.trim())return;
  setBusy(true);setClassEditError('');
  try{
   const saved=await api.updateClass(dataset.id,classEdit.id,classEdit.name.trim(),classEdit.color);
   setClasses(current=>current.map(item=>item.id===saved.id?saved:item));
   setClassEdit(undefined);
   announce(`类别「${saved.name}」已更新`);
  }catch(e){setClassEditError(e instanceof Error?e.message:String(e));}
  finally{setBusy(false);}
 }
 function requestDatasetDeletion(target:Dataset){
  setDeleteTarget(target);setDeleteName('');setDeleteError('');
 }
 async function confirmDatasetDeletion(){
  if(!deleteTarget||deleting||deleteName!==deleteTarget.name)return;
  const target=deleteTarget;
  setDeleting(true);setDeleteError('');
  try{
   await api.deleteDataset(target.id,deleteName);
   setDatasets(current=>current.filter(item=>item.id!==target.id));
   setDataset(current=>current?.id===target.id?undefined:current);
   setDeleteTarget(undefined);
   announce(`已删除数据集「${target.name}」`);
  }catch(e){setDeleteError(e instanceof Error?e.message:String(e));}
  finally{setDeleting(false);}
 }
 async function saveExport(){
  if(!dataset||exporting||!exportDirectory.trim())return;
  setExporting(true);setExportedPath('');setExportError('');
  try{
   const result=await api.exportToLocal(dataset.id,{
    directory:exportDirectory.trim(),
    scope:exportScope,
    format:exportScope==='segment'?exportFormat:'yolo',
    class_mode:exportScope==='archive'?'detailed':classMode,
   });
   setExportedPath(result.path);
  }catch(e){setExportError(e instanceof Error?e.message:String(e));}
  finally{setExporting(false);}
 }
 useEffect(()=>{void run(refresh);},[]);
 useEffect(()=>{const handler=(e:BeforeUnloadEvent)=>{if(dirty){e.preventDefault();e.returnValue='';}};window.addEventListener('beforeunload',handler);return()=>window.removeEventListener('beforeunload',handler);},[dirty]);
 function canLeave(){return !dirty||window.confirm('当前图片有未保存修改，确认放弃这些修改？');}
 async function refreshDistribution(id:string){
  const report=await api.quality(id) as {class_distribution?:typeof distribution};
  setDistribution(report.class_distribution??[]);
 }
 async function openDataset(d:Dataset){if(!canLeave())return;await run(async()=>{const [c,i]=await Promise.all([api.listClasses(d.id),api.listImages(d.id)]);setDataset(d);setSamMode(false);setSamPending(false);setExportScope(d.task_type==='segment'?'segment':'foreign');setExportFormat('yolo');setClassMode('detailed');setClasses(c);setImages(i);setActiveClass(c[0]?.id??'');setImage(undefined);setReport(undefined);setSearch('');setSplit('');setStatus('');setClassFilter('');setImageClassFilter('');setSampleIds(null);setPage(0);setRailPage(0);await refreshDistribution(d.id);});}
 const hasImageClasses=images.every(i=>Array.isArray(i.class_ids));
 function imageClassNames(i:ImageItem){
  return classes.filter(c=>i.class_ids?.includes(c.id)).map(c=>c.name).join('、');
 }
 const filterImages=(list:ImageItem[])=>list.filter(i=>(!sampleIds||sampleIds.includes(i.id))&&(!search||i.file_name.toLowerCase().includes(search.toLowerCase())||i.source_group_id?.includes(search))&&(!split||i.split===split)&&(!status||(status==='segment'?!!i.review?.segmentation_reviewed:deriveLabelState(i.review,i.status)===status))&&(!hasImageClasses||!imageClassFilter||(i.class_ids??[]).includes(imageClassFilter)));
 const filtered=filterImages(images);
 async function loadImageState(datasetId:string,target:ImageItem,filteredList:ImageItem[]){
  const [annotations,live]=await Promise.all([api.annotations(datasetId,target.id),api.review(datasetId,target.id)]);
  const a=annotations.map(draft);const r=applyLabelState({...emptyReview,...live.review},deriveLabelState(live.review,target.status));
  const index=filteredList.findIndex(item=>item.id===target.id);
  if(index>=0){setRailPage(Math.floor(index/PAGE_SIZE));setPage(Math.floor(index/PAGE_SIZE));}
  clock.current={seconds:r.annotation_seconds??0,started:null};
  setSamPending(false);setImage({...target,version:live.version,review:r,rois:live.rois});setDrafts(a);setReview(r);setBaseline(JSON.stringify({drafts:a,review:r}));
  const editableForeign=a.filter(d=>d.kind==='foreign'&&!d.ignore&&dataset&&editable(d,dataset.task_type));
  setSelected(samMode&&editableForeign.length===1?editableForeign[0].id??null:null);setMaskSelection(undefined);setHidden([]);setLinkInstance('');setLinkIds(null);undo.current=[];redo.current=[];
 }
 async function persistTime(){
  if(!image||!dataset)return;
  const seconds=elapsed(clock.current);
  if(seconds<=(image.review.annotation_seconds??0))return;
  const saved=await api.saveTime(dataset.id,image.id,image.version,seconds);
  const updated={...image,version:saved.version,review:saved.review};
  setImage(updated);setImages(list=>list.map(i=>i.id===image.id?updated:i));
 }
 async function leaveImage(action:()=>Promise<void>){
  if(busy||!canLeave())return;
  await run(async()=>{await persistTime();await action();});
 }
 async function openImage(i:ImageItem){
  if(dataset)await leaveImage(()=>loadImageState(dataset.id,i,filtered));
 }
 function goHome(){void leaveImage(async()=>{setDataset(undefined);setImage(undefined);await refresh();});}
 function change(next:AnnotationDraft[]){
  setLinkIds(null);
  undo.current.push({drafts:clone(drafts),reviewFlags:reviewFlags(review)});redo.current=[];const ids=new Set(drafts.map(a=>a.id));
  let resolved=next.map(a=>{
   if(!ids.has(a.id)&&!a.attributes?.sam3_guide_id)return {...a,id:a.id??crypto.randomUUID(),kind};
   const old=drafts.find(t=>t.id===a.id);
   if(a.type==='polygon'&&dataset?.task_type==='segment'&&a.polygon&&old?.polygon!==a.polygon&&JSON.stringify(a.polygon)!==JSON.stringify(old?.polygon)&&a.obb===old?.obb)
     return {...a,obb:undefined};
   return a;
  });
  if(linkInstance){
   // The existing "补画" shortcut only targets the next new polygon.
   const parts=resolved.filter(a=>ids.has(a.id)&&(a.instance_id||a.id)===linkInstance);
   const added=resolved.find(a=>!ids.has(a.id));
   if(added&&!added.attributes?.sam3_guide_id&&!linkBlockReason(parts,lockedInstances)&&
      !linkBlockReason([added],lockedInstances,parts[0])){
    const instance=instanceForLink(parts[0]);
    resolved=resolved.map(a=>a===added||parts.includes(a)?{...a,instance_id:instance,occluded:true}:a);
   }else if(added)announce('补画条件已改变，新增轮廓已独立保留。可在右侧重新关联。');
   setLinkInstance('');
  }
  setDrafts(resolved);const foreignChanged=JSON.stringify(drafts.filter(a=>a.kind==='foreign'))!==JSON.stringify(resolved.filter(a=>a.kind==='foreign'));if(foreignChanged)setReview(r=>({...applyLabelState(r,'pending_foreign'),segmentation_reviewed:false}));else setReview(r=>({...applyLabelState(r,deriveLabelState(r)==='capsule_ready'?'pending_capsule':deriveLabelState(r)),segmentation_reviewed:false}));}
 function undoChange(){const previous=undo.current.pop();if(!previous)return;setLinkIds(null);setLinkInstance('');redo.current.push({drafts:clone(drafts),reviewFlags:reviewFlags(review)});setDrafts(previous.drafts);setReview(r=>({...r,...previous.reviewFlags}));}
 function redoChange(){const next=redo.current.pop();if(!next)return;setLinkIds(null);setLinkInstance('');undo.current.push({drafts:clone(drafts),reviewFlags:reviewFlags(review)});setDrafts(next.drafts);setReview(r=>({...r,...next.reviewFlags}));}
 async function save(nextReview=review){
  if(!dataset||!image||sampleIds||busy)return;
  if(linkIds?.length){announce('请先点击「关联为同一实例」或取消关联选择，再保存。',true);return;}
  if(samPending){announce('请先按 Enter 确认分割轮廓或按 Esc 取消预览，再保存。',true);return;}
  const nextCandidate=autoNext&&currentIndex>=0?filtered[currentIndex+1]:undefined;
  await run(async()=>{
   const submitted={...nextReview,annotation_seconds:elapsed(clock.current)};
   const a=await api.save(dataset.id,image.id,drafts,image.version,submitted);
   setLinkIds(null);setLinkInstance('');
   const next=a.map(draft);
   const updated={...image,version:image.version+1,status:deriveLabelState(submitted),review:submitted};
   setImage(updated);setReview(submitted);setDrafts(next);setBaseline(JSON.stringify({drafts:next,review:submitted}));
   const all=await api.listImages(dataset.id);
   setImages(all);
   await refresh();
   if(nextCandidate){
    const target=all.find(i=>i.id===nextCandidate.id)??nextCandidate;
    await loadImageState(dataset.id,target,filterImages(all));
    announce('标注与复核状态已保存，已自动切换至下一张');
   }else{
    const updated=all.find(i=>i.id===image.id)!;
    const r={...emptyReview,...updated.review};
    setImage(updated);setDrafts(next);setReview(r);setBaseline(JSON.stringify({drafts:next,review:r}));
    announce(autoNext?'标注与复核状态已保存（已是当前队列最后一张）':'标注与复核状态已保存');
   }
   await refreshDistribution(dataset.id);
  });
 }
 useEffect(()=>{setPage(0);setRailPage(0);},[search,split,status,imageClassFilter,sampleIds]);
 useEffect(()=>{const last=Math.max(0,Math.ceil(filtered.length/PAGE_SIZE)-1);setPage(p=>Math.min(p,last));setRailPage(p=>Math.min(p,last));},[filtered.length]);
 useEffect(()=>{if(!linkInstance)setKind(classes.find(c=>c.id===activeClass)?.default_kind??'material');},[activeClass,classes]);
 const currentIndex=filtered.findIndex(i=>i.id===image?.id);
 const blind=image?.review?.blind_mode===true;
 const shown=blind?drafts.filter(a=>a.source!=='auto'):drafts;
 // Keep the source box in the save payload, but show its linked contour once traced.
 const traced=new Set(shown.filter(a=>a.type==='polygon').map(a=>a.instance_id).filter(Boolean));
 const reviewDrafts=dataset?.task_type==='segment'?shown.filter(a=>!(a.attributes?.sam3_guide===true&&traced.has(a.instance_id))):shown;
 const lockedInstances=new Set(drafts.flatMap(a=>a.instance_id&&(!editable(a,'segment')||(blind&&a.source==='auto'))?[a.instance_id]:[]));
 function linkContours(ids:string[]){
  const primary=drafts.find(a=>a.id===ids[0]);
  if(!primary||busy||samPending||sampleIds||dataset?.task_type!=='segment')return;
  const instance=instanceForLink(primary);
  change(drafts.map(a=>ids.includes(a.id!)?{...a,instance_id:instance,occluded:true}:a));
  setHidden(current=>current.filter(id=>!ids.includes(id)));
  setSelected(primary.id!);
  announce(`已将 ${ids.length} 个轮廓关联为同一实例，并标记遮挡。按 Ctrl+S 保存。`);
 }
 function unlinkContours(parts:AnnotationDraft[]){
  if(busy||samPending||sampleIds||dataset?.task_type!=='segment')return;
  const primary=parts.find(a=>a.id===a.instance_id)??parts[0];
  change(drafts.map(a=>parts.includes(a)&&a!==primary?{...a,instance_id:crypto.randomUUID()}:a));
  setLinkInstance('');setSelected(primary.id!);
  announce(`已拆分为 ${parts.length} 个独立实例，保留各自轮廓和遮挡标记。按 Ctrl+S 保存。`);
 }
 const allowSam=!!dataset&&(dataset.task_type==='segment'||dataset.task_type==='obb')&&!sampleIds;
 const useSam=allowSam&&samMode;
 function startSmart(){
   if(samPending&&!window.confirm('放弃未确认的分割预览并返回常规画布？'))return;
   setSamPending(false);setSamMode(!useSam);
   if(!useSam&&!selected){
     const rods=visibleDrafts.filter(d=>d.kind==='foreign'&&dataset&&(editable(d,dataset.task_type)||d.attributes?.sam3_guide===true)&&!d.ignore);
     if(rods.length===1)setSelected(rods[0].id??null);
   }
 }
 function commitMask(item:AnnotationDraft){
   const exists=drafts.some(a=>a.id===item.id);
   change(exists?drafts.map(a=>a.id===item.id?item:a):[...drafts,item]);
   if(!exists)setLinkInstance('');
   setSelected(!exists&&item.kind==='material'?null:item.id??null);
 }
 const selectedDraft=reviewDrafts.find(d=>d.id===selected);
 const selectedParts=selectedDraft?(dataset?.task_type==='segment'&&selectedDraft.instance_id?reviewDrafts.filter(a=>a.instance_id===selectedDraft.instance_id):[selectedDraft]):[];
 const appendBlocked=linkBlockReason(selectedParts,lockedInstances);
 const selectedEditable=!!selectedDraft&&!!dataset&&editable(selectedDraft,dataset.task_type);
 const selectedPropertiesEditable=selectedEditable||!!selectedDraft&&!!dataset&&dataset.task_type==='obb'&&isLegacyClip(selectedDraft);
 const visibleDrafts=reviewDrafts.filter(d=>linkIds?.includes(d.id!)||((dataset?.task_type!=='obb'||d.type==='obb'||isLegacyClip(d))&&!hidden.includes(d.id??'')&&(!classFilter||d.class_id===classFilter)));
 const annotated:Annotation[]=visibleDrafts.map(a=>({...a,id:a.id??'',bbox:a.bbox??null,polygon:a.polygon??null,obb:a.obb??null,label:classes.find(c=>c.id===a.class_id)?.name??'',color:a.ignore?'#8993a1':classes.find(c=>c.id===a.class_id)?.color??'#e2ae5a'}));
 const patchSelected=(patch:Partial<AnnotationDraft>)=>{
  if(!selectedPropertiesEditable||!selectedDraft)return;
  const updated={...selectedDraft,...patch};
  change(drafts.map(a=>{
   if(a.id===selected)return updated;
   // Only editable contours share these fields. The server updates the read-only guide.
   if((patch.class_id||patch.kind||patch.occluded!==undefined)&&dataset?.task_type==='segment'&&selectedDraft.instance_id&&
      a.instance_id===selectedDraft.instance_id&&editable(a,dataset.task_type)){
    return {...a,class_id:updated.class_id,kind:updated.kind,...(patch.occluded!==undefined?{occluded:patch.occluded}:{})};
   }
   return a;
  }));
 };
 const enforceMinMaterialSize=(draftItem:AnnotationDraft,nextClassId:string,nextKind:AnnotationDraft['kind']):Partial<AnnotationDraft>=>{
  const nextClass=classes.find(c=>c.id===nextClassId);
  const isMat=nextClass?.name.toLowerCase()==='surrounding_material'||(dataset?.protocol==='claw_capsule_v2'&&nextKind==='material');
  if(!isMat||!image)return {};
  const patch:Partial<AnnotationDraft>={};
  if(draftItem.obb&&Math.max(draftItem.obb.width,draftItem.obb.height)<MIN_MATERIAL_LONG_SIDE){
   const o=draftItem.obb;
   patch.obb=clampOBBToImage(o.width>=o.height?{...o,width:MIN_MATERIAL_LONG_SIDE}:{...o,height:MIN_MATERIAL_LONG_SIDE},image.width,image.height);
  }
  if(draftItem.bbox&&Math.max(draftItem.bbox.width,draftItem.bbox.height)<MIN_MATERIAL_LONG_SIDE){
   const b=draftItem.bbox;
   patch.bbox=clampBBoxToImage(b.width>=b.height?{...b,width:MIN_MATERIAL_LONG_SIDE}:{...b,height:MIN_MATERIAL_LONG_SIDE},image.width,image.height);
  }
  return patch;
 };
 useEffect(()=>{
  const handler=(e:KeyboardEvent)=>{
   if(!image)return;
   if(samPending){if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();announce('先按 Enter 确认轮廓，再按 Ctrl+S 保存。',true);}return;}
   const target=e.target as HTMLElement;
   const form=['INPUT','TEXTAREA','SELECT'].includes(target?.tagName);
   const key=e.key.toLowerCase();
   if(key==='escape'&&linkIds){setLinkIds(null);return;}
   if(!form&&!e.repeat&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&key==='u'){
    e.preventDefault();void save(applyLabelState(review,'unreadable'));
   }else if((e.ctrlKey||e.metaKey)&&key==='s'){
    e.preventDefault();if(!busy)void save();
   }else if(!form&&(e.ctrlKey||e.metaKey)&&key==='z'){
    e.preventDefault();e.shiftKey?redoChange():undoChange();
   }else if(!form&&(e.key==='ArrowRight'||e.key==='ArrowLeft')){
    const next=filtered[currentIndex+(e.key==='ArrowRight'?1:-1)];
    if(next&&!busy)void openImage(next);
   }else if(key==='d'||key==='f'){
    if(form||e.ctrlKey||e.altKey||e.metaKey||busy||currentIndex<0||dialog||classEdit||deleteTarget||showExport||report!==undefined)return;
    if(target instanceof Element&&target.closest('[contenteditable]')?.matches('[contenteditable=""],[contenteditable="true" i],[contenteditable="plaintext-only" i]'))return;
    const next=filtered[currentIndex+(key==='f'?1:-1)];
    if(!next)return;
    e.preventDefault();void openImage(next);
   }
  };
  window.addEventListener('keydown',handler);
  return()=>window.removeEventListener('keydown',handler);
 });

 const isCurrentDataset=(d:Dataset)=>d.id.startsWith('chs_v3_')||d.id.startsWith('autumn_2025_')||d.task_type==='segment';
 const hasV3=datasets.some(d=>d.id.startsWith('chs_v3_'));
 const visibleDatasets=datasets.filter(d=>
  (!hasV3||showLegacy||isCurrentDataset(d))&&(!datasetTypeFilter||d.task_type===datasetTypeFilter));
 const hiddenLegacyCount=hasV3?datasets.filter(d=>!isCurrentDataset(d)).length:0;
 return <div className="app-shell"><header className="app-header"><button className="brand" onClick={goHome}><span className="brand-mark">煤</span><span><strong>煤流精标工作台</strong><small>察哈素选煤厂 · 数据与邻域实例标注</small></span></button><nav><button className={!image?'active':''} onClick={goHome}>数据集管理</button><span className="local-status"><i/>本机工作区</span></nav></header>
 {message&&<div role="status" className={`notice ${error?'error':''}`}><span>{message}</span><button onClick={()=>setMessage('')}>×</button></div>}
 {!dataset?<main className="content"><div className="page-heading"><div><p className="eyebrow">DATASETS</p><h1>数据集管理</h1><p>基于抓爪胶囊 ROI 的标注工作流：待异物复核 / 无异物 / 待胶囊精标 / 胶囊精标完成 / 不可判读。</p></div><div className="actions">
 <label className="protocol-select"><span>任务类型</span><select aria-label="数据集类型筛选" value={datasetTypeFilter} onChange={e=>{
  const value=e.currentTarget.value;
  setDatasetTypeFilter(value==='obb'||value==='segment'?value:'');
 }}><option value="">全部</option><option value="obb">OBB</option><option value="segment">SEGMENT</option></select></label>
 {hiddenLegacyCount>0&&<button disabled={busy} onClick={()=>setShowLegacy(v=>!v)}>{showLegacy?'隐藏旧数据集':`显示旧数据集 (${hiddenLegacyCount})`}</button>}<button disabled={busy} onClick={()=>{setNewName('');setDialog('import');}}>导入数据集</button><button className="primary" disabled={busy} onClick={()=>{setNewName('');setDialog('create');}}>＋ 新建数据集</button></div></div><div className="stats"><div><strong>{visibleDatasets.length}</strong><span>数据集</span></div><div><strong>{visibleDatasets.reduce((n,d)=>n+d.image_count,0).toLocaleString()}</strong><span>数据集图片成员数</span></div><div><strong>OBB / Polygon</strong><span>旋转框与实例轮廓</span></div></div><div className="dataset-grid">{visibleDatasets.map(d=>{const sc=d.state_counts??{};const ready=(sc.capsule_ready??0)+(sc.negative??0);return <article key={d.id} className="dataset-card"><div className="card-top"><span className="badge">{d.task_type.toUpperCase()}</span><span className="protocol">{protocols[d.protocol]??d.protocol}</span></div><h2>{d.name}</h2><p>{d.description||'暂无描述'}</p><div className="card-metrics"><span><b>{d.image_count.toLocaleString()}</b> 张图片</span><span><b>{d.class_count}</b> 类</span></div><div className="state-counts"><span className="state-chip ok">精标 {sc.capsule_ready??0}</span><span className="state-chip ok">阴性 {sc.negative??0}</span><span className="state-chip">不可判读 {sc.unreadable??0}</span><span className="state-chip warn">待胶囊 {sc.pending_capsule??0}</span><span className="state-chip">待异物 {sc.pending_foreign??0}</span></div><div className="progress-track"><i style={{width:`${d.image_count?ready/d.image_count*100:0}%`}}/></div><small>训练可用 {ready} / {d.image_count} 张（胶囊完成 + 阴性）</small>
 <div className="actions">
  <button disabled={busy} onClick={()=>setDescriptionEdit({target:d,text:d.description??'',error:''})}>编辑描述</button>
  <button className="primary" disabled={busy} onClick={()=>void openDataset(d)}>打开数据集 →</button>
 </div>
 </article>;})}</div>{!busy&&!visibleDatasets.length&&<div className="empty">{datasets.length?'没有符合当前筛选条件的数据集。':'当前还没有数据集。可导入已有数据，或运行项目的数据整理脚本。'}</div>}</main>:
 !image?<main className="content"><div className="page-heading"><div><p className="eyebrow">{protocols[dataset.protocol]}</p><h1>{dataset.name}</h1><p>{images.length} 张图片 · 胶囊精标完成 {images.filter(i=>deriveLabelState(i.review,i.status)==='capsule_ready').length} · 待胶囊精标 {images.filter(i=>deriveLabelState(i.review,i.status)==='pending_capsule').length} · 无异物 {images.filter(i=>deriveLabelState(i.review,i.status)==='negative').length} · 待异物复核 {images.filter(i=>deriveLabelState(i.review,i.status)==='pending_foreign').length}</p></div><div className="actions"><label className="protocol-select"><span>ROI 协议</span><select aria-label="ROI 协议" disabled={busy} value={dataset.protocol} onChange={e=>{const nextProtocol=e.target.value as Protocol;if(nextProtocol===dataset.protocol)return;if(!window.confirm(`确认将当前数据集的 ROI 协议切换为「${protocols[nextProtocol]}」？`))return;void run(async()=>{const updated=await api.updateDataset(dataset.id,{protocol:nextProtocol});setDataset(updated);await refresh();announce('ROI 协议已更新');});}}>{Object.entries(protocols).map(([key,value])=><option key={key} value={key}>{value}</option>)}</select></label><button onClick={()=>setDialog('upload')}>＋ 添加图片</button>
 {allowSam&&<a className="samDownload" title="仅导出已有轮廓的帧，包含未复核草稿。原训练导出规则不变。" href={apiUrl('/api/datasets/'+encodeURIComponent(dataset.id)+'/sam3/pairs.zip')} download>下载双标草稿</a>}<button onClick={()=>void run(async()=>setReport(await api.quality(dataset.id)))}>质量报告</button><button onClick={()=>void run(async()=>setReport(await api.validate(dataset.id)))}>校验</button><button onClick={()=>void run(async()=>{if(sampleIds){setSampleIds(null);return;}const result=await api.sample(dataset.id);setSampleIds(result.image_ids);announce(`已打开 10% 复核抽样队列，共 ${result.image_ids.length} 张；同一人隔日（≥24h）自检或第二人复核，目标框 IoU 一致性 ≥0.85`);})}>{sampleIds?'退出复核抽样':'10% 复核抽样'}</button><button className="primary" onClick={()=>{setExportedPath("");setExportError("");setShowExport(true);}}>导出数据集</button><button className="dataset-delete" disabled={busy} onClick={()=>requestDatasetDeletion(dataset)}>删除数据集</button></div></div><section className="panel class-manager"><h3>类别标签{imageClassFilter&&<button type="button" style={{marginLeft:12}} onClick={()=>setImageClassFilter('')}>清除类别筛选</button>}</h3><div className="class-chips">{classes.map(c=>{const active=imageClassFilter===c.id;return <span key={c.id} style={active?{borderColor:c.color,boxShadow:`0 0 0 2px ${c.color}`}:undefined}><button type="button" className="class-filter-button" disabled={!hasImageClasses} aria-pressed={active} title={`按 ${c.name} 筛选图片`} onClick={()=>setImageClassFilter(cur=>cur===c.id?'':c.id)}><i style={{background:c.color}}/>{c.class_index} · {c.name} <small>{distribution.find(d=>d.class_id===c.id)?.count??0} 个实例{distribution.find(d=>d.class_id===c.id)?.image_count!==undefined?` / ${distribution.find(d=>d.class_id===c.id)?.image_count} 张`:''}</small></button><button className="class-edit-button" type="button" disabled={busy} aria-label={`编辑类别 ${c.name}`} onClick={()=>{setClassEdit({...c});setClassEditError('');}}>编辑</button></span>;})}</div><form onSubmit={e=>{e.preventDefault();void run(async()=>{const c=await api.createClass(dataset.id,className,color);setClasses([...classes,c]);setActiveClass(c.id);setClassName('');await refresh();});}}><input aria-label="新增类别名称" placeholder="新增类别名称" value={className} onChange={e=>setClassName(e.target.value)}/><input type="color" aria-label="类别颜色" value={color} onChange={e=>setColor(e.target.value)}/><button disabled={busy||!className.trim()}>添加类别</button></form></section>{renderFilters()}<div className="split-counts">{splits.map(s=><span key={s}>{splitLabel(s)} <b>{images.filter(i=>i.split===s).length}</b></span>)}<span>筛选结果 <b>{filtered.length}</b></span></div><div className="image-grid">{filtered.slice(page*PAGE_SIZE,(page+1)*PAGE_SIZE).map(i=><button key={i.id} className="image-card" onClick={()=>void openImage(i)} disabled={busy}><img loading="lazy" src={apiUrl(i.file_url)} alt=""/><strong>{i.file_name}</strong>{i.class_ids?.length ? <span>{imageClassNames(i)}</span> : null}<span>{splitLabel(i.split)} · {stateLabels[deriveLabelState(i.review,i.status)]}</span></button>)}</div>{filtered.length>PAGE_SIZE&&<div className="pagination" aria-label="图片分页"><button disabled={!page} onClick={()=>setPage(page-1)}>上一页</button><span>第 {page+1} / {Math.ceil(filtered.length/PAGE_SIZE)} 页 · 每页 24 张</span><button disabled={(page+1)*PAGE_SIZE>=filtered.length} onClick={()=>setPage(page+1)}>下一页</button></div>}</main>:
 <main className={useSam?"workbench with-sam":"workbench"}><div className="workbench-head"><div><button onClick={()=>void leaveImage(async()=>setImage(undefined))}>← 返回数据集</button><strong>{image.file_name}</strong><span className="badge">{splitLabel(image.split)}</span>{blind&&<strong className="badge">全盲审模式</strong>}<span>事件 ID {review.event_id||'—'}</span><ElapsedTime clock={clock.current}/>{review.unreadable&&<strong>不可判读</strong>}<span className={dirty?'dirty':'muted'}>{dirty?'● 未保存修改':'✓ 已保存'}</span></div><div className="actions"><button className="image-rail-toggle" aria-pressed={railCollapsed} onClick={()=>setRailCollapsed(!railCollapsed)}>{railCollapsed?'展开图片栏':'收起图片栏'}</button><button aria-pressed={propertiesCollapsed} onClick={()=>setPropertiesCollapsed(!propertiesCollapsed)}>{propertiesCollapsed?'展开属性栏':'收起属性栏'}</button><button title="上一张（D / ←）" aria-keyshortcuts="D ArrowLeft" disabled={busy||currentIndex<=0} onClick={()=>void openImage(filtered[currentIndex-1])}>上一张</button><button title="下一张（F / →）" aria-keyshortcuts="F ArrowRight" disabled={busy||currentIndex<0||currentIndex>=filtered.length-1} onClick={()=>void openImage(filtered[currentIndex+1])}>下一张</button><button disabled={!undo.current.length||busy||samPending} onClick={undoChange}>撤销</button><button disabled={!redo.current.length||busy||samPending} onClick={redoChange}>重做</button><label className="auto-next-toggle"><input type="checkbox" checked={autoNext} onChange={e=>toggleAutoNext(e.target.checked)}/>保存后自动下一张</label><button disabled={busy||!!sampleIds} aria-keyshortcuts="U" onClick={()=>void save(applyLabelState(review,'unreadable'))}>标为不可判读 (U)</button><button className="primary" disabled={busy||!!sampleIds} onClick={()=>void save()}>{busy?'保存中…':'保存 Ctrl+S'}</button></div></div><div className={`workbench-body${railCollapsed?' rail-collapsed':''}${propertiesCollapsed?' properties-collapsed':''}`}><aside className="image-rail">{renderFilters()}<small>{filtered.length} 张 · D / ← 上一张，F / → 下一张</small>{filtered.slice(railPage*PAGE_SIZE,(railPage+1)*PAGE_SIZE).map(i=><button className={i.id===image.id?'rail-item active':'rail-item'} key={i.id} onClick={()=>void openImage(i)} disabled={busy}><img loading="lazy" src={apiUrl(i.file_url)} alt=""/><span>{i.file_name}{i.class_ids?.length ? <small>{imageClassNames(i)}</small> : null}<small>{splitLabel(i.split)} · {stateLabels[deriveLabelState(i.review,i.status)]}</small></span></button>)}{filtered.length>PAGE_SIZE&&<div className="rail-pagination" aria-label="缩略图分页"><button disabled={!railPage} onClick={()=>setRailPage(railPage-1)}>上一页</button><span>{railPage+1}/{Math.ceil(filtered.length/PAGE_SIZE)}</span><button disabled={(railPage+1)*PAGE_SIZE>=filtered.length} onClick={()=>setRailPage(railPage+1)}>下一页</button></div>}</aside><div className="canvas-column"><div className="canvas-settings">
 {allowSam&&<button className="samToggle" aria-pressed={useSam} disabled={busy} onClick={startSmart}>{useSam?'返回常规画布':'SAM3 分割'}</button>}
 <label>绘制类别 <select disabled={samPending} value={activeClass} onChange={e=>{setActiveClass(e.target.value);setLinkInstance('');if(useSam)setSelected(null);}}>{classes.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></label><label>实例分组 <select disabled={samPending} value={kind} onChange={e=>{setKind(e.target.value as typeof kind);setLinkInstance('');if(useSam)setSelected(null);}}><option value="material">邻域物料</option><option value="foreign">异物</option><option value="ignore">忽略区域</option></select></label><label><input type="checkbox" checked={showRoi} onChange={e=>setShowRoi(e.target.checked)}/>抓爪胶囊 ROI</label><label><input type="checkbox" checked={showCrop} onChange={e=>setShowCrop(e.target.checked)}/>裁剪余量</label></div>
 {useSam?<SamCanvas key={dataset.id+'|'+image.id} image={image} datasetId={dataset.id} task={dataset.task_type} protocol={dataset.protocol} classes={classes}
 classId={activeClass} kind={kind} items={annotated} all={reviewDrafts} selected={selected} onSelect={setSelected} highlightIds={linkIds??undefined}
 onMaskSelect={id=>{setSelected(id);setMaskSelection(id?{imageId:image.id,id}:undefined)}}
 onNewInstance={()=>{setLinkInstance('');setClassFilter('')}}
 onNewMaterial={cid=>{setSelected(null);setLinkInstance('');setClassFilter('');setActiveClass(cid);setKind('material')}}
 onCommit={commitMask} onPending={setSamPending} showRoi={showRoi} showCrop={showCrop} busy={busy} dirty={dirty} notice={announce}/>
 :<AnnotationCanvas highlightIds={linkIds??undefined} onStartSam={allowSam?startSmart:undefined} image={image} classes={classes} annotations={annotated} regionAnnotations={reviewDrafts} activeClassId={activeClass} selectedAnnotationId={selected} onSelectAnnotation={setSelected} taskType={dataset.task_type} protocol={dataset.protocol} activeKind={kind} onNotice={announce} showRoi={showRoi} showCrop={showCrop} onChange={next=>{const visibleIds=new Set(visibleDrafts.map(a=>a.id));const rebuilt=new Set(next.filter(a=>drafts.some(old=>old.id===a.id&&explicitRebuild(old,a,dataset.task_type))).map(a=>a.id));change([...drafts.filter(a=>!visibleIds.has(a.id)||!editable(a,dataset.task_type)&&!rebuilt.has(a.id)),...next.filter(a=>!drafts.some(old=>old.id===a.id&&!editable(old,dataset.task_type))||rebuilt.has(a.id))]);}}/>}
 {!useSam&&<p className="hint">抓爪胶囊 ROI（claw_capsule_v2 · Minkowski 和 r≈52.7 px）：按异物短边宽度取三档开度并加 50 mm 冗余，未知异物取 210 px；颗粒中心在胶囊内即标，胶囊外不标；只标长边 ≥29 px（约 28~30 mm）、可见 ≥30%。{dataset.task_type==='segment'?'分割任务仅编辑轮廓，框为只读参照。':'OBB 任务仅编辑旋转框，历史裁边四点保持原样。'} 选择“平移”拖动画面。</p>}{linkInstance&&<p className="notice">新绘制的轮廓将关联实例 {linkInstance}。<button onClick={()=>setLinkInstance('')}>取消关联</button></p>}</div><aside className="properties"><section><h3>复核状态</h3>{sampleIds&&<div className="second-review"><strong>隔日自检 / 第二人复核</strong><p>同一人须距主标注保存满 24 小时；不同人不受限制。IoU ≥0.85。</p><label>复核人<input value={secondReviewer} onChange={e=>setSecondReviewer(e.target.value)} placeholder="同一人需满 24h，不同人随时可交"/></label><button className="primary full" disabled={busy||!secondReviewer.trim()} onClick={()=>void run(async()=>{const result=await api.doubleReview(dataset.id,image.id,secondReviewer,drafts,image.version);const annotations=await api.annotations(dataset.id,image.id);const next=annotations.map(draft);const r=applyLabelState({...emptyReview,...result.review},deriveLabelState(result.review,image.status));setImage({...image,review:r,version:result.version});setDrafts(next);setReview(r);setBaseline(JSON.stringify({drafts:next,review:r}));setReport(result.result);announce('复核已提交，主标注已重新载入');})}>提交复核</button></div>}{(()=>{const currentState=deriveLabelState(review,image.status);const hasForeign=reviewDrafts.some(a=>a.kind==='foreign'&&!a.ignore);return <div className="state-picker" role="radiogroup" aria-label="图片标注状态">{([['pending_foreign','待异物复核',false],['negative','无异物',hasForeign],['pending_capsule','待胶囊精标',!hasForeign],['capsule_ready','胶囊精标完成',!hasForeign]] as const).map(([st,label,disabled])=><button key={st} type="button" role="radio" aria-checked={currentState===st} disabled={disabled} className={currentState===st?'active':''} onClick={()=>setReview(r=>applyLabelState(r,st))}>{label}</button>)}</div>;})()}{(dataset.task_type==='segment'||(dataset.task_type==='obb'&&drafts.some(x=>x.obb&&x.polygon)))&&<label className="check-row"><input type="checkbox" disabled={review.unreadable} checked={!!review.segmentation_reviewed} onChange={e=>setReview({...review,segmentation_reviewed:e.target.checked})}/>分割轮廓已复核</label>}<label>复核者<input value={review.reviewer??''} onChange={e=>setReview({...review,reviewer:e.target.value})}/></label><label>备注<textarea value={review.note??''} onChange={e=>setReview({...review,note:e.target.value})}/></label></section>
 <InstanceList key={image.id} task={dataset.task_type} classes={classes} items={reviewDrafts} lockedInstances={lockedInstances}
  disabled={busy||samPending} allowLink={dataset.task_type==='segment'&&!sampleIds}
  selected={selected} hidden={hidden} classFilter={classFilter} onFilter={setClassFilter} onHidden={setHidden} onSelect={setSelected}
  centerRequest={useSam&&maskSelection?.imageId===image.id?maskSelection:undefined}
  linkIds={linkIds} onLinkIds={ids=>{if(ids&&!linkIds){setSelected(null);setLinkInstance('');}setLinkIds(ids);}}
  onLink={linkContours} onUnlink={unlinkContours}
  onDelete={id=>{change(drafts.filter(d=>d.id!==id));if(selected===id)setSelected(null);}}/>
 {selectedDraft&&!linkIds&&<section><h3>所选实例属性</h3>{recoveryPending(selectedDraft)&&<div className="notice">恢复的类别待人工确认。<button disabled={!selectedPropertiesEditable} onClick={()=>patchSelected({attributes:{...selectedDraft.attributes,class_recovery:{...(selectedDraft.attributes?.class_recovery as Record<string,unknown>),confirmation_pending:false,basis:'manual_confirmation',resolved_class:classes.find(c=>c.id===selectedDraft.class_id)?.name}}})}>确认当前类别</button></div>}{!selectedEditable&&<p className="hint">历史几何仅作只读参照，普通保存会保留原始坐标。</p>}<fieldset disabled={!selectedPropertiesEditable||samPending}><label>类别<select value={selectedDraft.class_id} onChange={e=>{const nextClassId=e.target.value;const nextClass=classes.find(c=>c.id===nextClassId);const nextKind=nextClass?.default_kind??selectedDraft.kind??'material';patchSelected({class_id:nextClassId,...(nextClass?.default_kind?{kind:nextClass.default_kind}:{}),...enforceMinMaterialSize(selectedDraft,nextClassId,nextKind)});}}>{classes.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></label><label>分组<select value={selectedDraft.kind??'material'} onChange={e=>{const nextKind=e.target.value as typeof kind;patchSelected({kind:nextKind,...enforceMinMaterialSize(selectedDraft,selectedDraft.class_id,nextKind)});}}><option value="foreign">异物</option><option value="material">物料</option><option value="ignore">忽略区域</option></select></label><label className="check-row"><input type="checkbox" checked={!!selectedDraft.occluded} onChange={e=>patchSelected({occluded:e.target.checked})}/>遮挡</label><label className="check-row"><input type="checkbox" checked={!!selectedDraft.ignore} onChange={e=>patchSelected({ignore:e.target.checked})}/>Ignore，不作为正常训练实例</label><label>可见比例（0～1）<input type="number" min="0" max="1" step="0.05" value={selectedDraft.visible_fraction??''} onChange={e=>patchSelected({visible_fraction:e.target.value===''?null:Number(e.target.value)})}/></label>{dataset.task_type==='segment'&&!sampleIds&&<button className="full" disabled={!!appendBlocked||busy} title={appendBlocked||undefined} onClick={()=>{setLinkInstance(selectedDraft.instance_id||selectedDraft.id!);setActiveClass(selectedDraft.class_id);setKind(selectedDraft.kind??'material');announce('已选定关联实例，请使用 Polygon 绘制其可见轮廓');}}>为此实例补画关联轮廓</button>}</fieldset>{(()=>{if(selectedDraft.kind==='foreign'){const reg=foreignRegions(selectedParts,dataset.protocol,Object.fromEntries(classes.map(c=>[c.id,c.name])),{width:image.width,height:image.height})[0];if(reg)return <small className="capsule-meta">开度档位 {reg.capsule.tier??'未知'} · d_s={Math.round(reg.capsule.ds)} · d_l={Math.round(reg.capsule.dl)} px</small>;}})()}<small>实例 ID：{selectedDraft.instance_id??selectedDraft.id}</small></section>}</aside></div></main>}
 {report!==undefined&&<div className="modal-backdrop"><section className="modal wide"><div className="modal-head"><h2>数据质量报告</h2><button onClick={()=>setReport(undefined)}>关闭</button></div><ReportView report={report}/></section></div>}
 {descriptionEdit&&<div className="modal-backdrop">
  <section className="modal description-editor" role="dialog" aria-modal="true" aria-labelledby="description-title"
   onKeyDown={e=>{if(e.key==='Escape'&&!busy&&!e.nativeEvent.isComposing)setDescriptionEdit(undefined);}}>
   <div className="modal-head"><h2 id="description-title">编辑数据集描述</h2></div>
   <strong>{descriptionEdit.target.name}</strong>
   <form onSubmit={e=>{e.preventDefault();void saveDescription();}}>
    <label>数据集描述
     <textarea rows={6} autoFocus maxLength={2000} disabled={busy} value={descriptionEdit.text}
      placeholder="可填写数据来源、标注范围或使用说明"
      onChange={e=>setDescriptionEdit({...descriptionEdit,text:e.target.value,error:''})}/>
    </label>
    {descriptionEdit.error&&<p className="notice error" role="alert">{descriptionEdit.error}</p>}
    <div className="actions">
     <small>{descriptionEdit.text.length} / 2000</small>
     <button type="button" disabled={busy} onClick={()=>setDescriptionEdit(undefined)}>取消</button>
     <button className="primary" type="submit" disabled={busy||descriptionEdit.text===(descriptionEdit.target.description??'')}>{busy?'正在保存…':'保存描述'}</button>
    </div>
   </form>
  </section>
 </div>}
 {classEdit&&<div className="modal-backdrop">
  <section className="modal" role="dialog" aria-modal="true" aria-labelledby="edit-class-title">
   <div className="modal-head"><h2 id="edit-class-title">编辑类别标签</h2></div>
   <form onSubmit={e=>{e.preventDefault();void saveClassEdit();}}>
    <label>类别名称<input autoFocus required maxLength={255} disabled={busy} value={classEdit.name}
     onChange={e=>setClassEdit({...classEdit,name:e.target.value})}/></label>
    <label>类别颜色<input type="color" disabled={busy} value={classEdit.color}
     onChange={e=>setClassEdit({...classEdit,color:e.target.value})}/></label>
    <p className="hint">类别编号 {classEdit.class_index}。现有标注会自动显示更新后的名称和颜色。</p>
    {classEditError&&<p className="notice error" role="alert">{classEditError}</p>}
    <div className="actions">
     <button type="button" disabled={busy} onClick={()=>setClassEdit(undefined)}>取消</button>
     <button className="primary" type="submit" disabled={busy||!classEdit.name.trim()}>{busy?'正在保存…':'保存类别'}</button>
    </div>
   </form>
  </section>
 </div>}
 {deleteTarget&&<div className="modal-backdrop">
  <section className="modal" role="alertdialog" aria-modal="true" aria-labelledby="delete-dataset-title" aria-describedby="delete-dataset-detail"
   onKeyDown={e=>{if(e.key==='Escape'&&!deleting)setDeleteTarget(undefined);}}>
   <div className="modal-head"><h2 id="delete-dataset-title">确认删除数据集</h2></div>
   <p id="delete-dataset-detail">删除 <strong>「{deleteTarget.name}」</strong> 将移除该数据集的图片记录、类别、标注和复核历史。平台内无法撤销。导入前的源文件、共享原图和已导出的 ZIP 会保留。</p>
   <label>输入完整数据集名称以确认<input autoFocus disabled={deleting} value={deleteName}
    onChange={e=>{setDeleteName(e.target.value);setDeleteError('');}}/></label>
   {deleteError&&<p className="notice error" role="alert">{deleteError}</p>}
   <div className="actions">
    <button disabled={deleting} onClick={()=>setDeleteTarget(undefined)}>取消</button>
    <button className="dataset-delete confirm" disabled={deleting||deleteName!==deleteTarget.name}
     onClick={()=>void confirmDatasetDeletion()}>{deleting?'正在删除…':'确认删除'}</button>
   </div>
  </section>
 </div>}
 {showExport&&dataset&&<div className="modal-backdrop">
  <section className="modal" role="dialog" aria-modal="true" aria-labelledby="export-title">
   <div className="modal-head"><h2 id="export-title">导出数据集</h2><button disabled={exporting} onClick={()=>setShowExport(false)}>×</button></div>
   <form onSubmit={e=>{e.preventDefault();void saveExport();}}>
    <label>本地保存目录<input autoFocus required disabled={exporting} placeholder={String.raw`D:\数据集导出`} value={exportDirectory} onChange={e=>setExportDirectory(e.target.value)}/></label>
    <p className="hint">填写已存在的本机目录的完整路径。平台会生成一个新 ZIP 文件，导出完成后可在资源管理器中查看。</p>
    <label>导出内容<select disabled={exporting} value={exportScope} onChange={e=>setExportScope(e.target.value)}>
     {dataset.task_type==='obb'&&<><option value="foreign">全帧异物 OBB（已复核）</option><option value="obb">方案范围 OBB（已完成精标）</option></>}
     {dataset.task_type==='segment'&&<option value="segment">分割轮廓（已复核）</option>}
     <option value="archive">完整项目归档（含草稿与历史）</option>
    </select></label>
    {exportScope!=='archive'&&<label>格式<select disabled={exporting} value={exportFormat} onChange={e=>setExportFormat(e.target.value)}><option value="yolo">YOLO ZIP</option>{exportScope==='segment'&&<option value="coco">COCO Polygon ZIP</option>}</select></label>}
    {exportScope==='segment'&&exportFormat==='yolo'&&<p className="hint">含多段关联轮廓时，请选 COCO Polygon ZIP，保留同一实例的全部轮廓。</p>}
    <label>导出类别<select aria-label="导出类别" value={exportScope==='archive'?'detailed':classMode} disabled={exporting||exportScope==='archive'} onChange={e=>setClassMode(e.target.value)}><option value="detailed">保留原类别明细</option><option value="merged_foreign">异物合并为 foreign，物料保留明细</option></select></label>
    <p className="hint">保留现有 train / val / test 划分。正式训练导出只纳入符合所选复核状态的图片，完整归档包含草稿和未分配图片。局部精标包附带 ROI 与 ignore 元数据。</p>
    <button className="primary full" type="submit" disabled={exporting||!exportDirectory.trim()}>{exporting?'正在写入 ZIP…':'导出到本地'}</button>
    {exportError&&<p className="notice error" role="alert">{exportError}</p>}
    {exportedPath&&<label role="status">导出完成，文件路径<input readOnly value={exportedPath} onFocus={e=>e.target.select()}/></label>}
   </form>
  </section>
 </div>}
 {dialog&&<div className="modal-backdrop"><section className="modal"><div className="modal-head"><h2>{dialog==='create'?'新建数据集':dialog==='import'?'导入数据集':'添加图片'}</h2><button disabled={busy} onClick={()=>setDialog(null)}>×</button></div>{dialog!=='upload'?<><label>数据集名称<input autoFocus value={newName} onChange={e=>setNewName(e.target.value)}/></label><label>标注任务<select aria-label="标注任务" value={task} onChange={e=>{const next=e.target.value as TaskType;setTask(next);if(next==='obb')setFormat('yolo');}}><option value="obb">旋转框 OBB</option><option value="segment">实例分割 Polygon</option></select></label><label>标注协议<select value={protocol} onChange={e=>setProtocol(e.target.value as Protocol)}>{Object.entries(protocols).map(([key,value])=><option key={key} value={key}>{value}</option>)}</select></label>{dialog==='import'?<><label>文件格式<select value={format} onChange={e=>setFormat(e.target.value)}><option value="yolo">YOLO ZIP</option>{task==='segment'&&<option value="coco">COCO Polygon ZIP</option>}</select></label><label>选择压缩包<input type="file" accept=".zip" disabled={busy||!newName.trim()} onChange={e=>{const file=e.target.files?.[0];if(file)void run(async()=>{const result=await api.importArchive(file,newName,task,task==='obb'?'yolo':format,protocol);await refresh();setDialog(null);setReport(result);announce('数据集已导入');});}}/></label><p className="hint">本地原始数据及带复核元数据的数据包，优先使用项目整理脚本迁移。</p></>:<button className="primary full" disabled={busy||!newName.trim()} onClick={()=>void run(async()=>{await api.createDataset(newName,task,protocol);await refresh();setDialog(null);announce('数据集已创建');})}>创建数据集</button>}</>:<><label>数据划分<select value={uploadSplit} onChange={e=>setUploadSplit(e.target.value as SplitName)}>{splits.map(s=><option key={s} value={s}>{splitLabel(s)}</option>)}</select></label><label>批量添加图片<input type="file" multiple accept="image/*" disabled={busy} onChange={e=>{const files=Array.from(e.target.files??[]);if(files.length)void run(async()=>{await api.upload(dataset!.id,files,uploadSplit);setImages(await api.listImages(dataset!.id));await refresh();setDialog(null);announce('图片已添加，等待标注');});}}/></label><label>或从本地目录扫描<input placeholder="输入数据目录的绝对路径" value={path} onChange={e=>setPath(e.target.value)}/></label><button disabled={busy||!path.trim()} onClick={()=>void run(async()=>{const result=await api.scan(dataset!.id,path,uploadSplit);setImages(await api.listImages(dataset!.id));await refresh();setDialog(null);setReport(result);})}>扫描并添加</button></>}</section></div>}
 {busy&&<div className="busy-indicator" role="progressbar">正在处理…</div>}
 </div>;
 function renderFilters(){return <div className="filters"><input placeholder="搜索文件名或采集分组" aria-label="搜索图片" value={search} onChange={e=>setSearch(e.target.value)}/><select aria-label="划分筛选" value={split} onChange={e=>setSplit(e.target.value)}><option value="">全部划分</option>{splits.map(s=><option key={s} value={s}>{splitLabel(s)}</option>)}</select><select aria-label="复核状态筛选" value={status} onChange={e=>setStatus(e.target.value)}><option value="">全部状态</option><option value="pending_foreign">待异物复核</option><option value="pending_capsule">待胶囊精标</option><option value="capsule_ready">胶囊精标完成</option><option value="negative">无异物（阴性）</option><option value="unreadable">不可判读</option>{dataset?.task_type==='segment'&&<option value="segment">分割已复核</option>}</select>{!hasImageClasses&&<small role="status">图片列表缺少类别信息，请重启后端并刷新页面。</small>}<select disabled={!hasImageClasses} aria-label="按类别筛选图片" value={imageClassFilter} onChange={e=>setImageClassFilter(e.target.value)}><option value="">全部类别</option>{classes.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></div>;}
}

function ReportView({report}:{report:unknown}){
 const r=report as {summary?:Record<string,unknown>;class_distribution?:{class_id:string;name:string;count:number;image_count?:number}[];issues?:{level:string;message:string}[];valid?:boolean;error_count?:number;warning_count?:number;passed?:boolean;threshold?:number;diffs?:unknown[];unmatched_primary?:unknown[];unmatched_secondary?:unknown[]};
 if(r.passed!==undefined)return <><h3>{r.passed?'✓ 双人复核一致性通过':'需要检查两份标注差异'}</h3><p>框 IoU 要求 ≥{r.threshold??.85}。该结果比较已提交的两份人工标注。</p><pre>{JSON.stringify(report,null,2)}</pre></>;
 if(r.summary||r.issues)return <><div className="report-summary">{r.summary&&Object.entries(r.summary).filter(([key])=>['image_count','annotation_count','annotated_image_count','unannotated_image_count','small_object_count'].includes(key)).map(([key,value])=><div key={key}><strong>{String(value)}</strong><small>{{image_count:'图片数',annotation_count:'几何标注数',annotated_image_count:'有标注图片',unannotated_image_count:'无框图片',small_object_count:'小目标'}[key]}</small></div>)}</div>{r.valid!==undefined&&<p>{r.valid?'✓ 校验通过':`发现 ${r.error_count} 个错误、${r.warning_count} 个警告`}</p>}{r.class_distribution&&<table><thead><tr><th>类别</th><th>实例数</th><th>图片数</th></tr></thead><tbody>{r.class_distribution.map(c=><tr key={c.class_id}><td>{c.name}</td><td>{c.count}</td><td>{c.image_count??'—'}</td></tr>)}</tbody></table>}<h3>需关注的问题</h3>{r.issues?.length?r.issues.slice(0,100).map((issue,i)=><p key={i} className="report-issue"><span className="badge">{issue.level}</span> {issue.message}</p>):<p className="muted">当前未发现几何校验问题。完整性仍需人工复核。</p>}<details><summary>查看完整记录</summary><pre>{JSON.stringify(report,null,2)}</pre></details></>;
 return <><p>操作完成，详情如下。</p><pre>{JSON.stringify(report,null,2)}</pre></>;
}
