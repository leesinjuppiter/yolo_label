import {useLayoutEffect,useRef,useState} from 'react';
import type {ClassLabel,TaskType} from '../types';
import type {AnnotationDraft} from './AnnotationCanvas';

export const isLegacyClip=(a:AnnotationDraft)=>a.type==='polygon'&&(a.attributes?.original_type==='obb'||a.attributes?.clipped_quadrilateral===true);
export const recoveryPending=(a:AnnotationDraft)=>!!(a.attributes?.class_recovery as {confirmation_pending?:boolean}|undefined)?.confirmation_pending;
export const editable=(a:AnnotationDraft,task:TaskType)=>a.type===({obb:'obb',segment:'polygon',detect:'bbox',classify:'classify'}[task])&&!isLegacyClip(a);

type Props={
 task:TaskType;classes:ClassLabel[];items:AnnotationDraft[];lockedInstances:Set<string>;
 disabled:boolean;allowLink:boolean;selected:string|null;hidden:string[];classFilter:string;
 centerRequest?:{id:string};
 linkIds:string[]|null;onLinkIds:(ids:string[]|null)=>void;
 onSelect:(id:string)=>void;onFilter:(id:string)=>void;onHidden:(ids:string[])=>void;
 onDelete:(id:string)=>void;onLink:(ids:string[])=>void;onUnlink:(parts:AnnotationDraft[])=>void;
};

// An instance can contain several independently editable polygons. A read-only
// reference must remain its own row even if it shares an instance ID.
function groupRows(items:AnnotationDraft[],task:TaskType){
 const groups:AnnotationDraft[][]=[],byInstance=new Map<string,AnnotationDraft[]>();
 for(const item of items){
  if(task!=='segment'||!item.instance_id||!editable(item,task)){
   groups.push([item]);
   continue;
  }
  const group=byInstance.get(item.instance_id);
  if(group)group.push(item);
  else{
   const parts=[item];
   groups.push(parts);
   byInstance.set(item.instance_id,parts);
  }
 }
 return groups;
}

export function linkBlockReason(parts:AnnotationDraft[],locked:Set<string>,first?:AnnotationDraft){
 const a=parts[0];
 if(!a||parts.some(p=>!p.id||!editable(p,'segment')||!p.polygon?.length||
    p.attributes?.segmentation_ground_truth===false||locked.has(p.instance_id||p.id)))return '只读参照';
 if(parts.some(p=>p.ignore||p.kind==='ignore'))return '已忽略';
 if(parts.some(p=>p.visible_fraction!=null&&p.visible_fraction<.3))return '可见比例不足 30%';
 if(first&&first.class_id!==a.class_id)return '类别不同';
 if(first&&first.kind!==a.kind)return '分组不同';
 return '';
}

export function InstanceList(props:Props){
 const {task,classes,items,disabled,selected,hidden,classFilter,linkIds,onLinkIds}=props;
 const [collapsed,setCollapsed]=useState<string[]>([]);
 const listRef=useRef<HTMLDivElement>(null);
 const centered=useRef<Props['centerRequest']>(undefined);
 const {centerRequest}=props;
 const selectedGroup=items.find(item=>item.id===selected)?.instance_id;
 useLayoutEffect(()=>{
  if(!centerRequest||centerRequest===centered.current||centerRequest.id!==selected||linkIds)return;
  if(selectedGroup&&collapsed.includes(selectedGroup)){
   setCollapsed(current=>current.filter(id=>id!==selectedGroup));
   return;
  }
  const list=listRef.current;
  const row=list?.querySelector<HTMLElement>('.shape-row.active');
  if(!list||!row)return;
  const listBounds=list.getBoundingClientRect();
  const rowBounds=row.getBoundingClientRect();
  list.scrollTop+=rowBounds.top-listBounds.top-list.clientTop+(rowBounds.height-list.clientHeight)/2;
  centered.current=centerRequest;
 },[centerRequest,selected,selectedGroup,linkIds,collapsed]);
 const groups=groupRows(items,task);
 const label=(a:AnnotationDraft)=>classes.find(c=>c.id===a.class_id)?.name??'未知类别';
 const kind=(a:AnnotationDraft)=>a.ignore||a.kind==='ignore'?'忽略':a.kind==='foreign'?'异物':'物料';
 const locked=(a:AnnotationDraft)=>!!a.instance_id&&props.lockedInstances.has(a.instance_id);
 const picked=groups.filter(parts=>linkIds?.includes(parts[0].id!));
 const first=items.find(a=>a.id===linkIds?.[0]);
 const blocked=(parts:AnnotationDraft[])=>linkBlockReason(parts,props.lockedInstances,first);
 function partRow(a:AnnotationDraft,index:string,child=false){
  const id=a.id!;
  return <div key={id} className={a.id===selected?'shape-row active':'shape-row'}>
   <input disabled={disabled} aria-label={`显示标注 ${index}`} type="checkbox" checked={!hidden.includes(id)}
    onChange={e=>props.onHidden(e.target.checked?hidden.filter(other=>other!==id):[...hidden,id])}/>
   <button disabled={disabled} onClick={()=>props.onSelect(id)}>
    <b>{child?'轮廓 '+index.split('.')[1]+' · ':index+'. '}{label(a)}</b>
    <small>{recoveryPending(a)&&'类别待确认 · '}{isLegacyClip(a)?'历史裁边框 · 只读':!editable(a,task)?`${a.type} · 只读参照`:child?`${a.polygon?.length} 个顶点`:a.polygon&&a.obb?'轮廓 + OBB':a.type} · {kind(a)}{a.occluded&&!child?' · 遮挡':''}</small>
   </button>
   <button aria-label={`删除标注 ${index}`} disabled={!editable(a,task)||disabled} onClick={()=>props.onDelete(id)}>×</button>
  </div>;
 }
 return <section className={'shapes-section'+(linkIds?' linking':'')}>
  <h3>实例与标注 <small>{groups.length}</small>
   {props.allowLink&&<button disabled={disabled} onClick={()=>onLinkIds(linkIds?null:[])}>{linkIds?'取消关联选择':'关联'}</button>}
  </h3>
  <select aria-label="标注类别筛选" disabled={disabled||!!linkIds?.length} value={classFilter} onChange={e=>props.onFilter(e.target.value)}>
   <option value="">全部类别</option>{classes.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}
  </select>
  {linkIds&&<div className="link-controls">
   <span>{first?`已选 ${picked.length} 个 · ${label(first)} · ${kind(first)}`:'勾选同类别、同分组的实例'}</span>
   <button className="primary full" disabled={disabled||picked.length<2||picked.some(parts=>!!blocked(parts))}
    onClick={()=>props.onLink(linkIds)}>关联为同一实例</button>
  </div>}
  <div className="shape-list" ref={listRef}>
   {groups.filter(([a])=>!classFilter||a.class_id===classFilter).map((parts,i)=>{
    const a=parts[0],id=a.id!,number=i+1;
    if(linkIds){
     const checked=linkIds.includes(id),reason=blocked(parts),ids=parts.map(p=>p.id!);
     return <label className={'link-choice'+(checked?' picked':'')} key={id}>
      <input type="checkbox" aria-label={`选择实例 ${number} ${label(a)}`} checked={checked} disabled={disabled||!!reason}
       onChange={()=>onLinkIds(checked?linkIds.filter(x=>!ids.includes(x)):[...linkIds,...ids])}/>
      <span><b>{number}. {label(a)}</b>
       <small>{kind(a)}{parts.length>1?` · ${parts.length} 个轮廓`:''}{reason&&' · '+reason}</small>
      </span>
     </label>;
    }
    if(parts.length===1)return partRow(a,String(number));
    const opened=!collapsed.includes(a.instance_id!);
    return <div key={'group:'+a.instance_id} className="linked-instance">
     <div className="linked-heading">
      <button aria-expanded={opened} onClick={()=>setCollapsed(opened?[...collapsed,a.instance_id!]:collapsed.filter(k=>k!==a.instance_id))}>
       <b>{opened?'▾':'▸'} {number}. {label(a)}</b>
       <small>{parts.length} 个轮廓 · {kind(a)}{a.occluded?' · 遮挡':''}</small>
      </button>
      {props.allowLink&&<button disabled={disabled||locked(a)} title={locked(a)?'含只读参照，无法解除关联':'将各轮廓拆为独立实例'}
       onClick={()=>props.onUnlink(parts)}>解除关联</button>}
     </div>
     {opened&&parts.map((part,j)=>partRow(part,`${number}.${j+1}`,true))}
    </div>;
   })}
  </div>
 </section>;
}
