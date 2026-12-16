export type TaskType = 'detect' | 'segment' | 'obb' | 'classify';
export type SplitName = 'train' | 'val' | 'test' | 'unassigned';
export type Protocol = 'claw_capsule_v2' | 'coarse';
export type LabelState = 'pending_foreign' | 'negative' | 'pending_capsule' | 'capsule_ready' | 'unreadable';
export interface Dataset { id:string; name:string; description:string|null; task_type:TaskType; protocol:Protocol; image_count:number; class_count:number; annotated_image_count:number; state_counts?:Partial<Record<LabelState,number>>; }
export interface ClassLabel { id:string; name:string; color:string; class_index:number; default_kind?:'foreign'|'material'; }
export interface Review { unreadable?:boolean; annotation_seconds?:number; event_id?:string; blind_mode?:boolean; label_state?:LabelState; foreign_reviewed?:boolean; negative?:boolean; roi_reviewed?:boolean; segmentation_reviewed?:boolean; note?:string; reviewer?:string; }
export interface ImageItem { id:string; file_name:string; file_url:string; width:number; height:number; split:SplitName; status:string; version:number; review:Review; source_group_id?:string; rois?:unknown[]; class_ids?:string[]; }
export interface BBox { x:number; y:number; width:number; height:number; }
export interface OBB { cx:number; cy:number; width:number; height:number; angle:number; }
export interface Annotation { id:string; instance_id?:string; class_id:string; type:'bbox'|'polygon'|'obb'|'classify'; bbox:BBox|null; polygon:[number,number][]|null; obb:OBB|null; source:'manual'|'imported'|'sam'|'auto'; kind?:'foreign'|'material'|'ignore'; occluded?:boolean; ignore?:boolean; visible_fraction?:number|null; attributes?:Record<string,unknown>; label:string; color:string; }
export interface SamCapabilities { model_configured:boolean; point_prompt_available:boolean; box_prompt_available:boolean; }
export interface ImagePage { items:ImageItem[]; total:number; }
