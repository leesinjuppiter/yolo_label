import type { Annotation, ClassLabel, Dataset, ImageItem, ImagePage, Protocol, Review, SplitName, TaskType } from '../types';
const BASE=(import.meta.env.VITE_API_BASE ?? '').replace(/\/$/,'');
export const apiUrl=(path:string)=>`${BASE}${path}`;
async function request<T>(path:string, init?:RequestInit):Promise<T> {
 const response=await fetch(apiUrl(path),init);
 if(!response.ok){const body=await response.json().catch(()=>null);throw new Error(body?.error?.message ?? body?.detail ?? `请求失败 (${response.status})`);}
 return response.status===204?undefined as T:response.json();
}
const json=(body:unknown,method='POST'):RequestInit=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
export const api={
 listDatasets:()=>request<Dataset[]>('/api/datasets'),
 createDataset:(name:string,task_type:TaskType,protocol:Protocol)=>request<Dataset>('/api/datasets',json({name,task_type,protocol})),
 updateDataset:(id:string,patch:{name?:string;description?:string|null;protocol?:Protocol})=>request<Dataset>(`/api/datasets/${id}`,json(patch,'PATCH')),
 deleteDataset:(id:string,name:string)=>request<void>(`/api/datasets/${id}`,json({name},'DELETE')),
 listClasses:(id:string)=>request<ClassLabel[]>(`/api/datasets/${id}/classes`),
 createClass:(id:string,name:string,color:string)=>request<ClassLabel>(`/api/datasets/${id}/classes`,json({name,color})),
 updateClass:(id:string,classId:string,name:string,color:string)=>request<ClassLabel>(`/api/datasets/${id}/classes/${classId}`,json({name,color},'PUT')),
 listImages:async(id:string)=>{let result:ImageItem[]=[];let total=1;while(result.length<total){const page=await request<ImagePage>(`/api/datasets/${id}/images?offset=${result.length}&limit=500`);result.push(...page.items);total=page.total;if(!page.items.length)break;}return result;},
 annotations:(id:string,image:string)=>request<Annotation[]>(`/api/datasets/${id}/images/${image}/annotations`),
 save:(id:string,image:string,annotations:unknown[],expected_version:number,review:Review)=>request<Annotation[]>(`/api/datasets/${id}/images/${image}/annotations`,json({annotations,expected_version,review},'PUT')),
 upload:(id:string,files:File[],split:SplitName)=>{const form=new FormData();files.forEach(file=>form.append('files',file));form.append('split',split);return request<unknown>(`/api/datasets/${id}/images/upload`,{method:'POST',body:form});},
 scan:(id:string,path:string,split:SplitName)=>request<unknown>(`/api/datasets/${id}/images/scan`,json({path,split,recursive:true})),
 importArchive:(file:File,name:string,task_type:TaskType,format:string,protocol:Protocol)=>{const form=new FormData();form.append('file',file);form.append('name',name);form.append('task_type',task_type);form.append('protocol',protocol);return request<unknown>(`/api/datasets/import/${format}`,{method:'POST',body:form});},
 quality:(id:string)=>request<unknown>(`/api/datasets/${id}/quality/report`),
 validate:(id:string)=>request<unknown>(`/api/datasets/${id}/validate`,{method:'POST'}),
 exportToLocal:(id:string,options:{directory:string;format:string;scope:string;class_mode:string})=>request<{path:string}>(`/api/datasets/${id}/export/local`,json(options)),
 saveTime:(id:string,image:string,expected_version:number,annotation_seconds:number)=>request<{review:Review;version:number}>(`/api/datasets/${id}/images/${image}/review`,json({expected_version,review:{annotation_seconds}},'PATCH')),
 doubleReview:(id:string,image:string,reviewer:string,annotations:unknown[],expected_version:number)=>request<{review:Review;version:number;result:Record<string,unknown>}>(`/api/datasets/${id}/images/${image}/double-review`,json({reviewer,annotations,expected_version})),
 review:(id:string,image:string)=>request<{review:Review;version:number;rois:unknown[]}>(`/api/datasets/${id}/images/${image}/review`),
 sample:(id:string)=>request<{image_ids:string[]}>(`/api/datasets/${id}/review-sample`),
};
