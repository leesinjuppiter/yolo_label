// @vitest-environment jsdom
import {act} from 'react';
import {createRoot,type Root} from 'react-dom/client';
import {afterEach,beforeEach,describe,expect,it,vi} from 'vitest';
import App from './App';
import type {Annotation} from './types';
import type {AnnotationDraft} from './annotation/AnnotationCanvas';
import {api} from './api/client';

vi.mock('./annotation/AnnotationCanvas',()=>({
 AnnotationCanvas:({annotations,onChange}:{annotations:Annotation[];onChange:(a:AnnotationDraft[])=>void})=>{
  const drafts=annotations.map(a=>({...a,bbox:a.bbox??undefined,obb:a.obb??undefined,polygon:a.polygon??undefined}));
  return <div>画布
   <button onClick={()=>onChange([...drafts,{id:'draft-new',type:'polygon',class_id:'c',polygon:[[53,10],[60,11],[59,28]],source:'manual'}])}>模拟新增轮廓</button>
   <button onClick={()=>onChange(drafts.filter(a=>a.type==='obb'))}>模拟画布更新</button>
   <button onClick={()=>onChange(drafts.map(a=>a.type==='polygon'?{...a,type:'obb',polygon:undefined,obb:{cx:10,cy:5,width:20,height:10,angle:0},attributes:{...a.attributes,original_polygon:a.polygon,reconstructed_from:'clipped_obb',clipped_quadrilateral:false,segmentation_ground_truth:false}}:a))}>模拟显式重建</button>
   <button onClick={()=>onChange(drafts.map(a=>a.obb?{...a,obb:{...a.obb,angle:a.obb.angle+.1}}:a))}>模拟角度微调</button>
  </div>;
 }
}));
vi.mock('./api/client',()=>({apiUrl:(s:string)=>s,api:{listDatasets:vi.fn(),updateDataset:vi.fn(),deleteDataset:vi.fn(),listClasses:vi.fn(),updateClass:vi.fn(),listImages:vi.fn(),annotations:vi.fn(),review:vi.fn(),quality:vi.fn(),save:vi.fn(),saveTime:vi.fn(),sample:vi.fn(),doubleReview:vi.fn(),createDataset:vi.fn(),importArchive:vi.fn(),exportToLocal:vi.fn()}}));
const dataset={id:'ds',name:'测试任务',protocol:'claw_capsule_v2',task_type:'obb',image_count:1,class_count:1,annotated_image_count:0,state_counts:{negative:1},description:null};
const image={id:'im',file_name:'coal.jpg',file_url:'/image',width:100,height:80,status:'negative',split:'train',review:{label_state:'negative' as const,foreign_reviewed:true,negative:true,roi_reviewed:false,reviewer:'甲'},version:1};
let root:Root,container:HTMLDivElement;
(globalThis as typeof globalThis&{IS_REACT_ACT_ENVIRONMENT?:boolean}).IS_REACT_ACT_ENVIRONMENT=true;
async function click(text:string){const button=Array.from(container.querySelectorAll('button')).find(b=>b.textContent?.includes(text));expect(button,`找到按钮 ${text}`).toBeTruthy();await act(async()=>{button!.click();});return button!;}
beforeEach(()=>{vi.clearAllMocks();vi.mocked(api.listDatasets).mockResolvedValue([dataset as never]);vi.mocked(api.listClasses).mockResolvedValue([{id:'c',name:'foreign',class_index:0,color:'#ffaa00'}]);vi.mocked(api.listImages).mockResolvedValue([image as never]);vi.mocked(api.annotations).mockResolvedValue([]);vi.mocked(api.review).mockResolvedValue({review:image.review,version:7,rois:[]});vi.mocked(api.quality).mockResolvedValue({class_distribution:[]});vi.mocked(api.save).mockResolvedValue([]);vi.mocked(api.saveTime).mockResolvedValue({review:image.review,version:8});vi.mocked(api.sample).mockResolvedValue({image_ids:['im']});vi.mocked(api.doubleReview).mockResolvedValue({review:image.review,version:8,result:{passed:true,threshold:.85}});container=document.createElement('div');document.body.append(container);root=createRoot(container);});
afterEach(()=>{act(()=>root.unmount());container.remove();});
async function changeSelect(el:HTMLSelectElement,value:string){await act(async()=>{Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value')!.set!.call(el,value);el.dispatchEvent(new Event('change',{bubbles:true}));});}
async function inputText(el:HTMLInputElement,value:string){await act(async()=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value')!.set!.call(el,value);el.dispatchEvent(new Event('input',{bubbles:true}));});}
async function open(){await act(async()=>root.render(<App/>));await click('打开数据集');}
async function pressKey(key:string,modifiers:KeyboardEventInit={}){
 await act(async()=>document.activeElement!.dispatchEvent(new KeyboardEvent('keydown',{key,bubbles:true,cancelable:true,...modifiers})));
}
async function openMiddleImage(){
 const images=['previous.jpg','coal.jpg','next.jpg'].map((file_name,index)=>({...image,id:`frame-${index}`,file_name}));
 vi.mocked(api.listImages).mockResolvedValue(images as never);
 await open();await click('coal.jpg');
}
describe('任务标注流程',()=>{
 it('filters dataset cards and totals by task type and shows an empty result',async()=>{
  const obb={...dataset,id:'chs_v3_train',name:'旋转框集',image_count:12};
  const segment={...dataset,id:'segment',name:'分割集',task_type:'segment',image_count:23};
  const legacy={...dataset,id:'legacy',name:'旧旋转框集',image_count:4};
  vi.mocked(api.listDatasets).mockResolvedValue([obb,segment,legacy] as never);
  await act(async()=>root.render(<App/>));
  const filter=container.querySelector<HTMLSelectElement>('[aria-label="数据集类型筛选"]')!;
  const cards=()=>Array.from(container.querySelectorAll('.dataset-card h2'),h=>h.textContent);
  const totals=()=>Array.from(container.querySelectorAll('.stats strong'),h=>h.textContent).slice(0,2);
  expect(cards()).toEqual(['旋转框集','分割集']);
  await changeSelect(filter,'segment');
  expect(cards()).toEqual(['分割集']);expect(totals()).toEqual(['1','23']);
  await changeSelect(filter,'obb');
  expect(cards()).toEqual(['旋转框集']);
  await click('显示旧数据集');
  expect(cards()).toEqual(['旋转框集','旧旋转框集']);expect(totals()).toEqual(['2','16']);
  await changeSelect(filter,'');expect(cards()).toEqual(['旋转框集','分割集','旧旋转框集']);
  vi.mocked(api.listDatasets).mockResolvedValue([obb] as never);
  await click('数据集管理');
  await changeSelect(filter,'segment');
  expect(cards()).toEqual([]);expect(totals()).toEqual(['0','0']);
  expect(container.querySelector('.empty')?.textContent).toContain('没有符合');
 });
 describe('实例分割轮廓关联',()=>{
  const contour=(id:string,x:number)=>({
   id,instance_id:'instance-'+id,class_id:'c',type:'polygon',kind:'foreign',source:'manual',occluded:false,
   polygon:[[x,10],[x+12,10],[x+12,28],[x,28]],attributes:{origin:id}
  });
  beforeEach(()=>{
   vi.mocked(api.listDatasets).mockResolvedValue([{...dataset,task_type:'segment'} as never]);
   vi.mocked(api.listClasses).mockResolvedValue([
    {id:'c',name:'foreign',class_index:0,color:'#ffaa00',default_kind:'foreign'},
    {id:'m',name:'surrounding_material',class_index:1,color:'#ffee00',default_kind:'material'}
   ]);
   vi.mocked(api.annotations).mockResolvedValue([contour('a',2),contour('b',30),contour('c',60)] as never);
  });
  const choice=(index:number)=>container.querySelectorAll<HTMLInputElement>('.link-choice input')[index-1];
  const check=async(index:number)=>act(async()=>choice(index).click());
  const linked=()=>container.querySelectorAll('.linked-instance .shape-row');
  const saved=()=>vi.mocked(api.save).mock.calls[0][2] as Annotation[];
  it('keeps the existing append control safe for unsaved polygons and locked guide references',async()=>{
   vi.mocked(api.annotations).mockResolvedValue([
    {...contour('draft-parent',1),instance_id:undefined},
    contour('b',30),{...contour('b',30),type:'obb',id:'guide',attributes:{sam3_guide:true}}
   ] as never);
   await open();await click('coal.jpg');
   await click('2. foreign');expect((await click('为此实例补画关联轮廓')).disabled).toBe(true);
   await click('1. foreign');await click('为此实例补画关联轮廓');
   await click('模拟新增轮廓');expect(linked()).toHaveLength(2);
   expect(container.textContent).not.toContain('新绘制的轮廓将关联实例');
   await click('保存 Ctrl+S');
   const parts=saved().filter(a=>a.type==='polygon'&&a.id.startsWith('draft-'));
   expect(parts).toHaveLength(2);expect(parts[0].instance_id).toBeTruthy();
   expect(parts[0].instance_id).not.toContain('draft-');
   expect(parts[1].instance_id).toBe(parts[0].instance_id);
   expect(parts.every(a=>a.occluded)).toBe(true);
  });
  it('links three contours in one undo step and keeps per-part geometry and IDs',async()=>{
   await open();await click('coal.jpg');await click('关联');
   await check(2);await check(1);await check(3);
   await click('保存 Ctrl+S');expect(api.save).not.toHaveBeenCalled();
   await click('关联为同一实例');expect(linked()).toHaveLength(3);
   await click('撤销');expect(linked()).toHaveLength(0);expect(container.querySelector('.dirty')).toBeNull();
   await click('重做');expect(linked()).toHaveLength(3);
   await click('保存 Ctrl+S');
   expect(saved()).toMatchObject([contour('a',2),contour('b',30),contour('c',60)].map(a=>({...a,instance_id:'instance-b',occluded:true})));
   expect(vi.mocked(api.save).mock.calls[0][4]).toMatchObject({segmentation_reviewed:false,label_state:'pending_foreign'});
  });
  it('disallows different classes, kinds, ignored, low visibility and guide-bound shapes without touching drafts',async()=>{
   vi.mocked(api.annotations).mockResolvedValue([
    contour('a',1),{...contour('b',14),class_id:'m'},{...contour('c',27),kind:'material'},
    {...contour('d',40),ignore:true},{...contour('e',53),visible_fraction:.29},
    contour('f',66),{...contour('f',66),type:'obb',id:'guide',attributes:{sam3_guide:true}},
    {...contour('g',79),attributes:{original_type:'obb'}}
   ] as never);
   await open();await click('coal.jpg');await click('关联');await check(1);
   for(const index of [2,3,4,5,6,7])expect(choice(index).disabled).toBe(true);
   expect((await click('关联为同一实例')).disabled).toBe(true);
   await click('取消关联选择');expect(container.querySelector('.dirty')).toBeNull();
   await click('关联');expect(choice(1).checked).toBe(false);await pressKey('Escape');
   expect(container.querySelectorAll('.shape-row')).toHaveLength(7);
  });
  it('links unsaved material parts, expands, edits, deletes one part, undoes, and unlinks',async()=>{
   vi.mocked(api.annotations).mockResolvedValue(['a','b','c'].map((id,i)=>({
    ...contour('draft-'+id,i*24),instance_id:undefined,kind:'material',class_id:'m'
   })) as never);
   await open();await click('coal.jpg');await click('关联');await check(1);await check(2);await click('关联为同一实例');
   await click('2 个轮廓');expect(linked()).toHaveLength(0);
   await click('2 个轮廓');expect(linked()).toHaveLength(2);
   await act(async()=>container.querySelector<HTMLButtonElement>('[aria-label="删除标注 1.2"]')!.click());
   expect(container.querySelectorAll('.shape-row')).toHaveLength(2);expect(linked()).toHaveLength(0);
   await click('撤销');expect(linked()).toHaveLength(2);
   await click('解除关联');expect(linked()).toHaveLength(0);
   await click('保存 Ctrl+S');
   expect(saved().map(a=>a.id)).toEqual(['draft-a','draft-b','draft-c']);
   expect(saved()[0].instance_id).toBeTruthy();expect(saved()[1].instance_id).toBeTruthy();
   expect(saved()[0].instance_id).not.toBe(saved()[1].instance_id);
  });
  it('merges a whole group with one more contour, synchronizes category and clears occlusion for all parts',async()=>{
   await open();await click('coal.jpg');await click('关联');await check(1);await check(2);await click('关联为同一实例');
   await click('关联');await check(1);await check(2);await click('关联为同一实例');
   expect(linked()).toHaveLength(3);
   await changeSelect(container.querySelector<HTMLSelectElement>('.properties fieldset select')!,'m');
   await act(async()=>container.querySelector<HTMLInputElement>('.properties fieldset input[type=checkbox]')!.click());
   await click('保存 Ctrl+S');
   expect(saved()).toHaveLength(3);
   for(const a of saved())expect(a).toMatchObject({instance_id:'instance-a',class_id:'m',kind:'material',occluded:false});
  });
 });
 it('edits only the selected description, preserves counts and supports cancel, retry and clear',async()=>{
  const original={...dataset,description:'原说明'};
  vi.mocked(api.listDatasets).mockResolvedValue([original,{...dataset,id:'other',name:'另一数据集',description:'保留'}] as never);
  vi.mocked(api.updateDataset).mockRejectedValueOnce(new Error('保存失败'))
   .mockResolvedValueOnce({...dataset,description:'第一行\n第二行',state_counts:{}} as never)
   .mockResolvedValueOnce({...dataset,state_counts:{}} as never);
  await act(async()=>root.render(<App/>));
  const field=()=>container.querySelector<HTMLTextAreaElement>('.description-editor textarea')!;
  async function write(value:string){
   await act(async()=>{
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value')!.set!.call(field(),value);
    field().dispatchEvent(new Event('input',{bubbles:true}));
   });
  }
  await click('编辑描述');
  expect(field().value).toBe('原说明');expect(field().maxLength).toBe(2000);
  await write('放弃修改');await click('取消');expect(api.updateDataset).not.toHaveBeenCalled();
  await click('编辑描述');expect(field().value).toBe('原说明');
  await write('第一行\n第二行');await click('保存描述');
  expect(container.querySelector('[role="alert"]')?.textContent).toBe('保存失败');
  expect(field().value).toBe('第一行\n第二行');
  await click('保存描述');
  expect(api.updateDataset).toHaveBeenLastCalledWith('ds',{description:'第一行\n第二行'});
  const cards=container.querySelectorAll('.dataset-card');
  expect(cards[0].querySelector('p')?.textContent).toBe('第一行\n第二行');
  expect(cards[0].textContent).toContain('阴性 1');
  await click('编辑描述');await write('   ');await click('保存描述');
  expect(api.updateDataset).toHaveBeenLastCalledWith('ds',{description:null});
  expect(cards[0].querySelector('p')?.textContent).toBe('暂无描述');
  expect(cards[1].querySelector('p')?.textContent).toBe('保留');
 });
 it.each([['D','previous.jpg'],['d','previous.jpg'],['F','next.jpg'],['f','next.jpg']])('navigates with %s and stops at the end of the queue',async(key,filename)=>{
  await openMiddleImage();
  await pressKey(key);
  expect(container.querySelector('.workbench-head strong')?.textContent).toBe(filename);
  vi.mocked(api.annotations).mockClear();
  await pressKey(key);
  expect(api.annotations).not.toHaveBeenCalled();
 });
 it('ignores image shortcuts while editing or using Ctrl, Alt or Meta',async()=>{
  await openMiddleImage();
  vi.mocked(api.annotations).mockClear();
  const editor=document.createElement('div');
  editor.setAttribute('contenteditable','true');
  const child=editor.appendChild(document.createElement('span'));
  child.tabIndex=0;
  container.append(editor);
  for(const field of [container.querySelector<HTMLInputElement>('[aria-label="搜索图片"]')!,container.querySelector('textarea')!,container.querySelector('select')!,child]){
   field.focus();
   expect(document.activeElement).toBe(field);
   await pressKey('d');await pressKey('f');
   field.blur();
  }
  for(const modifiers of [{ctrlKey:true},{altKey:true},{metaKey:true}]){
   await pressKey('d',modifiers);await pressKey('f',modifiers);
  }
  expect(api.annotations).not.toHaveBeenCalled();
  expect(container.querySelector('.workbench-head strong')?.textContent).toBe('coal.jpg');
 });
 it('shows class names and synchronizes chips, dropdown, thumbnails and the saved image list',async()=>{
  const tagged={...image,class_ids:['c']};
  const plain={...image,id:'empty',file_name:'empty.jpg',class_ids:[]};
  vi.mocked(api.listImages).mockResolvedValueOnce([tagged,plain] as never)
   .mockResolvedValue([{...tagged,class_ids:[]},plain] as never);
  await open();
  const chip=()=>container.querySelector<HTMLButtonElement>('.class-filter-button')!;
  const select=()=>container.querySelector<HTMLSelectElement>('[aria-label="按类别筛选图片"]')!;
  expect(chip().textContent).toContain('0 · foreign');
  expect(container.querySelector('.image-card')?.textContent).toContain('foreign');
  await act(async()=>chip().click());
  expect(select().value).toBe('c');
  expect(container.querySelectorAll('.image-card')).toHaveLength(1);
  await changeSelect(select(),'');
  expect(chip().getAttribute('aria-pressed')).toBe('false');
  expect(container.querySelectorAll('.image-card')).toHaveLength(2);
  await changeSelect(select(),'c');
  await click('coal.jpg');
  expect(container.querySelector('.rail-item')?.textContent).toContain('foreign');
  await click('保存 Ctrl+S');
  await click('返回数据集');
  expect(select().value).toBe('c');
  expect(container.querySelectorAll('.image-card')).toHaveLength(0);
  await click('清除类别筛选');
  expect(container.querySelectorAll('.image-card')).toHaveLength(2);
 });
 it('keeps class names and images visible when an older server omits class_ids',async()=>{
  await open();
  expect(container.querySelector('.class-chips')?.textContent).toContain('0 · foreign');
  expect(container.querySelector<HTMLButtonElement>('.class-filter-button')?.disabled).toBe(true);
  expect(container.querySelector<HTMLSelectElement>('[aria-label="按类别筛选图片"]')?.disabled).toBe(true);
  expect(container.textContent).toContain('请重启后端');
  expect(container.querySelectorAll('.image-card')).toHaveLength(1);
 });
 it('edits a class name and color using the existing id and index',async()=>{
  vi.mocked(api.updateClass).mockResolvedValue({id:'c',class_index:0,name:'锚杆',color:'#345678',default_kind:'foreign'});
  await open();await click('编辑');
  const modal=container.querySelector('[role="dialog"]')!;
  const name=modal.querySelector<HTMLInputElement>('input:not([type=color])')!;
  const color=modal.querySelector<HTMLInputElement>('input[type=color]')!;
  expect([name.value,color.value]).toEqual(['foreign','#ffaa00']);
  await inputText(name,'锚杆');
  await inputText(color,'#345678');
  await click('保存类别');
  expect(api.updateClass).toHaveBeenCalledWith('ds','c','锚杆','#345678');
  expect(container.querySelector('.class-chips')?.textContent).toContain('0 · 锚杆');
  expect(container.querySelector('[role="dialog"]')).toBeNull();
  await click('coal.jpg');
  expect(container.querySelector<HTMLSelectElement>('.canvas-settings select')?.selectedOptions[0]?.textContent).toBe('锚杆');
  expect(container.querySelectorAll<HTMLSelectElement>('.canvas-settings select')[1].value).toBe('foreign');
 });
 it('deletes a dataset only after a matching name and an explicit second click',async()=>{
  const other={...dataset,id:'other',name:'保留数据集'};
  vi.mocked(api.listDatasets).mockResolvedValue([dataset,other] as never);
  vi.mocked(api.deleteDataset).mockResolvedValue(undefined);
  await open();await click('删除数据集');
  let modal=container.querySelector('[role="alertdialog"]')!;
  expect(modal.textContent).toContain(dataset.name);
  expect(modal.querySelector<HTMLButtonElement>('.confirm')?.disabled).toBe(true);
  await inputText(modal.querySelector('input')!,'错误名称');
  expect(modal.querySelector<HTMLButtonElement>('.confirm')?.disabled).toBe(true);
  await inputText(modal.querySelector('input')!,dataset.name);
  await click('取消');
  expect(api.deleteDataset).not.toHaveBeenCalled();
  await click('删除数据集');
  modal=container.querySelector('[role="alertdialog"]')!;
  expect(modal.querySelector('input')?.value).toBe('');
  await inputText(modal.querySelector('input')!,dataset.name);
  expect(api.deleteDataset).not.toHaveBeenCalled();
  await click('确认删除');
  expect(api.deleteDataset).toHaveBeenCalledTimes(1);
  expect(api.deleteDataset).toHaveBeenCalledWith(dataset.id,dataset.name);
  expect(container.querySelector('[role="alertdialog"]')).toBeNull();
  expect(Array.from(container.querySelectorAll('.dataset-card h2'),item=>item.textContent)).toEqual([other.name]);
 });
 it('loads the live revision before saving a confirmed negative with no boxes',async()=>{await open();await click('coal.jpg');await click('保存 Ctrl+S');expect(api.save).toHaveBeenCalledWith('ds','im',[],7,expect.objectContaining({label_state:'negative',negative:true,foreign_reviewed:true}));});
 it('submits an independent second review without overwriting primary annotations',async()=>{await open();await click('10% 复核抽样');await click('coal.jpg');const save=Array.from(container.querySelectorAll('button')).find(b=>b.textContent?.includes('保存 Ctrl+S'));expect(save?.disabled).toBe(true);const input=container.querySelector<HTMLInputElement>('[placeholder="同一人需满 24h，不同人随时可交"]')!;await act(async()=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value')!.set!.call(input,'乙');input.dispatchEvent(new Event('input',{bubbles:true}));});await click('提交复核');expect(api.doubleReview).toHaveBeenCalledWith('ds','im','乙',[],7);expect(api.save).not.toHaveBeenCalled();expect(container.textContent).toContain('双人复核一致性通过');});
 it('saves both mapped and archived exports to the specified directory without a download link',async()=>{
  const directory=String.raw`D:\数据集导出`;
  const path=directory+String.raw`\test.zip`;
  vi.mocked(api.exportToLocal).mockResolvedValue({path});
  await open();await click('导出数据集');
  const scope=Array.from(container.querySelectorAll('select')).find(s=>Array.from(s.options).some(o=>o.value==='archive'))!;
  expect(Array.from(scope.options).map(o=>o.value)).toEqual(['foreign','obb','archive']);
  const mode=container.querySelector<HTMLSelectElement>('[aria-label="导出类别"]')!;
  const destination=container.querySelector<HTMLInputElement>('.modal input')!;
  expect(container.querySelector<HTMLButtonElement>('.modal button[type="submit"]')?.disabled).toBe(true);
  await inputText(destination,directory);
  await changeSelect(mode,'merged_foreign');await click('导出到本地');
  expect(api.exportToLocal).toHaveBeenLastCalledWith('ds',{directory,scope:'foreign',format:'yolo',class_mode:'merged_foreign'});
  expect(container.querySelector<HTMLInputElement>('.modal input[readonly]')?.value).toBe(path);
  expect(container.querySelector('.modal a')).toBeNull();
  await changeSelect(scope,'archive');expect(mode.disabled).toBe(true);await click('导出到本地');
  expect(api.exportToLocal).toHaveBeenLastCalledWith('ds',{directory,scope:'archive',format:'yolo',class_mode:'detailed'});
 });
 it('offers COCO local export only for a segmentation dataset and shows errors in the dialog',async()=>{
  vi.mocked(api.listDatasets).mockResolvedValue([{...dataset,task_type:'segment'} as never]);
  vi.mocked(api.exportToLocal).mockRejectedValue(new Error('该本机目录不存在'));
  await open();await click('导出数据集');
  const selects=Array.from(container.querySelectorAll<HTMLSelectElement>('.modal select'));
  expect(Array.from(selects[0].options).map(o=>o.value)).toEqual(['segment','archive']);
  await changeSelect(selects[1],'coco');
  const directory=String.raw`D:\不存在`;
  await inputText(container.querySelector<HTMLInputElement>('.modal input')!,directory);
  await click('导出到本地');
  expect(api.exportToLocal).toHaveBeenCalledWith('ds',{directory,scope:'segment',format:'coco',class_mode:'detailed'});
  expect(container.querySelector('.modal [role="alert"]')?.textContent).toBe('该本机目录不存在');
 });
 it('paginates 24 images and follows next-image navigation across thumbnail pages while preserving filters',async()=>{const images=Array.from({length:25},(_,i)=>({...image,id:`im${i+1}`,file_name:`coal-${i+1}.jpg`}));vi.mocked(api.listImages).mockResolvedValue(images as never);await open();expect(container.querySelectorAll('.image-card')).toHaveLength(24);await click('coal-24.jpg');expect(container.querySelectorAll('.rail-item')).toHaveLength(24);const query=container.querySelector<HTMLInputElement>('[aria-label="搜索图片"]')!;await inputText(query,'coal-');await click('下一张');expect(container.querySelector('.workbench-head')?.textContent).toContain('coal-25.jpg');expect(container.querySelectorAll('.rail-item')).toHaveLength(1);expect(container.querySelector('.rail-item.active')?.textContent).toContain('coal-25.jpg');expect(container.querySelector<HTMLInputElement>('[aria-label="搜索图片"]')?.value).toBe('coal-');await click('返回数据集');expect(container.querySelectorAll('.image-card')).toHaveLength(1);expect(container.querySelector('.pagination')?.textContent).toContain('第 2 / 2 页');});
 it('preserves read-only historical geometry through canvas updates and ordinary save',async()=>{const ref={id:'legacy',instance_id:'legacy',class_id:'c',type:'polygon',polygon:[[0,0],[20,0],[20,10],[0,5]],obb:null,bbox:null,source:'imported',kind:'foreign',attributes:{original_type:'obb',original_points:[[0,0],[20,0],[20,10],[0,5]],segmentation_ground_truth:false},label:'foreign',color:'#ffaa00'};vi.mocked(api.annotations).mockResolvedValue([ref] as never);await open();await click('coal.jpg');await click('模拟画布更新');await click('保存 Ctrl+S');expect(api.save).toHaveBeenCalledWith('ds','im',[expect.objectContaining({id:'legacy',polygon:ref.polygon,attributes:ref.attributes})],7,expect.anything());});
 it('undoes angle edits together with automatic review invalidation while retaining explicit notes',async()=>{const ann={id:'a',instance_id:'one',class_id:'c',type:'obb',polygon:null,obb:{cx:50,cy:40,width:20,height:10,angle:0},bbox:null,source:'manual',kind:'foreign',label:'foreign',color:'#ffaa00'};const originalReview={label_state:'capsule_ready' as const,foreign_reviewed:true,negative:false,roi_reviewed:true,segmentation_reviewed:false,reviewer:'甲',note:''};vi.mocked(api.annotations).mockResolvedValue([ann] as never);vi.mocked(api.review).mockResolvedValue({review:originalReview,version:7,rois:[]});await open();await click('coal.jpg');expect(container.querySelector('.dirty')).toBeNull();await click('模拟角度微调');expect(container.querySelector('.dirty')).not.toBeNull();await click('撤销');expect(container.querySelector('.dirty')).toBeNull();await click('重做');expect(container.querySelector('.dirty')).not.toBeNull();await click('撤销');expect(container.querySelector('.dirty')).toBeNull();await click('模拟角度微调');const note=container.querySelector('textarea')!;await act(async()=>{Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value')!.set!.call(note,'人工补充备注');note.dispatchEvent(new Event('input',{bubbles:true}));});await click('撤销');expect(note.value).toBe('人工补充备注');await click('保存 Ctrl+S');expect(api.save).toHaveBeenCalledWith('ds','im',[expect.objectContaining({obb:ann.obb})],7,expect.objectContaining({...originalReview,note:'人工补充备注'}));});
 it('accepts explicit clipped OBB rebuilding and shows pending class confirmation',async()=>{const points=[[0,0],[20,0],[20,10],[0,5]];const ref={id:'legacy',instance_id:'legacy',class_id:'c',type:'polygon',polygon:points,obb:null,bbox:null,source:'imported',kind:'foreign',attributes:{original_type:'obb',original_points:points,segmentation_ground_truth:false,class_recovery:{confirmation_pending:true}},label:'foreign',color:'#ffaa00'};vi.mocked(api.annotations).mockResolvedValue([ref] as never);await open();await click('coal.jpg');expect(container.textContent).toContain('类别待确认');await click('模拟显式重建');await click('保存 Ctrl+S');expect(api.save).toHaveBeenCalledWith('ds','im',[expect.objectContaining({id:'legacy',type:'obb',attributes:expect.objectContaining({reconstructed_from:'clipped_obb',original_polygon:points})})],7,expect.anything());});
 it('can collapse and restore each sidebar without leaving the image',async()=>{await open();await click('coal.jpg');await click('收起图片栏');expect(container.querySelector('.workbench-body')?.classList.contains('rail-collapsed')).toBe(true);await click('收起属性栏');expect(container.querySelector('.workbench-body')?.classList.contains('properties-collapsed')).toBe(true);await click('展开图片栏');expect(container.querySelector('.workbench-body')?.classList.contains('rail-collapsed')).toBe(false);await click('展开属性栏');expect(container.querySelector('.workbench-body')?.classList.contains('properties-collapsed')).toBe(false);expect(container.querySelector('.workbench-head')?.textContent).toContain('coal.jpg');});
 it('shows only OBB and segment task creation and excludes COCO from OBB import',async()=>{await act(async()=>root.render(<App/>));await click('导入数据集');const task=container.querySelector<HTMLSelectElement>('[aria-label="标注任务"]')!;expect(Array.from(task.options).map(o=>o.value)).toEqual(['obb','segment']);const format=Array.from(container.querySelectorAll<HTMLSelectElement>('.modal select')).find(s=>Array.from(s.options).some(o=>o.value==='yolo'))!;expect(Array.from(format.options).map(o=>o.value)).toEqual(['yolo']);await changeSelect(task,'segment');expect(Array.from(format.options).map(o=>o.value)).toEqual(['yolo','coco']);});
 it('shows segmentation review controls only in segment datasets',async()=>{
  await open();await click('coal.jpg');
  expect(container.querySelector('.properties')?.textContent).not.toContain('分割轮廓已复核');
  expect(Array.from(container.querySelector<HTMLSelectElement>('[aria-label="复核状态筛选"]')!.options).some(o=>o.value==='segment')).toBe(false);
  vi.mocked(api.listDatasets).mockResolvedValue([{...dataset,task_type:'segment'} as never]);
  await click('数据集管理');await open();await click('coal.jpg');
  expect(container.querySelector('.properties')?.textContent).toContain('分割轮廓已复核');
  expect(Array.from(container.querySelector<HTMLSelectElement>('[aria-label="复核状态筛选"]')!.options).some(o=>o.value==='segment')).toBe(true);
 });
 it('updates linked contours as one instance while submitting the original guide unchanged',async()=>{
  vi.mocked(api.listDatasets).mockResolvedValue([{...dataset,task_type:'segment'} as never]);
  vi.mocked(api.listClasses).mockResolvedValue([
   {id:'c',name:'foreign',class_index:0,color:'#ffaa00',default_kind:'foreign'},
   {id:'m',name:'surrounding_material',class_index:1,color:'#ffee00',default_kind:'material'}
  ]);
  const guide={id:'g',instance_id:'one',class_id:'c',type:'obb',kind:'foreign',obb:{cx:40,cy:30,width:40,height:12,angle:0},attributes:{sam3_guide:true}};
  const polygon={...guide,id:'p',type:'polygon',polygon:[[20,24],[60,24],[59,36],[21,36]],attributes:{sam3_guide_id:'g'}};
  vi.mocked(api.annotations).mockResolvedValue([guide,polygon,{...polygon,id:'linked'},{...polygon,id:'other',instance_id:'two',attributes:{}}] as never);
  await open();await click('coal.jpg');
  expect(container.querySelectorAll('.shape-row')).toHaveLength(3);
  await act(async()=>container.querySelector<HTMLButtonElement>('.shape-row button')!.click());
  await changeSelect(container.querySelector<HTMLSelectElement>('.properties fieldset select')!,'m');
  await click('撤销');expect(container.querySelectorAll('.shape-row b')[1].textContent).toContain('foreign');
  await click('重做');await click('保存 Ctrl+S');
  expect(api.save).toHaveBeenCalledWith('ds','im',[
   expect.objectContaining(guide),
   expect.objectContaining({id:'p',class_id:'m',kind:'material'}),
   expect.objectContaining({id:'linked',class_id:'m',kind:'material'}),
   expect.objectContaining({id:'other',class_id:'c',kind:'foreign'})
  ],7,expect.anything());
 });
 it('enforces 29px min long side and material kind when changing a foreign box to surrounding_material',async()=>{
  const foreignClass={id:'c-foreign',name:'rockbolt',color:'#ef4444',class_index:0,default_kind:'foreign' as const};
  const materialClass={id:'c-mat',name:'surrounding_material',color:'#22c55e',class_index:1,default_kind:'material' as const};
  vi.mocked(api.listClasses).mockResolvedValue([foreignClass,materialClass]);
  vi.mocked(api.annotations).mockResolvedValue([{id:'f1',instance_id:'f1',class_id:'c-foreign',type:'obb',obb:{cx:100,cy:100,width:15,height:12,angle:0},polygon:null,bbox:null,source:'manual',kind:'foreign',label:'rockbolt',color:'#ef4444'}] as never);
  await open();await click('coal.jpg');
  const itemBtn=Array.from(container.querySelectorAll('.shape-row button')).find(b=>b.textContent?.includes('rockbolt')) as HTMLButtonElement;
  await act(async()=>itemBtn.click());
  const propClassSelect=Array.from(container.querySelectorAll<HTMLSelectElement>('.properties fieldset select'))[0];
  await changeSelect(propClassSelect,'c-mat');
  await click('保存 Ctrl+S');
  expect(api.save).toHaveBeenCalledWith('ds','im',[expect.objectContaining({class_id:'c-mat',kind:'material',obb:expect.objectContaining({width:29,height:12})})],7,expect.anything());
 });
 it('automatically advances to the next image after saving when auto-next is enabled',async()=>{
  try{localStorage.removeItem('label.autoNextAfterSave');}catch{}
  const im1={...image,id:'im1',file_name:'frame-1.jpg'};
  const im2={...image,id:'im2',file_name:'frame-2.jpg'};
  vi.mocked(api.listImages).mockResolvedValue([im1,im2] as never);
  await open();await click('frame-1.jpg');
  const toggle=Array.from(container.querySelectorAll('label')).find(l=>l.textContent?.includes('保存后自动下一张'))?.querySelector('input') as HTMLInputElement;
  expect(toggle.checked).toBe(false);
  await act(async()=>{toggle.click();});
  expect(toggle.checked).toBe(true);

  await click('保存 Ctrl+S');
  expect(api.save).toHaveBeenCalledWith('ds','im1',[],7,expect.anything());
  expect(container.querySelector('.workbench-head')?.textContent).toContain('frame-2.jpg');
  expect(container.textContent).toContain('已自动切换至下一张');

  await click('保存 Ctrl+S');
  expect(api.save).toHaveBeenCalledWith('ds','im2',[],7,expect.anything());
  expect(container.querySelector('.workbench-head')?.textContent).toContain('frame-2.jpg');
  expect(container.textContent).toContain('已是当前队列最后一张');
  try{localStorage.removeItem('label.autoNextAfterSave');}catch{}
 });
 it('switches 4-state radio controls without 0.5L UI and enforces foreign presence rules',async()=>{
  const foreignClass={id:'c-foreign',name:'rockbolt',color:'#ef4444',class_index:0,default_kind:'foreign' as const};
  vi.mocked(api.listClasses).mockResolvedValue([foreignClass]);
  vi.mocked(api.annotations).mockResolvedValue([{id:'f1',instance_id:'f1',class_id:'c-foreign',type:'obb',obb:{cx:100,cy:100,width:60,height:15,angle:0},polygon:null,bbox:null,source:'manual',kind:'foreign',label:'rockbolt',color:'#ef4444'}] as never);
  vi.mocked(api.review).mockResolvedValue({review:{label_state:'pending_capsule',foreign_reviewed:true,negative:false,roi_reviewed:false},version:7,rois:[]});
  await open();await click('coal.jpg');
  expect(container.textContent).not.toContain('0.5L');
  const radios=Array.from(container.querySelectorAll<HTMLButtonElement>('[role="radiogroup"] button'));
  expect(radios.map(b=>b.textContent)).toEqual(['待异物复核','无异物','待胶囊精标','胶囊精标完成']);
  expect(radios[1].disabled).toBe(true);
  expect(radios[3].disabled).toBe(false);
  await act(async()=>{radios[3].click();});
  await click('保存 Ctrl+S');
  expect(api.save).toHaveBeenCalledWith('ds','im',expect.anything(),7,expect.objectContaining({label_state:'capsule_ready',roi_reviewed:true,foreign_reviewed:true,negative:false}));
 });

});
