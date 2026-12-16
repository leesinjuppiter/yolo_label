import type {OBB,Protocol} from '../types';

type Point=[number,number];
type RegionAnnotation={id?:string;instance_id?:string;class_id?:string;kind?:string;type?:string;ignore?:boolean;obb?:OBB|null;polygon?:Point[]|null;attributes?:Record<string,unknown>};

export const MM_PER_PX=0.949;
export const SAFE_MM=50;
export const RSAFE_PX=SAFE_MM/MM_PER_PX;
export const HALF_CLAW_WIDTH_PX=50/MM_PER_PX;
export const WIDTH_MM_PER_PX=0.975;
export const KNOWN_FOREIGN_CLASSES=new Set(['rockbolt','mesh','stick','board','cap','bottle']);
export const UNKNOWN_BOUND=210;
export const SQUARE_AR=1.3;
export const CROP_MARGIN=0.2;

export interface BoxRect{x:number;y:number;width:number;height:number;}
export interface CapsuleRoi{
 shape:'capsule';
 cx:number;
 cy:number;
 angle:number;
 width:number;
 height:number;
 ds:number;
 dl:number;
 r:number;
 tier:number|null;
 span_mm:number|null;
 mode:'slide'|'rotate'|'unknown_bound';
 class_name:string;
 bbox:BoxRect;
 crop_box:BoxRect;
}

export type ForeignRegion={shape:'capsule';id:string;instance_id:string;obb:OBB;capsule:CapsuleRoi};

export function clawCapsule(obb:OBB,className:string,imageW=1580,imageH=1080):CapsuleRoi{
 const {cx,cy,width:w,height:h,angle}=obb;
 const longIsWidth=w>=h;
 const longSide=Math.max(w,h);
 const shortSide=Math.min(w,h);
 const cls=(className??'').trim().toLowerCase();
 const square=(longSide/Math.max(shortSide,1e-9))<SQUARE_AR;

 let ds:number,dl:number,r:number,tier:number|null,span_mm:number|null,mode:'slide'|'rotate'|'unknown_bound';
 if(!KNOWN_FOREIGN_CLASSES.has(cls)){
  ds=UNKNOWN_BOUND;
  dl=UNKNOWN_BOUND;
  const huLong=longSide/2+dl;
  const hvShort=shortSide/2+ds;
  r=Math.min(RSAFE_PX,huLong,hvShort);
  tier=null;
  span_mm=null;
  mode='unknown_bound';
 }else{
  const wMm=WIDTH_MM_PER_PX*shortSide;
  if(cls==='mesh'){span_mm=328;tier=2;}
  else if(wMm<100){span_mm=168;tier=1;}
  else if(wMm<260){span_mm=328;tier=2;}
  else{span_mm=453;tier=3;}
  const vCore=Math.max(shortSide/2,span_mm/(2*MM_PER_PX));
  const rotate=cls==='cap'||square;
  const uCore=rotate?Math.max(longSide/2,span_mm/(2*MM_PER_PX)):Math.max(longSide/2,HALF_CLAW_WIDTH_PX);
  const huLong=uCore+RSAFE_PX;
  const hvShort=vCore+RSAFE_PX;
  dl=huLong-longSide/2;
  ds=hvShort-shortSide/2;
  r=Math.min(RSAFE_PX,huLong,hvShort);
  mode=rotate?'rotate':'slide';
 }

 const capW=w+2*(longIsWidth?dl:ds);
 const capH=h+2*(longIsWidth?ds:dl);
 const rad=angle*Math.PI/180;
 const cosA=Math.abs(Math.cos(rad));
 const sinA=Math.abs(Math.sin(rad));
 const hu=capW/2;
 const hv=capH/2;
 const hx=cosA*(hu-r)+sinA*(hv-r)+r;
 const hy=sinA*(hu-r)+cosA*(hv-r)+r;

 const bbox:BoxRect={x:cx-hx,y:cy-hy,width:2*hx,height:2*hy};
 const cropScale=1+2*CROP_MARGIN;
 const cropX0=Math.max(0,cx-cropScale*hx);
 const cropY0=Math.max(0,cy-cropScale*hy);
 const cropX1=Math.min(imageW,cx+cropScale*hx);
 const cropY1=Math.min(imageH,cy+cropScale*hy);
 const crop_box:BoxRect={
  x:cropX0,
  y:cropY0,
  width:Math.max(0,cropX1-cropX0),
  height:Math.max(0,cropY1-cropY0),
 };

 return{
  shape:'capsule',
  cx,
  cy,
  angle,
  width:capW,
  height:capH,
  ds,
  dl,
  r,
  tier,
  span_mm,
  mode,
  class_name:cls,
  bbox,
  crop_box,
 };
}

export function pointInCapsule(px:number,py:number,roi:Pick<CapsuleRoi,'cx'|'cy'|'angle'|'width'|'height'|'r'>):boolean{
 const dx=px-roi.cx,dy=py-roi.cy;
 const rad=roi.angle*Math.PI/180;
 const c=Math.cos(rad),s=Math.sin(rad);
 const u=Math.abs(dx*c+dy*s);
 const v=Math.abs(-dx*s+dy*c);
 const hu=roi.width/2,hv=roi.height/2;
 if(u>hu||v>hv)return false;
 const cu=Math.max(u-(hu-roi.r),0);
 const cv=Math.max(v-(hv-roi.r),0);
 return cu*cu+cv*cv<=roi.r*roi.r;
}

/** Minimum-area rectangle: project the convex hull onto each hull-edge direction. */
export function enclosingOBB(points:Point[]):OBB|undefined{
 if(points.length<3)return;
 const sorted=[...points].sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
 const cross=(a:Point,b:Point,c:Point)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
 const lower:Point[]=[],upper:Point[]=[];
 for(const p of sorted){while(lower.length>1&&cross(lower[lower.length-2],lower[lower.length-1],p)<=0)lower.pop();lower.push(p);}
 for(const p of [...sorted].reverse()){while(upper.length>1&&cross(upper[upper.length-2],upper[upper.length-1],p)<=0)upper.pop();upper.push(p);}
 const hull=[...lower.slice(0,-1),...upper.slice(0,-1)];
 let best:OBB|undefined,area=Infinity;
 for(let i=0;i<hull.length;i++){
  const a=hull[i],b=hull[(i+1)%hull.length],angle=Math.atan2(b[1]-a[1],b[0]-a[0]);
  const c=Math.cos(angle),s=Math.sin(angle);
  const xs=hull.map(([x,y])=>x*c+y*s),ys=hull.map(([x,y])=>-x*s+y*c);
  const left=Math.min(...xs),right=Math.max(...xs),top=Math.min(...ys),bottom=Math.max(...ys);
  const width=right-left,height=bottom-top;
  if(width*height<area){const x=(left+right)/2,y=(top+bottom)/2;area=width*height;best={cx:x*c-y*s,cy:x*s+y*c,width,height,angle:angle*180/Math.PI};}
 }
 return best;
}

export const instanceKey=(a:RegionAnnotation)=>a.instance_id||a.id||'';

/** Fit a shared box to the vertices, without joining disjoint polygons into one ring. */
export function linkedContourBoxes(annotations:RegionAnnotation[]):Map<string,OBB>{
 const groups=new Map<string,Point[][]>();
 for(const a of annotations){
  const key=instanceKey(a);
  if(!key||a.ignore||a.kind==='ignore'||!a.polygon?.length||(a.type&&a.type!=='polygon'))continue;
  if(a.attributes?.clipped_quadrilateral||a.attributes?.original_type==='obb'||a.attributes?.segmentation_ground_truth===false)continue;
  const parts=groups.get(key);
  if(parts)parts.push(a.polygon);
  else groups.set(key,[a.polygon]);
 }
 const boxes=new Map<string,OBB>();
 for(const [key,parts] of groups){
  if(parts.length<2)continue;
  const obb=enclosingOBB(parts.flat());
  if(obb)boxes.set(key,obb);
 }
 return boxes;
}

/** Display filters never change supervision. A standalone reference box takes precedence over fitted boxes. */
export function foreignRegions(
 annotations:RegionAnnotation[],
 _protocol?:Protocol,
 classNames?:Record<string,string>,
 imageSize?:{width:number;height:number},
 linkedBoxes=linkedContourBoxes(annotations),
):ForeignRegion[]{
 const unique=new Map<string,ForeignRegion>();
 const imageW=imageSize?.width??1580;
 const imageH=imageSize?.height??1080;
 const priority=(a:RegionAnnotation)=>!a.obb?0:a.type==='obb'||!a.polygon?2:1;
 for(const annotation of [...annotations].sort((a,b)=>priority(b)-priority(a))){
  if(annotation.kind!=='foreign'||annotation.ignore)continue;
  const id=instanceKey(annotation);
  if(unique.has(id))continue;
  const obb=priority(annotation)===2?annotation.obb:linkedBoxes.get(id)??annotation.obb??(annotation.polygon?enclosingOBB(annotation.polygon):undefined);
  if(!obb)continue;
  const className=(annotation.class_id?classNames?.[annotation.class_id]:'')??'';
  unique.set(id,{
   shape:'capsule',
   id:annotation.id??id,
   instance_id:id,
   obb,
   capsule:clawCapsule(obb,className,imageW,imageH),
  });
 }
 return [...unique.values()];
}
