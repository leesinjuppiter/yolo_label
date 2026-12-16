import {describe,expect,it} from 'vitest';
import {obbCorners} from './geometry';
import {clawCapsule,enclosingOBB,foreignRegions,linkedContourBoxes,pointInCapsule} from './regions';

describe('supervision region geometry',()=>{
 it('fits one rotated box and one capsule across all visible parts without changing their contour geometry',()=>{
  const angle=32,rad=angle*Math.PI/180;
  const parts=[-170,0,170].map((distance,i)=>{
   const obb={cx:400+Math.cos(rad)*distance,cy:300+Math.sin(rad)*distance,width:60,height:20,angle};
   return {id:`a${i}`,instance_id:'rod',kind:'foreign',type:'polygon',class_id:'r',polygon:obbCorners(obb),obb};
  });
  const original=JSON.stringify(parts);
  const regions=foreignRegions(parts,'claw_capsule_v2',{r:'rockbolt'});
  expect(regions).toHaveLength(1);
  const {obb,capsule}=regions[0];
  expect(obb.cx).toBeCloseTo(400);expect(obb.cy).toBeCloseTo(300);
  expect(Math.max(obb.width,obb.height)).toBeCloseTo(400);
  expect(Math.min(obb.width,obb.height)).toBeCloseTo(20);
  expect(capsule.tier).toBe(1);
  for(const p of parts)for(const [x,y] of p.polygon)expect(pointInCapsule(x,y,capsule)).toBe(true);
  expect(JSON.stringify(parts)).toBe(original);
  const detached=parts.map(a=>({...a,instance_id:a.id}));
  expect(linkedContourBoxes(detached).size).toBe(0);
  expect(foreignRegions(detached)).toHaveLength(3);
  expect(foreignRegions(parts.map(a=>({...a,instance_id:''})))).toHaveLength(3);
 });
 it('uses true polygon vertices, excludes ignored and historical pieces, and preserves standalone OBB priority',()=>{
  const part={type:'polygon',kind:'foreign',instance_id:'p',id:'a',polygon:[[0,0],[4,0],[4,2],[0,2]] as [number,number][]};
  const other={...part,id:'b',polygon:part.polygon.map(([x,y]):[number,number]=>[x+10,y])};
  const extra={...part,id:'c',polygon:part.polygon.map(([x,y]):[number,number]=>[x+90,y])};
  const parts=[part,other,{...extra,ignore:true},{...extra,id:'legacy',attributes:{original_type:'obb'}}];
  expect(linkedContourBoxes(parts).get('p')?.cx).toBeCloseTo(7);
  const ref={cx:70,cy:50,width:10,height:6,angle:8};
  expect(foreignRegions([...parts,{type:'obb',kind:'foreign',instance_id:'p',obb:ref}])[0].obb).toEqual(ref);
  const coal=parts.map(a=>({...a,kind:'material'}));
  expect(linkedContourBoxes(coal).get('p')?.cx).toBeCloseTo(7);
  expect(foreignRegions(coal)).toHaveLength(0);
 });
 it('uses the minimum rectangle of rotated and concave contours rather than an axis-aligned box',()=>{
  const rectangle={cx:210,cy:150,width:120,height:30,angle:35};
  const points=obbCorners(rectangle);points.push([210,150]);
  const fitted=enclosingOBB(points)!;
  expect(fitted.cx).toBeCloseTo(210);expect(fitted.cy).toBeCloseTo(150);
  expect(fitted.width*fitted.height).toBeCloseTo(3600);
  expect(Math.max(fitted.width,fitted.height)).toBeCloseTo(120);
 });
 it('creates regions for historical clipped polygons and ignores ignored foreign instances',()=>{
  const regions=foreignRegions([{id:'clip',kind:'foreign',polygon:[[0,10],[90,20],[75,40],[0,30]]},{id:'ignored',kind:'foreign',ignore:true,obb:{cx:100,cy:100,width:200,height:10,angle:0}}]);
  expect(regions).toHaveLength(1);expect(regions[0].id).toBe('clip');expect(regions[0].shape).toBe('capsule');
 });
 it('deduplicates linked geometry and prefers OBB independently of display filters',()=>{
  const obb={cx:100,cy:150,width:120,height:20,angle:30};
  const regions=foreignRegions([{id:'contour',instance_id:'same',kind:'foreign',polygon:[[80,80],[90,80],[90,90]]},{id:'box',instance_id:'same',kind:'foreign',obb}]);
  expect(regions).toHaveLength(1);expect(regions[0].obb).toEqual(obb);expect(regions[0].capsule.cx).toBe(100);
 });
 it('computes claw_capsule_v2 reference values and pointInCapsule consistently',()=>{
  const c1=clawCapsule({cx:500,cy:400,width:200,height:20.5,angle:0},'rockbolt',1580,1080);
  expect(c1.tier).toBe(1);expect(c1.ds).toBeCloseTo(130.95,1);expect(c1.dl).toBeCloseTo(52.69,1);expect(c1.r).toBeCloseTo(52.69,1);expect(c1.mode).toBe('slide');
  const c2=clawCapsule({cx:500,cy:400,width:200,height:102,angle:0},'rockbolt',1580,1080);
  expect(c2.tier).toBe(1);expect(c2.ds).toBeCloseTo(90.2,1);
  const c3=clawCapsule({cx:500,cy:400,width:200,height:103,angle:0},'rockbolt',1580,1080);
  expect(c3.tier).toBe(2);expect(c3.ds).toBeCloseTo(174.0,1);
  const c4=clawCapsule({cx:500,cy:400,width:200,height:50,angle:0},'mesh',1580,1080);
  expect(c4.tier).toBe(2);expect(c4.span_mm).toBe(328);expect(c4.ds).toBeCloseTo(200.5,1);expect(c4.dl).toBeCloseTo(52.69,1);
  const c5=clawCapsule({cx:500,cy:400,width:450,height:450,angle:0},'board',1580,1080);
  expect(c5.mode).toBe('rotate');expect(c5.ds).toBeCloseTo(66.36,1);expect(c5.dl).toBeCloseTo(66.36,1);
  const cLarge=clawCapsule({cx:500,cy:400,width:500,height:500,angle:0},'board',1580,1080);
  expect(cLarge.ds).toBeCloseTo(52.69,1);expect(cLarge.dl).toBeCloseTo(52.69,1);
  const cShort=clawCapsule({cx:500,cy:400,width:60,height:20,angle:0},'rockbolt',1580,1080);
  expect(cShort.dl).toBeCloseTo(75.37,1);
  const c6=clawCapsule({cx:500,cy:400,width:200,height:50,angle:0},'foreign',1580,1080);
  expect(c6.tier).toBeNull();expect(c6.ds).toBe(210);expect(c6.dl).toBe(210);expect(c6.r).toBeCloseTo(52.69,1);expect(c6.mode).toBe('unknown_bound');

  expect(pointInCapsule(500,400,c1)).toBe(true);
  expect(pointInCapsule(500+c1.width/2+1,400,c1)).toBe(false);
  expect(pointInCapsule(500+c1.width/2-0.01,400+c1.height/2-0.01,c1)).toBe(false);

  const capRegions=foreignRegions([{id:'f1',class_id:'c1',kind:'foreign',obb:{cx:500,cy:400,width:200,height:20.5,angle:15}}],'claw_capsule_v2',{c1:'rockbolt'});
  expect(capRegions).toHaveLength(1);
  expect(capRegions[0].shape).toBe('capsule');
  if(capRegions[0].shape==='capsule'){
   expect(capRegions[0].capsule.ds).toBeCloseTo(130.95,1);
   expect(capRegions[0].capsule.dl).toBeCloseTo(52.69,1);
   expect(capRegions[0].capsule.r).toBeCloseTo(52.69,1);
  }
 });
});
