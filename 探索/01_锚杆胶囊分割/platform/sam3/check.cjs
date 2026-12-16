const {chromium}=require(require('node:path').join(require('node:os').homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright')),fs=require('node:fs'),assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-networking','--disable-sync','--disable-extensions','--no-first-run']});
 try{
 const page=await b.newPage({viewport:{width:1550,height:930}}),errors=[];
 page.on('pageerror',x=>{errors.push(x.message);console.log('error',x.message)});
 page.on('console',x=>{if(x.type()==='error')console.log(x.text().slice(0,108))});
 page.setDefaultTimeout(7000);
 const base='http://127.0.0.1:5209';
 const st=await (await page.request.get(base+'/api/state')).json();assert.ok(st.test);
 await page.goto(base+'/?frame=0501',{waitUntil:'domcontentloaded'});
 await page.waitForFunction(()=>document.querySelector('#instance').textContent.includes('R00'));
 const click=s=>page.locator(s).click(), shot=async name=>{await page.mouse.move(4,6);await page.waitForTimeout(190);await page.screenshot({path:'qa/'+name+'.png'})};
 const at=async p=>page.evaluate(q=>{const r=canvas.getBoundingClientRect();const s=toS(q);return [r.left+s[0],r.top+s[1]]},p);
 const point=async (xy,opt={})=>page.mouse.click(...await at(xy),opt);
 const wait=async()=>page.waitForFunction(()=>!waiting&&!lock);
 const ev=async s=>page.evaluate(s);
 fs.mkdirSync('qa',{recursive:true});

 const log=[], checks=[],apiTimes=[];
 const assertOK=(v,s)=>{assert.ok(v,s);checks.push(s)};
 const rail=async sid=>{
    if(await ev("frame.sid")!==sid){
      await click('[data-sid="'+sid+'"]');await page.waitForFunction(k=>!lock&&frame.sid===k,sid);
    }
 };
 async function seg(xy,opts){
    const t=Date.now();const done=page.waitForResponse(r=>r.url().endsWith('/predict'));
    await point(xy,opts);
    const res=await done,resp=await res.json();assert.equal(res.status(),200,JSON.stringify(resp).slice(0,180));
    await wait();
    const shown=await ev('({n:candidates.length,ms:lastMs,miss:prev()?.missed,wrong:prev()?.wrong})');
    assert.equal(shown.n,resp.candidates.length);
    assert.ok(shown.n>0,JSON.stringify([xy,opts,shown]));
    apiTimes.push({ms:resp.took_ms,ui_ms:Date.now()-t});
    return resp
 }
 async function persist(){
    let response=page.waitForResponse(r=>r.url().endsWith('/save'));await page.keyboard.press('Control+s');
    const r=await response,v=await r.json();assert.equal(r.status(),200,JSON.stringify(v).slice(0,80));await wait();
    assert.equal(await ev('dirty()'),false);return v
 }
 const mouseDrag=async(p,q,steps=9)=>{
   await page.mouse.move(...await at(p));await page.mouse.down();await page.mouse.move(...await at(q),{steps});await page.mouse.up();await wait()
 };
 const screenPt=async(p)=>{const [x,y]=await at(p);const el=await page.evaluate(([x,y])=>document.elementFromPoint(x,y)?.id,[x,y]);assert.equal(el,'scene',JSON.stringify([p,el]))};
 await shot('workbench');
 for(const row of ['0501','0187','0853','0708','0956','0015','0869','0323']){
   await rail(row);
   const info=await ev('({o:active().obb,id:selected,a:active().direction,cap:active().capsule,old:frame.old_capsule,count:items.length})');
   const o=info.o,a=info.a*Math.PI/180,coord=(p,v)=>[o.cx+p*Math.cos(a)-v*Math.sin(a),o.cy+p*Math.sin(a)+v*Math.cos(a)];
   const res=await seg(coord(0,0));
   const neg=await seg(coord(0,Math.min(o.width,o.height)/2+28),{button:'right'});
   const pos2=await seg(coord(Math.max(o.width,o.height)*.23,0));
   if(row==='0501'){
     await shot('prompt');
     await page.keyboard.press('Tab');assertOK((await ev('pick'))===1,'cycle mask');
     await page.keyboard.press('Shift+Tab');
     await page.keyboard.press('Control+z');assertOK((await ev('points.length'))===2,'undo point');
     await page.keyboard.press('Control+Shift+z');assertOK((await ev('points.length'))===3,'redo point')
   }
   const best=await ev('prev()');
   assert.ok(best.capsule.tier);
   await page.keyboard.press('Enter');await wait();
   const obj=await ev('active()');
   assert.equal(obj.points.length,3);assert.equal(obj.id,info.id);
   assert.ok(obj.raw_sha&&obj.polygon.length>=3&&obj.capsule);
   assert.equal(await ev('items.length'),info.count);
   assert.equal(await ev('document.querySelector("#refine").hidden'),false);
   const v=await persist();
   assert.deepEqual(v.items.find(t=>t.id===obj.id).obb,obj.obb);
   assert.deepEqual(v.items.find(t=>t.id===obj.id).capsule,obj.capsule);
   const verify=await (await page.request.get(base+'/api/frame/'+row)).json();
   assert.deepEqual(v,verify.frame);
   log.push({sid:row,version:v.version,single_ms:res.took_ms,negative_ms:neg.took_ms,plus_ms:pos2.took_ms,
     quality_estimate:best.score,miss:best.missed,wrong:best.wrong,vertices:best.polygon.length,box:obj.obb,capsule:obj.capsule.tier});
   console.log('ok',row,log.at(-1).quality_estimate)
 }
 for(const k of st.frames){
   await rail(k.sid);
   const id=await ev("items.filter(a=>a.label==='material').sort((a,b)=>b.area-a.area)[0].id");
   await click('[data-id="'+id+'"]');
   await click('#focus');
   const o=await ev('active().obb');
   const res=await seg([o.cx,o.cy]);
   const preview=await ev('prev()');
   assert.equal(preview.capsule,null);
   assert.ok(preview.corners.length===4);
   await page.keyboard.press('Enter');
   const coalRecord=await persist();
   const chosen=coalRecord.items.find(a=>a.id===id);
   assert.ok(chosen.raw_sha&&chosen.label==='material'&&chosen.source==='sam3');
   log.find(x=>x.sid===k.sid).coal_ms=res.took_ms;
   console.log('coal',k.sid,res.took_ms)
 }
 checks.push('replace coal on all eight frames');
 await rail('0501');
 await page.reload();await page.waitForFunction(()=>frame?.sid==='0501'&&!lock);
 assertOK(await ev('active().points.length===3 && frame.version>0'),'reopen persisted corrections');
 await click('#refine');await wait();
 assertOK(await ev('points.length===3 && candidates.length>0'),'resume points');
 await page.keyboard.press('Escape');
 await click('#coal');
 const coalPoint=await ev('(()=>{const o=items.find(x=>idOf(x)==="C06").obb;return [o.cx,o.cy]})()');
 const n=await ev('items.length');
 await seg(coalPoint);
 assertOK(await ev('prev().capsule===null && prev().obb.width>0'),'coal uses own OBB without replacing rod capsule');
 await page.keyboard.press('Enter');assertOK(await ev('items.length')===n+1 && await ev('selected===null'),'continuous coal');
 await page.keyboard.press('Control+z');
 assertOK(await ev('items.length')===n,'undo coal');
 await page.keyboard.press('Escape');await click('#rod');await click('[data-prompt=box]');
 const bb=await ev('(()=>{const p=active().polygon;return [[Math.min(...p.map(q=>q[0])),Math.min(...p.map(q=>q[1]))],[Math.max(...p.map(q=>q[0])),Math.max(...p.map(q=>q[1]))]]})()');
 await mouseDrag(bb[0],bb[1]);assertOK(await ev('box&&candidates.length>0&&points.length===0'),'box prompt');
 await page.keyboard.press('Escape');await click('[data-tool=edit]');
 const segs=await ev('(()=>{const p=active().polygon;return p.map((a,i)=>[a,p[(i+1)%p.length]]).sort((a,b)=>dist(...b)-dist(...a))})()');
 const [p,q]=segs[0],mid=p.map((x,i)=>(x+q[i])/2),off=[mid[0],mid[1]-3];
 await click('#focus');await screenPt(mid);
 const count=await ev('active().polygon.length');
 await point(mid);await wait();
 assertOK(await ev('active().polygon.length')===count+1,'insert vertex');
 const vertex=await ev('active().polygon.find(q=>dist(q,'+JSON.stringify(mid)+')<=2)');
 await mouseDrag(vertex,off);
 assertOK(await ev('active().polygon.some(q=>dist(q,'+JSON.stringify(off)+')<1.5)'),'drag vertex');
 await page.mouse.move(...await at(off));await page.waitForTimeout(280);
 await page.screenshot({path:'qa/vertex.png'});
 await point(off,{button:'right'});await wait();
 assertOK(await ev('active().polygon.length')===count,'delete vertex');
 await page.keyboard.press('Control+z');assertOK(await ev('active().polygon.length')===count+1,'undo vertex');
 await page.keyboard.press('Control+y');assertOK(await ev('active().polygon.length')===count,'redo vertex');
 const prevArea=await ev('active().area');
 await click('[data-tool=add]');await point(mid);await wait();
 assertOK(await ev('active().area')>prevArea,'brush add');
 const newArea=await ev('active().area');
 await click('[data-tool=erase]');await mouseDrag([mid[0],mid[1]-15],[mid[0],mid[1]+16]);
 assertOK(await ev('active().area')<newArea,'brush erase');
 await click('#coal');await click('[data-tool=draw]');
 const poly=[[600,380],[630,380],[630,402],[600,402]];
 for(const pt of poly)await point(pt);
 await page.keyboard.press('Enter');await wait();assertOK(await ev('items.length')===n+1,'hand draw polygon');
 await page.keyboard.press('Control+z');await page.keyboard.press('Escape');
 await click('#rod');await click('[data-tool=edit]');
 const trace=await ev('(()=>{const p=active().polygon;return p.map((a,i)=>[a,p[(i+2)%p.length]]).sort((a,b)=>dist(...b)-dist(...a))[0]})()');
 const before=await ev('JSON.stringify(active().polygon)');
 await page.keyboard.down('Shift');await mouseDrag(trace[0],trace[1],14);await page.keyboard.up('Shift');
 assertOK(await ev('JSON.stringify(active().polygon)')!==before,'local retrace');
 const saved=await persist();
 await page.reload();await page.waitForFunction(()=>frame?.sid==='0501');
 assert.deepEqual(await ev('frame.items'),saved.items);
 const zip=await page.request.get(base+'/api/export');assert.equal(zip.status(),200);fs.writeFileSync('.runtime/qa-export.zip',await zip.body());
 const bad=await page.request.post(base+'/api/0501/save',{headers:{'X-Rod-UI':'1'},data:{version:0,items:[]}});
 assert.equal(bad.status(),409);checks.push('stale version rejected');
 await page.setViewportSize({width:1280,height:720});await shot('laptop');
 await page.setViewportSize({width:390,height:840});await shot('small');
 console.log('issues',errors);assert.equal(errors.length,0);
 const summary={frames:log,apiTimes,checks,errors,env:'Isolated QA workspace, not user edits'};
 fs.writeFileSync('qa/browser.json',JSON.stringify(summary,null,2));console.log(checks);
 }finally{await b.close()}
})().catch(e=>{console.log(e);process.exitCode=1})
