// Offline QA in a fresh browser context. The source JPEGs and replay data are embedded.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || require('node:path').join(require('node:os').homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const file=process.argv[2]||'index.html',dest=path.join(__dirname,'qa',file==='exact.html'?'exact':'');
fs.mkdirSync(dest,{recursive:true});
(async()=>{
 const browser=await chromium.launch({headless:true, executablePath:process.env.CHROME_BIN||'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking','--disable-sync','--disable-extensions','--no-first-run']});
 const errors=[],requests=[];
 try{
 const page=await browser.newPage({viewport:{width:1440,height:1120},deviceScaleFactor:1});
 page.setDefaultTimeout(4500);
 page.on("pageerror",e=>errors.push(e.message));
 await page.route(/^https?:/,r=>{requests.push(r.request().url());r.abort()});
 await page.goto(pathToFileURL(path.resolve(__dirname,file)).href);
 if(errors.length)throw Error(errors.join(' / '));
 await page.waitForSelector('#graph1');
 const snapshot=async (name)=>{await page.waitForTimeout(200);await page.screenshot({path:path.join(dest,name+'.png')})};
 const counts=await page.locator('#samples button').count();
 const initial=await page.locator('#totals').innerText();
 const sensitivity=await page.locator('#sensitivity').innerText();
 if(file==="exact.html"){
  assert.ok(sensitivity.includes("40→40")&&sensitivity.includes("189→205")&&sensitivity.includes("3/8"));
  assert.ok(sensitivity.includes("37→42")&&sensitivity.includes("189→205"));
  assert.ok(initial.includes("189 → 205")&&initial.includes("净+16")&&initial.includes("涉及 5 根"));
  assert.ok((await page.locator('#caseHeading').innerText()).includes("0956"));
  assert.ok((await page.locator('#caseChanges').innerText()).includes("4 颗煤粒重叠"));
 }
 if(file==="index.html"){
  assert.ok(sensitivity.includes("40→40")&&sensitivity.includes("181→197")&&sensitivity.includes("3/8"));
  assert.ok(sensitivity.includes("37→42")&&sensitivity.includes("189→205"));
 }
 console.log(counts,initial);
 await snapshot('desktop');
 const changed=page.locator('#caseChanges button[data-candidate]');
 if(await changed.count()){
   const id=await changed.first().getAttribute("data-candidate");
   await changed.first().click();
   assert.equal(await page.locator('#stats0 .strip button[aria-pressed=true]').getAttribute('data-pin'),id);
   assert.equal(await page.locator('#stats1 .strip button[aria-pressed=true]').getAttribute('data-pin'),id);
   await snapshot('paired-candidate');
   await page.locator('[data-restore]').click();
 }
 const rows=await page.evaluate(()=>JSON.parse(document.getElementById('data').textContent));
 assert.equal(rows.length,counts);
 const sum=k=>rows.reduce((s,r)=>s+r.plans[k].first.length,0);
 assert.ok(initial.includes(sum("A")+" → "+sum("D")));
 for(let i=0;i<counts;i++){
   await page.locator('#samples button').nth(i).click();
   const frame=rows[i];
   assert.ok((await page.locator('#caseHeading').innerText()).includes(frame.key));
   assert.equal(await page.locator('.strip button').count(),100);
   for(const [side,k] of [[0,"A"],[1,"D"]]){
     assert.equal(await page.locator('#stats'+side+' .free').count(),frame.plans[k].first.length);
     assert.equal(await page.locator('#stats'+side+' .current').count(),Number(frame.plans[k].index!==null));
   }
   const c=frame.candidates.find(c=>c.plans.D.free1!==c.plans.A.free1)||frame.candidates[12];
   await page.locator('#stats0 button[data-pin="'+c.id+'"]').click();
   assert.equal(await page.locator('.strip button[aria-pressed=true]').count(),2);
   assert.equal(await page.locator('#stats1 .strip button[aria-pressed=true]').getAttribute('data-pin'),String(c.id));
   await page.locator('#restore').click();
   assert.equal(await page.locator('.strip button[aria-pressed=true]').count(),0);
 }
 await page.locator('select[data-side="0"]').selectOption('Gold');
 await page.locator('select[data-side="1"]').selectOption('C');
 assert.ok((await page.locator('#totals').innerText()).includes(sum("Gold")+" → "+sum("C")));
 await page.locator('select[data-side="0"]').selectOption('B');
 await page.locator('#defaultPair').click();
 await page.locator('#all').click();
 await page.locator('#plus').click();
 const boxes=()=>page.locator('.stage svg').evaluateAll(ss=>ss.map(s=>s.getAttribute("viewBox")));
 const a=await boxes();assert.equal(a[0],a[1]);
 await page.locator('#graph1').hover();
 await page.mouse.wheel(0,-75);
 await page.waitForTimeout(140);
 const b=await boxes();
 assert.equal(b[0],b[1]);assert.notEqual(a[0],b[0]);
 const loc=await page.locator('#graph0').boundingBox();
 await page.mouse.move(loc.x+100,loc.y+60);await page.mouse.down();await page.mouse.move(loc.x+180,loc.y+90,{steps:3});await page.mouse.up();
 const c=await boxes();assert.equal(c[0],c[1]);assert.notEqual(b[0],c[0]);
 await page.locator('#roi').click();
 await page.locator('#opt-number').check();
 await page.locator('#opt-ref').check();
 const pos=await page.locator('#graph1').evaluate(s=>{
  const b=s.getBoundingClientRect();
  for(let y=b.top+25;y<b.bottom-20;y+=4){
   for(let x=b.left+20;x<b.right-20;x+=4){
    const t=document.elementFromPoint(x,y)?.closest('path[data-grain]');
    if(t)return {x,y,id:t.dataset.grain};
   }
  }
 });
 assert.ok(pos);
 await page.mouse.move(pos.x,pos.y);
 assert.equal(await page.locator('.stage .hoverInfo:visible').count(),2);
 assert.equal(await page.locator('.stage .is-hover').count(),2);
 await page.mouse.click(pos.x,pos.y);
 assert.ok((await page.locator('#instance').innerText()).includes(pos.id));
 await page.locator('#opt-points').check();
 assert.equal(await page.locator('#graph1 [data-pin]').count(),50);
 await page.locator('#opt-coal').uncheck();
 assert.equal(await page.locator('#graph1 path[data-grain]').count(),1);
 await page.locator('#opt-coal').check();
 await page.locator('#opt-points').uncheck();
 await page.locator('#raw').click();
 assert.equal(await page.locator('#graph0 .overlay *').count(),0);
 await page.locator('#raw').click();
 assert.ok(await page.locator('#graph1 .overlay *').count());
 await page.setViewportSize({width:390,height:1000});await page.waitForTimeout(240);
 const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
 assert.ok(overflow<=1,"mobile overflow "+overflow);
 await snapshot('mobile');
 assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
 const saved={file,frames:counts,pairs:counts*50,first_free:{"A":sum("A"),"B":sum("B"),"C":sum("C"),"D":sum("D"),Gold:sum("Gold")},desktop:[1440,1080],mobile:[390,1000],overflow,errors,requests,checks:["per-frame choices, candidate counts","paired candidate preview","A B C D Gold comparison","linked zoom and pan","source toggle","offline mode"]};
 saved.desktop=[1440,1120];
 saved.sensitivity=sensitivity;
 saved.second_free=Object.fromEntries(["A","B","C","D","Gold"].map(k=>[k,rows.reduce((s,r)=>s+r.plans[k].second.length,0)]));
 saved.checks.push("same-grain hover and click","grain and candidate layers","newly free candidate","raw token comparison");
 fs.writeFileSync(path.join(dest,'validation.json'),JSON.stringify(saved,null,2));
 console.log('PASS',saved.first_free);
 }catch(err){console.error(err,errors);process.exitCode=1}finally{await browser.close()}
})();
