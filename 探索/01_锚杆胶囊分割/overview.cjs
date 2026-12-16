/* Inspect SAM3 polygons over the original JPEG. Rendered offline with local Playwright. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || require('node:path').join(require('node:os').homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'../../..'),read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const data=read(path.join(__dirname,'selection.json')).map(row=>{
 const f=path.join(__dirname,'samples',row.short,'instances.json');
 return fs.existsSync(f)?{...row,boxes:read(f),img:'data:image/jpeg;base64,'+fs.readFileSync(path.join(root,row.asset)).toString('base64')}:null;
}).filter(Boolean);
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-networking','--disable-extensions','--disable-sync','--no-first-run']});
 try{
 const page=await browser.newPage({viewport:{width:1320,height:1700},deviceScaleFactor:1});
 await page.route(/^https?:/,r=>r.abort());
 await page.setContent(`<meta charset="utf-8"><style>
 *{box-sizing:border-box;margin:0}body{font:16px/1.5 "Microsoft YaHei",sans-serif;color:#132d3a;background:#fff}
 main{width:1320px;padding:24px 26px}h1{font-size:26px;letter-spacing:.02em}header,section{display:flex;align-items:center;justify-content:space-between;gap:16px} header{padding-bottom:16px}
 article{display:grid;grid-template-columns:1fr 1fr;gap:16px 18px}
 canvas{width:100%;display:block;border-radius:5px}
 section{padding:0 0 6px}small{font-size:15px;color:#405766}hr{margin-bottom:18px;border:none;border-top:1px solid #dae4e9}
 i{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 6px 0 18px}
 footer{padding:16px 0 0;font-size:15px;color:#405766}
 </style><main><header><h1>单锚杆试标　<span style="font-weight:400">抓爪胶囊邻域</span></h1>
 <div><i style="background:#009783"></i>锚杆<i style="background:#edac45"></i>已标煤粒<i style="background:#497fc9"></i>原胶囊边界</div></header><hr><article></article>
 <footer>沿原锚杆长轴旋转显示，原图未改动。SAM3 由旧框提示，跨边界颗粒保留整粒。仅为辅助标注，尚未人工复核。</footer></main>`);
 await page.evaluate(async frames=>{
 for(const f of frames){
 const src=new Image();src.src=f.img;await src.decode();
 const div=document.createElement('div'),section=document.createElement('section');
 const a=document.createElement('strong');a.textContent='验证帧 '+f.short+'　·　'+f.n+' 颗煤粒';
 const b=document.createElement('small');b.textContent=f.capture_group+'　原方案'+['拒抓','一级放行','二级放行'][f.gold_stage];
 section.append(a,b);
 const canvas=document.createElement('canvas');canvas.width=1250;canvas.height=648;
 div.append(section,canvas);document.querySelector('article').append(div);
 const ctx=canvas.getContext('2d'),cap={...f.cap};
 if(cap.width<cap.height){[cap.width,cap.height]=[cap.height,cap.width];cap.angle+=90}
 const rad=((cap.angle+270)%180-90)*Math.PI/180;
 const pp=f.boxes.flatMap(t=>t.polygon.map(([x,y])=>[Math.cos(rad)*(x-cap.cx)+Math.sin(rad)*(y-cap.cy),-Math.sin(rad)*(x-cap.cx)+Math.cos(rad)*(y-cap.cy)]));
 const x=Math.max(cap.width/2,...pp.map(([u,v])=>Math.abs(u)))+20,y=Math.max(cap.height/2,...pp.map(([u,v])=>Math.abs(v)))+16;
 const scale=Math.min(canvas.width/(2*x),canvas.height/(2*y));
 ctx.fillStyle='#142126';ctx.fillRect(0,0,canvas.width,canvas.height);
 ctx.translate(canvas.width/2,canvas.height/2);ctx.scale(scale,scale);ctx.rotate(-rad);ctx.translate(-cap.cx,-cap.cy);
 ctx.filter='brightness(1.55)';ctx.drawImage(src,0,0);ctx.filter='none';
 for(const t of f.boxes.slice().reverse()){
  ctx.beginPath();t.polygon.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
  const r=t.kind==='foreign';ctx.fillStyle=r?'#00ffd257':'#ffaf271f';ctx.fill();
  ctx.lineWidth=(r?4:2.8)/scale;ctx.strokeStyle=r?'#4dffe0':'#ffbe4f';ctx.stroke();
 }
 ctx.translate(cap.cx,cap.cy);ctx.rotate(rad);
 ctx.lineWidth=3.2/scale;ctx.strokeStyle='#8bbaff';ctx.setLineDash([12/scale,8/scale]);ctx.beginPath();ctx.roundRect(-cap.width/2,-cap.height/2,cap.width,cap.height,cap.r);ctx.stroke();
 }
 },data);
 await page.locator('main').screenshot({path:path.join(__dirname,'overview.png'),timeout:8000});
 console.log('rendered',data.map(f=>f.short));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
