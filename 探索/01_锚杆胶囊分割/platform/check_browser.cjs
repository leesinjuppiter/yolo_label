// Disposable-copy browser test. Use the installed local Chrome and Playwright only.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {chromium}=require(path.join(process.env.CODEX_BROWSER_HOME||require('node:os').homedir(),'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
(async()=>{
 const browser=await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking','--disable-sync','--no-first-run']});
 try{
  const page=await browser.newPage({viewport:{width:1680,height:980}});
  const errors=[];
  page.setDefaultTimeout(7500);
  page.on('pageerror',e=>errors.push(e.message));
  page.on('response',r=>{if(r.status()>=400 && r.url().includes('/api/'))errors.push(r.status()+' '+r.url())});
  const base='http://127.0.0.1:5198';
  const check=await page.request.get(base+'/api/test-copy');
  assert.equal(check.status(),200);
  assert.equal((await check.json()).temporary,true);
  await page.goto(base);
  await page.locator('.dataset-card').first().waitFor();
  assert.equal(await page.locator('.dataset-card').count(),1);
  await page.getByRole('button',{name:/显示旧数据集/}).click();
  assert.equal(await page.locator('.dataset-card').count(),2);
  const card=page.locator('.dataset-card').filter({hasText:'SAM3'});
  await card.getByRole('button',{name:/打开数据集/}).click();
  await page.locator('.image-card').first().waitFor();
  assert.equal(await page.locator('.image-card').count(),8);
  await page.locator('.image-card').filter({hasText:'0853__'}).click();
  await page.locator('canvas').first().waitFor();
  await page.getByText(/本次探索按原框相交纳入/).first().waitFor();
  await page.waitForTimeout(500);
  await page.screenshot({path:path.join(__dirname,'qa_review.png')});
  await page.getByRole('radio',{name:'胶囊精标完成'}).click();
  await page.getByLabel('分割轮廓已复核').check();
  const saved=page.waitForResponse(r=>r.request().method()==='PUT'&&r.url().endsWith('/annotations'));
  await page.getByRole('button',{name:/保存 Ctrl/}).click();
  assert.equal((await saved).status(),200);
  const review=await page.request.get(base+'/api/datasets/chs_v3_explore_rod_sam3/images/chs_v3_explore_rod_sam3:0853/review');
  const result=await review.json();
  assert.equal(result.review.label_state,'capsule_ready');
  assert.equal(result.review.segmentation_reviewed,true);
  assert.equal(result.rois.length,1);
  assert.deepEqual(errors,[]);
  console.log('Browser PASS reference toggle, 8 images, ROI, editable SAM3 confirmation, no API or page errors');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
