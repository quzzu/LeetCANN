// Optional end-to-end check. Use Playwright with a local Chromium-based browser.
const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");

async function main() {
  const url = pathToFileURL(path.join(__dirname, "index.html")).href;
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROME_BIN});
  const problems = [];
  try {
    const p = await browser.newPage();
    p.setDefaultTimeout(4000);
    p.on('pageerror', e => problems.push(e.stack));
    p.on('console', msg => { if(msg.type()==='error') problems.push(msg.text()); });
    p.on('request', req => {if (/^https?:/.test(req.url())) problems.push(req.url());});
    for (const width of [1440,375,320]) {
      await p.setViewportSize({width,height:900});
      await p.goto(url+"#001");
      const report = await p.evaluate(async () => {
        const failures = [], count = {math:0,code:0,schedule:0,steps:0,quiz:0};
        const tap = sel => document.querySelector(sel).dispatchEvent(new MouseEvent('click',{bubbles:true}));
        const ok = (pass,desc) => {if(!pass)failures.push([S.i,S.tab,S.version,desc]);};
        const layout = () => {
          ok(document.documentElement.scrollWidth<=innerWidth,"page overflow");
          for(const e of document.querySelectorAll('#playground .board,#top h1,#tabs,.files,.versions,.quiz,.compare,.metric,.step')) {
            ok(e.scrollWidth<=e.clientWidth+1,"overflow in "+e.className);
          }
          // A correct time line can still be drawn on the wrong row.
          for(const cell of document.querySelectorAll('g[data-tick]')){
            const label=cell.querySelector('text').getBoundingClientRect();
            const rect=cell.querySelector('rect').getBoundingClientRect();
            const cx=(label.left+label.right)/2,cy=(label.top+label.bottom)/2;
            ok(cx>rect.left&&cx<rect.right&&cy>rect.top&&cy<rect.bottom,'task outside cell');
          }
          for(const col of document.querySelectorAll('g[data-lane]')){
            const labels=Array.from(col.querySelectorAll('text'),t=>t.getBoundingClientRect());
            for(let j=0;j<labels.length;j++) for(const other of labels.slice(j+1)){
              const one=labels[j];
              const dx=Math.min(one.right,other.right)-Math.max(one.left,other.left);
              const dy=Math.min(one.bottom,other.bottom)-Math.max(one.top,other.top);
              ok(dx<=1||dy<=2,'overlapping column labels');
            }
          }
          ok(!/NaN|undefined/.test(document.querySelector('#playground').innerHTML),"invalid number or label");
        };
        const tab = async (hash) => {
          if(location.hash===hash)return;
          await new Promise(resolve=>{
            window.addEventListener('hashchange',resolve,{once:true});
            location.hash=hash;
          });
        };
        ok(document.querySelectorAll('.item').length===52,'directory length');
        for(let i=1;i<=52;i++){
          const h='#'+String(i).padStart(3,'0');
          await tab(h);
          ok(S.i===i&&S.tab==='math'&&document.querySelector('h1').textContent===catalog[i-1].title,'route');
          ok(document.querySelectorAll('[data-answer]').length===3,'answers');
          ok(document.querySelector('.diagram').getBoundingClientRect().height>100,'chart');
          count.math++;
          const originalSteps=document.querySelectorAll('.step').length;
          for(let j=0;j<originalSteps;j++){
            tap('.step[data-go="'+j+'"]');layout();
          }
          tap('#reset');
          for(const input of document.querySelectorAll('[data-field]')){
            input.value=input.min;
            input.dispatchEvent(new Event('input',{bubbles:true}));
            input.value=input.max;
            input.dispatchEvent(new Event('input',{bubbles:true}));
          }
          const steps=document.querySelectorAll('.step').length;
          for(let j=0;j<steps;j++){
            tap('.step[data-go="'+j+'"]');
            ok(document.querySelector('.step.current').dataset.go===String(j),'step selection');
            count.steps++;layout();
          }
          tap('#reset');
          layout();
          for(let a=0;a<3;a++)tap('[data-answer="'+a+'"]');
          tap('[data-answer="'+(i*11+2)%3+'"]');
          ok(document.querySelector('.feedback').textContent.startsWith('答对了'),'quiz');
          count.quiz++;
          await tab(h+'/schedule');
          for(let v=1;v<=4;v++){
            tap('.versions [data-version="'+v+'"]');
            tap('#nextStep');
            ok(S.tick===1&&S.version===v&&document.querySelector('.jobs.selected'),'schedule');
            layout();
            count.schedule++;
          }
          await tab(h+'/code');
          for(let v=1;v<=4;v++){
            tap('.versions [data-version="'+v+'"]');
            ok(document.querySelector('.litline')?.textContent.includes('lc'+h.slice(1)+'_v'+v+'('),'device entry');
            layout();
            const f=catalog[i-1].layout==='Cube'?'cube_tiles.h':'vector_tiles.h';
            tap('[data-file="'+f+'"]');
            ok(document.querySelectorAll('.litline').length>0,'implementation');
            tap('[data-file="kernel"]');
            count.code++;
          }
        }
        return {count,failures};
      });
      console.log(width,report.count,report.failures.length,report.failures.slice(0,3));
      problems.push(...report.failures);
    }
    await p.keyboard.press('Tab');
    assert.equal(await p.evaluate(()=>document.activeElement.id),'menu');
    await p.click('#menu');
    await p.fill('#query','gather');
    await p.click('.group');
    assert.equal(await p.locator('.item:visible').count(),0);
    await p.click('.group');
    await p.locator('.item').click();
    await p.waitForSelector('[data-srcidx="1"]');
    await p.locator('[data-lane="0"]').click();
    await p.locator('[data-srcidx="1"]').click();
    assert.equal(await p.textContent('.result b'),'3');
    await p.locator('[data-field="1"]').press('ArrowRight');
    assert.equal(await p.locator('[data-field="0"]').getAttribute('data-idx'),'2');
    await p.locator('[data-field="0"]').press('ArrowRight');
    assert.equal(await p.textContent('.result b'),'7');
    await p.click('#menu');
    await p.fill('#query','gather');
    await p.press('#query','Enter');
    assert.equal(await p.locator('.item').count(),52);
    await p.click('#learn');
    await p.reload();
    assert.equal(await p.getAttribute('#learn','aria-pressed'),'true');
    await p.goto(url+'#012');
    await p.click('[data-batch="1"]');
    await p.click('[data-lane="8"]');
    await p.click('[data-ma="1"]');
    assert.equal(await p.textContent('.result b'),'1');
    await p.click('[data-tab="schedule"]');
    await p.selectOption('[data-conf="K"]','128');
    await p.selectOption('[data-conf="cap"]','2');
    await p.click('[data-block="1"]');
    await p.selectOption('[data-conf="unit"]','2');
    assert.match(await p.textContent('.diagram'),/批次 1/);
    await p.click('[data-tab="code"]');
    assert.match(await p.textContent('.cmd code'),/--shape 2x64x128x128 --blocks 2/);
    await p.goto(url+'#051');
    for(const j of [0,2,3])await p.click('[data-mask="'+j+'"]');
    assert.equal(await p.locator('[data-mask].on').count(),3);
    assert.equal(await p.textContent('.result b'),'0');
    await p.click('[data-lane="3"]');
    assert.equal(await p.textContent('.result b'),'1');
    await p.goto(url+'#001');
    const box=await p.locator('[data-plot]').boundingBox();
    await p.mouse.move(box.x+box.width*.75,box.y+20);
    await p.mouse.down();
    await p.mouse.move(box.x+box.width*.25,box.y+30,{steps:6});
    await p.mouse.up();
    assert.equal(await p.textContent('.result b'),'0');
    await p.click('#speed');
    await p.click('#speed');
    await p.click('#play');
    await p.waitForSelector('#nextStep:disabled');
    await p.click('[data-tab="schedule"]');
    await p.click('.metric[data-version="1"]');
    await p.locator('#seek').press('End');
    assert.equal(await p.textContent('.count'),'51 / 51');
    await p.goto(url+'#007/schedule');
    await p.click('[data-block="0"] [data-job="1"]');
    const values=await p.locator('g[data-tick="3"] text').allTextContents();
    assert.deepEqual(values,['T2','T1','T0']);
    assert.deepEqual(problems,[]);
    console.log('PASS: all viewports, all routes, interaction checks, no network requests.');
  } finally {
    await browser.close();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1;});
