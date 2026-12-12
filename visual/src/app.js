const $=selector=>document.querySelector(selector);
const icons={
  back:'M15 6l-6 6 6 6',next:'M9 6l6 6-6 6',down:'M6 9l6 6 6-6',
  arrow:'M4 12h16m-6-6 6 6-6 6',external:'M14 4h6v6m-1-5L9 15m1-10H6a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-4',
  eye:'M2 12q10-15 20 0-10 15-20 0ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  chart:'M3 3v18h18M6 16l5-6 4 3 6-9',cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  code:'M7 7l-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',search:'M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0M16 16l5 5',
  copy:'M8 8h12v13H8zM4 16V3h11',menu:'M3 6h18M3 12h18M3 18h18',x:'M6 6l12 12M18 6 6 18',
  play:'M6 4l13 8-13 8Z',pause:'M8 5v14M16 5v14',reset:'M4 10a8 8 0 1 1 1 7M4 4v6h6',
  check:'M5 12l5 5L20 6',circle:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M7.5 12l3 3 6-6',
  book:'M4 5q4-2 8 1 4-3 8-1v14q-4-2-8 1-4-3-8-1ZM12 6v14',
  lamp:'M9 21h6m-6-4c0-3-4-4-4-9a7 7 0 0 1 14 0c0 5-4 6-4 9Z',dots:'M4 4h6v6H4ZM14 4h6v6h-6ZM4 14h6v6H4ZM14 14h6v6h-6Z',
  skipback:'M5 5v14m13-14L8 12l10 7Z',skip:'M19 5v14M6 5l10 7-10 7Z'
};
function icon(key,size=18){
  return `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="${key==='play'?'currentColor':'none'}" stroke="currentColor" stroke-width="${key==='pause'?4:1.8}" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[key]}"/></svg>`;
}
const escapeHTML=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const pad=i=>String(i).padStart(3,'0'), groups=['基础与核心算子','激活函数','反向传播与特征调制','等长张量列表','行归约与融合'];
const group=i=>[12,26,32,45,52].findIndex(n=>i<=n);
const tagNames={Flat:'逐元素',Gate:'门控融合',Rows:'按行计算',Cube:'矩阵乘法'};
const states=['math','schedule','code'];
const $side=$('#links'), $play=$('#playground');
const closed=new Set(), filteredClosed=new Set();
const folds=()=>$('#query').value.trim()?filteredClosed:closed;
let learned=new Set(), timer=0, toastTimer=0, speed=1, S, lineCode='';
try{learned=new Set(JSON.parse(localStorage.getItem('leet-cann-v1')||'[]'));}catch{}
const getOp=()=>catalog[S.i-1];
function initialState(i){
  return {i,tab:'math',batch:0,arrays:[initial(i,0),initial(i,1)],k:kind(i)==='matrix'?4:2,
          step:0,tick:0,rows:17,width:257,K:96,limit:4,block:0,unit:0,cap:3,version:4,code:'kernel',quiz:null};
}
function note(msg){
  $('#notice').textContent=msg; $('#notice').classList.add('show');clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('#notice').classList.remove('show'),2000);
}
function sidebar(){
  const term=$('#query').value.toLowerCase().trim().replaceAll(/[-_ ]/g,'');
  $side.innerHTML=groups.map((title,g)=>{
    const ops=catalog.filter(o=>group(o.id)===g&&
      (pad(o.id)+o.title+o.name+o.source+title+tagNames[o.layout]+lessons[o.id][0]).toLowerCase().replaceAll(/[-_ ]/g,'').includes(term));
    if(!ops.length)return '';
    return `<section><button class="group ${folds().has(g)?'fold':''}" aria-expanded="${!folds().has(g)}" data-group="${g}">${title}<span>${ops.length}${icon('down',15)}</span></button>
    <div>${ops.map(({id,title})=>`<a href="#${pad(id)}" class="item ${S.i===id?'active':''}" ${S.i===id?'aria-current="page"':''} title="${title}"><b>${pad(id)}</b><span>${title}</span>${learned.has(id)?icon('circle',15):S.i===id?'<i></i>':''}</a>`).join('')}</div></section>`;
  }).join('')||'<p class="empty">没有匹配的算子</p>';
  $('#progress').innerHTML=`<div class="row"><strong>学习进度</strong><span>${learned.size} / 52</span></div><div class="bar"><i style="width:${learned.size/52*100}%"></i></div>`;
}
function nav(){
  const op=getOp(), i=op.id, done=learned.has(i);
  document.title=pad(i)+' '+op.title+' · LeetCANN';
  $('#where').innerHTML=`<span class="desk">${icon('book')}算子实验室 ${icon('next',14)}</span>${groups[group(i)]}<span class="desk">${icon('next',14)}<b>${pad(i)}</b></span>`;
  $('#navs').innerHTML=`<button class="ico" id="prev" aria-label="上一题" ${i===1?'disabled':''}>${icon('back')}</button><span class="cnt">${pad(i)} <em>/ 052</em></span><button class="ico" id="next" aria-label="下一题" ${i===52?'disabled':''}>${icon('next')}</button>`;
  $('#top').innerHTML=`<div class="row"><div class="name"><h1>${op.title}</h1><span class="tag">${tagNames[op.layout]}</span></div><div id="marks"><a href="${op.upstream}" class="button" target="_blank" rel="noopener noreferrer">ops-nn ${icon('external',15)}</a><button class="button ${done?'done':''}" id="learn" aria-pressed="${done}">${icon(done?'check':'circle',17)}${done?'已学会':'标记学会'}</button></div></div><p>${lessons[i][0]}</p>`;
  $('#tabs').innerHTML=states.map((tab,n)=>`<button data-tab="${tab}" aria-pressed="${S.tab===tab}" class="${S.tab===tab?'chosen':''}">${icon(['chart','cpu','code'][n],17)}${['计算演示','核间调度','Ascend C 源码'][n]}</button>`).join('');
  $('#end').innerHTML=`<span>LeetCANN　/　Atlas A3 · 910C</span>`+(i<52?`<a href="#${pad(i+1)}">下一题　${catalog[i].title} ${icon('arrow')}</a>`:`<a href="#001">回到第一题 ${icon('arrow')}</a>`);
}
function player(current,len){
  const isEnd=current===len-1;
  return `<div class="player">
  <button id="play" class="primary">${icon(timer?'pause':isEnd?'reset':'play',16)}<span>${timer?'暂停演示':isEnd?'重新播放':'播放演示'}</span></button>
  <button class="ico" id="previousStep" aria-label="上一步" ${!current?'disabled':''}>${icon('skipback',16)}</button>
  <button class="ico" id="nextStep" aria-label="下一步" ${isEnd?'disabled':''}>${icon('skip',16)}</button>
  <div class="segments">${len>18?`<input type="range" min="0" max="${len-1}" value="${current}" aria-label="调度步骤" id="seek">`:Array.from({length:len},(_,j)=>`<button aria-label="前往第 ${j+1} 步" class="${j<=current?'filled':''}" data-go="${j}"></button>`).join('')}</div>
  <span class="count">${current+1} / ${len}</span><button id="speed" title="播放速度">${speed}×</button>
  <button class="ico" id="reset" aria-label="重置演示" title="重置演示">${icon('reset')}</button></div>`;
}
function quiz(){
  const i=S.i,[_,title,ok,wrong1,wrong2,tip]=lessons[i], win=(i*11+2)%3;
  const opts=[wrong1,wrong2];opts.splice(win,0,ok);
  $('#extra').innerHTML=`<div class="quiz">
   <div class="quizIntro">${icon('lamp',19)}<strong>想一想</strong><span>${title}</span></div>
   <div class="answers">${opts.map((o,n)=>`<button data-answer="${n}" class="${S.quiz===n?n===win?'yes':'no':''}"><b>${'ABC'[n]}</b>${o}</button>`).join('')}</div>
   <div class="feedback" aria-live="polite">${S.quiz==null?'':S.quiz===win?'答对了。'+tip:'再试一次。可以先修改输入，观察图上的变化。'}</div></div>
   <details class="note"><summary>练习提示与输入约定</summary><p>${escapeHTML(getOp().contract)}</p><p>${escapeHTML(getOp().note)}</p><p>${kind(i)==='matrix'?'图中展示 3×3 的局部点积，其余位置可补零。实际分块见核间调度。':'图中采用小样本演示数学原理，显示值经过舍入。计算演示和调度图的输入尺寸彼此独立。'} ${getOp().config?'上游包含 A3 二进制配置。':'该题参考上游接口规格。'}</p></details>`;
}
function mathPanel(op){
  const x=S.arrays[S.batch],t=trace(op.id,x,S.k),ys=compute(op.id,x);
  return `<div class="board math"><div class="split"><div class="artwork"><div id="drawing">${artwork(op,x,S.k,ys)}
    <div class="readout" aria-live="polite"><span>${S.step+1} / ${t.steps.length}</span> ${t.steps[S.step].name} <b>${fmt(t.steps[S.step].value,5)}</b></div></div>
  <div id="controls">${controls(op,x,S.k)}</div></div><div class="derive">
   <div class="row"><strong>计算步骤</strong><span class="dtype">${op.layout==='Cube'?'FP16 → FP32':op.id===10?'FP32 → INT8':'FP32'}</span></div>
   <div class="equation">${escapeHTML(op.formula)}</div>
   <div class="steps">${t.steps.map((st,j)=>`<button class="step ${j===S.step?'current':j<S.step?'past':''}" data-go="${j}"><b>${j+1}</b><span><strong>${st.name}</strong><small>${st.expr}</small></span><em title="${st.value}">${fmt(st.value)}</em></button>`).join('')}</div>
   <div class="result"><span>${op.id===10?'量化码 q':op.id===45?'整行 L2 范数':op.layout==='Cube'?'输出 C['+Math.floor(S.k/3)+','+S.k%3+']':'输出 y'}</span><b>${fmt(t.y,5)}</b></div>
  </div></div>${player(S.step,t.steps.length)}</div>`;
}
function highlight(line){
  const idx=line.indexOf('//'),plain=idx<0?line:line.slice(0,idx);
  return escapeHTML(plain).replace(/\b(static|class|struct|if|else|bool|float|void|for|return|auto|template|inline|int|using|uint32_t|int32_t|const|constexpr|__gm__|__global__|__vector__|__cube__|__aicore__|typename|namespace|LC_INLINE)\b/g,'<b>$1</b>')+(idx<0?'':`<i>${escapeHTML(line.slice(idx))}</i>`);
}
function codePanel(op){
  const cube=op.layout==='Cube',v=S.version,files=['kernel',cube?'cube_tiles.h':'vector_tiles.h',...(cube?[]:['vector_math.h'])];
  lineCode=S.code==='kernel'?op.code:headers[S.code];
  const shape=cube?`${op.id===12?2:1}x64x${S.K}x128`:`${S.rows}x${S.width}`;
  const lines=lineCode.trimEnd().split('\n');
  const start=lines.findIndex(l=>l.includes('void lc'+pad(op.id)+'_v'+v+'('));
  let target=0,end=0;
  if(S.code==='kernel') {target=start;end=start+2;}
  else if(S.code==='vector_tiles.h'){
    target=lines.findIndex(l=>l.includes(['// Serial','// Block-cyclic','// Balance','// Prime'][v-1]));end=target+[1,1,5,8][v-1];
  }else if(cube){target=lines.findIndex(l=>l.includes(v===4?'// Keep':v===3?'uint16_t tile =':'uint32_t first ='));end=target+4;}
  else end=-1;
  return versionBar(op)+`<div class="codeNote"><b>v${S.version}</b> ${op.steps[S.version-1]}</div><div class="codebox">
  <div class="files">${files.map(f=>`<button class="${f===S.code?'lit':''}" data-file="${f}">${f==='kernel'?'kernel.asc':f}</button>`).join('')}<button id="copy" aria-label="复制代码" title="复制代码">${icon('copy',16)}</button></div>
  <pre tabindex="0"><code>${lines.map((l,j)=>`<span class="line ${j>=target&&j<=end?'litline':''}"><em>${j+1}</em>${highlight(l)}</span>`).join('')}</code></pre>
  </div><div class="cmd"><code>python3 leetcann.py check ${pad(op.id)} --target npu --version ${v} --shape ${shape} --blocks ${S.cap}</code><button id="copycmd" aria-label="复制命令">${icon('copy',16)}</button></div><p class="footnote">命令沿用调度页的尺寸和核数上限，测试数据由脚本生成。运行需要已配置 CANN 和 torch_npu 的 Atlas A3 环境。</p>`;
}
function render(preserve=false){
  const active=document.activeElement;
  const old=$('#controls'), draw=$('#drawing');
  const op=getOp();
  const html=S.tab==='math'?mathPanel(op):S.tab==='schedule'?scheduling(op):codePanel(op);
  if(preserve&&S.tab==='math'&&old&&draw){
    const holder=document.createElement('div');holder.innerHTML=html;
    draw.innerHTML=holder.querySelector('#drawing').innerHTML;
    $('.derive').innerHTML=holder.querySelector('.derive').innerHTML;
    $('.player').innerHTML=holder.querySelector('.player').innerHTML;
    [...old.querySelectorAll('input')].forEach((e,i)=>{
      const update=holder.querySelectorAll('#controls input')[i];
      e.value=update.value;e.style.cssText=update.style.cssText;
      e.dataset.idx=update.dataset.idx;
      e.previousElementSibling.textContent=update.previousElementSibling.textContent;
      e.setAttribute('aria-label',update.getAttribute('aria-label'));
      e.nextElementSibling.textContent=update.nextElementSibling.textContent;
    });
  }else{
    $play.innerHTML=html;
    if(S.tab==='code'){
      const l=$('.litline');if(l)$('.codebox pre').scrollTop=Math.max(0,l.offsetTop-140);
    }
    if(active?.id&&document.getElementById(active.id))document.getElementById(active.id).focus({preventScroll:true});
  }
}
function stop(){if(timer)clearInterval(timer);timer=0;}
function stepInfo(){
  const calc=S.tab==='math';
  return [calc?'step':'tick',calc?trace(S.i,S.arrays[S.batch],S.k).steps.length:plan(getOp(),S).chunks.length];
}
function go(j){stop();let [key,n]=stepInfo(); S[key]=clip(j,0,n-1);render();}
function play(){
  if(timer){stop();render();return;}
  const [key,n]=stepInfo();
  if(S[key]>=n-1) S[key]=0;
  timer=setInterval(()=>{
    S[key]++;
    if(S[key]>=n-1)stop();render();
  },(S.tab==='math'?1500:880)/speed);
  render();
}
function navigate(){
  const [part,mode]=location.hash.slice(1).split('/');
  const id=Number(part),i=Number.isInteger(id)&&id>=1&&id<=52?id:1;
  stop();
  if(!S||S.i!==i){
    S=initialState(i);$('#query').value='';closed.delete(group(i));
    sidebar();
    const a=$('.item.active');
    if(a&&(a.offsetTop<$side.scrollTop||a.offsetTop+a.offsetHeight>$side.scrollTop+$side.clientHeight))$side.scrollTop=a.offsetTop-85;
  }
  S.tab=states.includes(mode)?mode:'math';
  document.body.classList.remove('open');nav();render();quiz();window.scrollTo(0,0);
}
function setConf(key,val){
  stop();S[key]=+val;S.tick=0;
  if(key!=='unit')S.unit=0;
  if(!['block','unit'].includes(key))S.block=0;
  render();
}
function edit(j,k,v){
  stop();
  const x=S.arrays[S.batch];
  if(S.i===47&&j===0){
    const left=sum(x[0])-x[0][k];
    x[0]=x[0].map((a,u)=>u===k?v:(1-v)*(left<1e-9?1/3:a/left));
  }else x[j][k]=v;
  render(true);
}
function plotClick(e){
  const svg=$('svg.diagram');if(!svg||!svg.querySelector('[data-plot]'))return;
  const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const [lo,hi,d]=limits(S.i,0); const pos=clip((pt.x-44)/493,0,1);
  edit(0,S.k,+clip(lo+Math.round((hi-lo)*pos/d)*d,lo,hi).toFixed(6));
}
let drag=false;
$play.addEventListener('pointerdown',e=>{
  if(e.target.closest('[data-plot]')){drag=true;$play.setPointerCapture(e.pointerId);plotClick(e);}
});
$play.addEventListener('pointermove',e=>{if(drag)plotClick(e);});
$play.addEventListener('lostpointercapture',()=>drag=false);
document.addEventListener('input',e=>{
  let t=e.target;
  if(t.id==='query'){filteredClosed.clear();sidebar();$side.scrollTop=0;}
  if(t.dataset.field!=null)edit(+t.dataset.field,+t.dataset.idx,+t.value);
  if(t.id==='seek'){stop();$('#play').innerHTML=icon('play',16)+'<span>播放演示</span>';S.tick=+t.value;$('.artwork').innerHTML=schedulePart('.artwork');$('.schedulePanel').innerHTML=schedulePart('.schedulePanel');$('.count').textContent=(S.tick+1)+' / '+(+t.max+1);}
});
function schedulePart(sel){
 const box=document.createElement('div');box.innerHTML=scheduling(getOp());return box.querySelector(sel).innerHTML;
}
document.addEventListener('change',e=>{
  if(e.target.dataset.conf)setConf(e.target.dataset.conf,e.target.value);
  if(e.target.id==='seek')render();
});
async function copyText(s){
  try{await navigator.clipboard.writeText(s);note('已复制');}
  catch{
    const inp=document.createElement('textarea');inp.value=s;document.body.append(inp);inp.select();
    const ok=document.execCommand('copy');inp.remove();note(ok?'已复制':'请选中代码手动复制');
  }
}
document.addEventListener('click',e=>{
  const el=e.target.closest('button,a,[data-lane],[data-srcidx],[data-ma],[data-mb],[data-tick],#shade');
  if(!el)return;
  const d=el.dataset,x=S.arrays[S.batch];
  if(el.matches('.item')){
    document.body.classList.remove('open');
    if(el.classList.contains('active')&&$('#query').value){
      $('#query').value='';closed.delete(group(S.i));sidebar();
      $('.item.active')?.scrollIntoView({block:'nearest'});
    }
    return;
  }
  if(d.tab){location.hash=pad(S.i)+(d.tab==='math'?'':'/'+d.tab);return;}
  if(d.group!=null){
    const g=+d.group, set=folds();
    set.has(g)?set.delete(g):set.add(g);
    sidebar();$('#links [data-group="'+g+'"]').focus({preventScroll:true});return;
  }
  if(d.lane!=null){stop();S.k=+d.lane;render();return;}
  if(d.ma!=null||d.mb!=null){
    stop();const a=d.ma!=null,n=Number(a?d.ma:d.mb);
    S.k=a?3*Math.floor(n/3)+S.k%3:3*Math.floor(S.k/3)+n%3;
    S.step=a?n%3:Math.floor(n/3);render();return;
  }
  if(d.batch!=null){stop();S.batch=+d.batch;render();return;}
  if(d.srcidx!=null){stop();x[1][S.k]=+d.srcidx;render();return;}
  if(d.mask!=null){
    const j=+d.mask;
    if(!x[1][j]&&sum(x[1])===3){note('一行至少保留一个有效位置');return;}
    stop();x[1][j]=1-x[1][j];render();return;
  }
  if(d.answer!=null){S.quiz=+d.answer;quiz();return;}
  if(d.go!=null||d.tick!=null){go(+(d.go??d.tick));return;}
  if(d.version!=null){setConf('version',d.version);return;}
  if(d.block!=null){
    stop();S.block=+d.block;S.tick=0;S.unit=0;
    const tile=e.target.closest('[data-job]');
    if(tile){
      const n=+tile.dataset.job,p=plan(getOp(),S);
      if(p.cube)S.unit=n;
      else S.tick=p.chunks.findIndex(frame=>frame[1]===p.local[n]);
    }
    render();return;
  }
  if(d.file!=null){S.code=d.file;render();return;}
  switch(el.id){
    case 'menu':document.body.classList.add('open');$('#closeMenu').focus({preventScroll:true});break;
    case 'shade':case 'closeMenu':document.body.classList.remove('open');$('#menu').focus({preventScroll:true});break;
    case 'learn':
      learned.has(S.i)?learned.delete(S.i):learned.add(S.i);
      try{localStorage.setItem('leet-cann-v1',JSON.stringify([...learned]));}catch{note('进度仅在当前页面保留');}
      sidebar();nav();break;
    case 'next':case 'prev':location.hash=pad(clip(S.i+(el.id==='next'?1:-1),1,52));break;
    case 'reset':{
      stop();const fresh=initialState(S.i);fresh.tab=S.tab;fresh.quiz=S.quiz;
      fresh.version=S.version;S=fresh;render();break;}
    case 'play':play();break;
    case 'nextStep':case 'previousStep':go(S[stepInfo()[0]]+(el.id==='nextStep'?1:-1));break;
    case 'speed':{const on=!!timer;stop();speed=({1:1.5,1.5:2,2:.5,.5:1})[speed];on?play():render();break;}
    case 'copy':copyText(lineCode);break;
    case 'copycmd':copyText($('.cmd code').textContent);break;
  }
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&document.body.classList.contains('open')){
    document.body.classList.remove('open');
    $('#menu').focus({preventScroll:true});
  }
  if(e.target.id==='query'&&e.key==='Enter'&&!e.isComposing){
    $('#links .group:not(.fold) + div .item')?.click();return;
  }
  if(e.target.closest('input,select,textarea,pre'))return;
  if(e.key==='/'){e.preventDefault();if(matchMedia('(max-width:1050px)').matches)document.body.classList.add('open');$('#query').focus();}
  if(e.target.matches('.pick')&&['Enter',' '].includes(e.key)){
    e.preventDefault();e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}));return;
  }
  if(S.tab!=='code'&&['ArrowRight','ArrowLeft'].includes(e.key)){
    e.preventDefault();go(S[stepInfo()[0]]+(e.key==='ArrowRight'?1:-1));
  }
});
$('#glass').innerHTML=icon('search');$('#closeMenu').innerHTML=icon('x');$('#menu').innerHTML=icon('menu');
window.addEventListener('hashchange',navigate);
navigate();
