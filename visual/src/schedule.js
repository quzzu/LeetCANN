function plan(op,s){
  const {version:v,rows:r,width:w,cap,block}=s;
  const cube=op.layout==='Cube', flat=op.layout==='Flat'&&v>=3;
  const tile=v<3?16:32,span=v===4?64:tile;
  const batches=op.id===12?2:1;
  const jobs=cube?batches*(64/tile)*(128/span):flat?Math.ceil(r*w/1024):r;
  const blocks=v===1?1:Math.min(cap,jobs);
  const lists=Array.from({length:blocks},()=>[]);
  if(cube||v<=2){
    for(let j=0;j<jobs;j++)lists[j%blocks].push(j);
  }else{
    for(let b=0,job=0;b<blocks;b++)
      for(let j=0;j<Math.floor(jobs/blocks)+(b<jobs%blocks);j++)lists[b].push(job++);
  }
  const active=Math.min(blocks-1,block), local=lists[active], chunks=[];
  if(!cube){
    if(v===4){
      if(op.shared)chunks.push([null,null,null,'缓存 '+op.shared+' 个共享向量' + '，后续任务直接复用']);
      chunks.push([local[0],null,null,'预取首块']);
      local.forEach((j,n)=>chunks.push([local[n+1]??null,j,n?local[n-1]:null,'交替使用两组缓冲']));
      chunks.push([null,null,local.at(-1),'写回最后一块']);
    }else{
      for(const j of local) chunks.push([j,null,null,'从 GM 搬入 UB'],[null,j,null,'执行向量计算'],[null,null,j,'将结果写回 GM']);
    }
  }
  const job=local[Math.min(s.unit,local.length-1)];
  const ncol=128/span, row=Math.floor(job/ncol)%(64/tile), col=job%ncol;
  const batch=Math.floor(job/(ncol*64/tile));
  if(cube){
    const step=v===4?s.K:tile;
    if(v===4)chunks.push([0,0,step,'把 A 的完整面板送入 L0A','a']);
    for(let h=0;h<span;h+=tile){
      for(let z=0;z<s.K;z+=step){
        if(v!==4) chunks.push([h,z,step,'搬入 A 的 K 分块','a']);
        chunks.push([h,z,step,'搬入 B 并转置到 L0B','b'],[h,z,step,z===0?'清零累加器，开始乘加':'累加下一段 K 的部分积','m']);
      }
      chunks.push([h,s.K-step,step,'用 Fixpipe 写回 C','c']);
    }
  }
  return {v,r,w,cube,flat,tile,span,batches,jobs,blocks,lists,active,local,job,row,col,batch,chunks};
}
function choices(key,title,values,cur) {
  return `<label class="select">${title}<select aria-label="${title}" data-conf="${key}">${values.map(v=>`<option value="${v}" ${v===cur?'selected':''}>${v}</option>`).join('')}</select></label>`;
}
function versionBar(op){
  const titles=op.layout==='Cube'?['单核分块','多核并行','扩大分块','复用 A 面板']:['单核逐行','多核轮转','连续分段',op.shared?'预取与缓存':'双缓冲'];
  return `<div class="versions">${titles.map((title,j)=>`<button data-version="${j+1}" class="${S.version===j+1?'on':''}"><b>v${j+1}</b>${title}</button>`).join('')}</div>`;
}
function cubeFigure(p,frame){
  const [h,z,step,_,stage]=frame, k=S.K;
  const draw=(name,origin,hmax,wmax,y0,x0,r,c,clr,lit)=>{
    const X=origin,Y=68,Wd=145,H=132;
    let s=textAt(X+Wd/2,30,name,clr,18);
    for(let t=0;t<hmax;t+=16){
      for(let u=0;u<wmax;u+=16){
        const used=t>=y0&&t<y0+r&&u>=x0&&u<x0+c;
        const resident=name.startsWith('A')&&p.v===4;
        const alpha=lit?'':resident?'88':'45';
        s+=rect(X+u/wmax*Wd,Y+t/hmax*H,Wd*16/wmax-1.6,H*16/hmax-1.6,used?clr+alpha:'#2c3853','none',2);
      }
    }
    s+=textAt(X+Wd/2,224,`[${y0},${y0+r}) × [${x0},${x0+c})`,lit?clr:soft,13);
    return s;
  };
  let row=p.row*p.tile,col=p.col*p.span+h;
  let g=draw('A · 64×'+k,10,64,k,row,z,p.tile,step,violet,stage==='a'||stage==='m');
  g+=draw('B · '+k+'×128',208,k,128,z,col,step,p.tile,mint,stage==='b'||stage==='m');
  g+=draw('C · 64×128',406,64,128,row,col,p.tile,p.tile,orange,stage==='m'||stage==='c');
  g+=textAt(181,139,'×',soft,21)+textAt(379,139,'→',soft,21);
  return svg(g+textAt(280,264,'批次 '+p.batch+'    ·    每格为 16 × 16 个元素    ·    任务 '+p.job,soft,14),'A、B、C 矩阵的当前分块');
}
function queueFigure(p,frame){
  let g='',labels=['搬入 UB','向量计算','写回 GM'];
  const last=p.chunks.length-1;
  const left=Math.max(0,Math.min(last-6,S.tick-3)),end=Math.min(last,left+6);
  const w=Math.min(68,443/(end-left+1)),start=99+(443-w*(end-left+1))/2;
  for(let j=0;j<3;j++)g+=textAt(95,85+j*60,labels[j],j===2?orange:palette[j],15,'end');
  for(let j=left;j<=end;j++){
    const X=start+(j-left)*w,sel=j===S.tick;
    if(sel)g+=rect(X,13,w,219,'#343b5c','#a296ff',8);
    g+=textAt(X+w/2,41,j+1,sel?'#fff':soft,14);
    for(let lane=0;lane<3;lane++){
      const n=p.chunks[j][lane],c=lane===2?orange:palette[lane],bg=n==null?'#202b44':sel?c:c+'42';
      g+=pick(j,rect(X+4,60+60*lane,w-8,39,bg,'none',6)+textAt(X+w/2,85+60*lane,n==null?'·':'T'+n,n==null?'#6e7890':sel?'#11172a':c,16),labels[lane]+' · '+(n==null?'空闲':'任务 T'+n)+' · 步骤','tick');
    }
  }
  const tag=frame[1]??frame[0]??frame[2];
  const from=p.flat?tag*1024:tag*p.w,n=p.flat?Math.min(1024,p.r*p.w-from):p.w;
  const desc=tag==null?'将广播参数保留在 UB':`T${tag} · 逻辑区间 [${from}, ${from+n}) · ${n} 个元素`;
  return svg(g+textAt(280,261,desc,soft,15),'每个任务在搬入、计算、写回三条流水线中的位置');
}
// Count loop calls in the handwritten kernels, not hardware transactions or clock cycles.
function counts(op,s){
  const p=plan(op,{...s,block:0,unit:0});
  const data=[p.jobs,Math.max(...p.lists.map(xs=>xs.length))];
  if(p.cube){
    const mmads=p.jobs*p.span/p.tile*(p.v===4?1:s.K/p.tile);
    return [...data,p.v===4?p.jobs:mmads,mmads];
  }
  const weights=p.v===4?op.shared:0;
  const planes=op.inputs-weights;
  let reads=weights*p.blocks, direct=0;
  const read=(offset,size)=>{
    reads++;
    if(p.v>=3&&offset%8===0&&size%8===0)direct++;
  };
  const total=p.r*p.w;
  for(let j=0;j<weights;j++){
    if(p.w%8===0)direct+=p.blocks;
  }
  for(let job=0;job<p.jobs;job++){
    const offset=job*(p.flat?1024:p.w), size=p.flat?Math.min(1024,total-offset):p.w;
    for(let j=0;j<planes;j++){
      const sharedStart=op.inputs-op.shared;
      if(op.layout==='Gate')read((2*job+j)*p.w,size);
      else if(j>=sharedStart)read(sharedStart*total+(j-sharedStart)*p.w,size);
      else read(j*total+offset,size);
    }
  }
  return [...data,reads,direct];
}
function comparison(op){
  const cube=op.layout==='Cube';
  const rows=[1,2,3,4].map(version=>counts(op,{...S,version}));
  const top=rows[0].map((_,j)=>Math.max(1,...rows.map(row=>row[j])));
  const titles=['任务总数','单核最多任务',...(cube?['A 面板装入','Mmad 调用']:['输入搬运','其中直拷'])];
  const help=cube?'按 panel 和 Mmad 的调用次数统计。不同版本每次处理的矩阵大小不同。':'每次 read_tile 计一次输入搬运。直拷表示偏移和长度均满足 32 字节对齐，且走 DataCopy 分支。';
  return `<section class="compare"><strong>相同尺寸下的四版对比</strong><div class="metricHead"><span></span>${titles.map(t=>'<span>'+t+'</span>').join('')}</div>
    ${rows.map((row,j)=>`<button class="metric ${j+1===S.version?'chosen':''}" data-version="${j+1}" aria-pressed="${j+1===S.version}"><b>v${j+1}</b>${row.map((n,k)=>`<span><i style="--pct:${n/top[k]*100}%"></i>${n}</span>`).join('')}</button>`).join('')}
    <p class="footnote">各列按该列的最大值缩放。${help} 计数来自循环逻辑，不能直接换算成耗时。</p></section>`;
}
function scheduling(op) {
  const p=plan(op,S);
  S.block=p.active; S.unit=p.local.indexOf(p.job);
  S.tick=Math.min(S.tick,p.chunks.length-1);
  const frame=p.chunks[S.tick];
  const config=p.cube?choices('K','K 维',[32,64,96,128],S.K):choices('rows','行数 R',[5,9,17,32],S.rows)+choices('width','列数 D',[64,128,255,256,257,512,1024],S.width);
  const map=p.lists.map((js,b)=>`<button class="jobs ${p.active===b?'selected':''}" data-block="${b}"><b>B${b}</b><span>${js.map((j,n)=>`<i data-job="${n}" title="查看任务 T${j}" class="${(p.cube?p.job===j:frame.slice(0,3).includes(j))?'hot':''}">${j}</i>`).join('')}</span></button>`).join('');
  const indexLegend=p.cube?'任务编号包含批次和输出条带。':p.flat?'连续数据按 1024 个元素切块。':'每个任务计算一行。';
  return versionBar(op)+`<div class="config">${config}${choices('cap','核数上限',[1,2,3,4,6,8],S.cap)}${p.cube?choices('unit','核内任务序号',p.local.map((_,i)=>i),S.unit):''}</div>
    <div class="board"><div class="split"><div class="artwork">
    ${viewHeader(p.cube?'Cube 分块':'向量流水',legend('Block '+p.active,mint))}
    ${p.cube?cubeFigure(p,frame):queueFigure(p,frame)}
    <div class="stageNote">${frame[3]}</div></div>
    <div class="schedulePanel"><div class="row"><strong>任务分配</strong><span>${p.jobs} 块 · ${p.blocks} 核</span></div>
    <p>${indexLegend}点 B 切换核，点任务号定位。</p><div class="map">${map}</div>
    <div class="verNote"><b>v${S.version}</b>${op.steps[S.version-1]}</div></div></div>
    ${player(S.tick,p.chunks.length)}</div><p class="footnote">展示调度顺序和可重叠的阶段。示意步长不代表 A3 的实测时间。</p>${comparison(op)}`;
}
if(typeof module!=='undefined')module.exports={plan,counts};
