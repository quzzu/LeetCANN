const violet='#ac9aff',mint='#52d9c0',orange='#ffb969',sky='#7ed4ff',soft='#acb8d0';
const palette=[violet,mint,sky,orange];
const textAt=(x,y,t,fill=soft,size=14,anchor='middle',weight=500)=>`<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}">${t}</text>`;
const ln=(x1,y1,x2,y2,c,w=1,d='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${d}"/>`;
const rect=(x,y,w,h,fill,stroke='none',r=8,extra='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" rx="${r}" stroke="${stroke}" ${extra}/>`;
const dot=(x,y,r,c,stroke='none',w=1)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="${stroke}" stroke-width="${w}"/>`;
const pill=(x,y,t,c=violet,w=96)=>rect(x-w/2,y-16,w,30,c+'20',c+'88',8)+textAt(x,y+4,t,c,14);
function svg(s,label,h=276){
  return `<svg viewBox="0 0 560 ${h}" class="diagram" aria-label="${label}" role="group">${s}</svg>`;
}
function pick(j,s,label='选中位置',key='lane'){
  return `<g data-${key}="${j}" class="pick" tabindex="0" role="button" aria-label="${label} ${j}">${s}</g>`;
}
const legend=(txt,c,style='')=>`<span class="legend ${style}" style="--accent:${c}">${txt}</span>`;
function viewHeader(title,items=''){
  return `<div class="chartTitle"><strong>${title}</strong><div>${items}</div></div>`;
}
function slider(j,val,idx,name){
  const [lo,hi,delta]=limits(S.i,j);
  const pc=100*(val-lo)/(hi-lo);
  return `<label class="knob"><span>${name}</span><input type="range" min="${lo}" max="${hi}" step="${delta}" aria-label="${name}" value="${val}" data-field="${j}" data-idx="${idx}" style="--p:${pc}%;--color:${palette[j]}"><output>${fmt(val,3)}</output></label>`;
}
function curveView(op,x,k){
  const i=op.id, [lo,hi]=limits(i,0), a=x[0][k];
  let cmp={1:['ReLU',z=>Math.max(0,z)],14:['ReLU',z=>Math.max(0,z)],15:['ReLU',z=>Math.max(0,z)],16:['Sigmoid',sig],17:['HardSigmoid',z=>clip(z/6+.5,0,1)],18:['ReLU',z=>Math.max(0,z)],19:['ReLU',z=>Math.max(0,z)],20:['ELU',z=>z<0?Math.expm1(z):z],21:['ELU',z=>z<0?Math.expm1(z):z],22:['ReLU',z=>Math.max(0,z)],23:['tanh',Math.tanh],24:['SiLU',z=>z*sig(z)],25:['GELU',gelu],26:['FastGELU',z=>z*sig(z*1.702)],28:['SiLU',z=>z*sig(z)],33:['y = x',z=>z]}[i];
  const input=x.map(xs=>xs.slice());
  const stages=trace(i,x,k).steps, middle=S.step>0&&S.step<stages.length-1;
  if(middle)cmp=[stages[S.step].name,z=>{
    input[0][k]=z;
    return trace(i,input,k).steps[S.step].value;
  }];
  function fn(z){input[0][k]=z;return trace(i,input,k).y;}
  const samples=Array.from({length:241},(_,j)=>lo+(hi-lo)*j/240);
  const vals=samples.map(fn), pool=cmp?[...vals,...samples.map(cmp[1])]:vals;
  const top=Math.max(.25,...pool),bottom=Math.min(0,...pool);
  const raw=(top-bottom)/4;
  const dec=10**Math.floor(Math.log10(raw));
  const unit=dec*[1,2,2.5,4,5,10].find(t=>t>=raw/dec);
  const minY=Math.floor(bottom/unit)*unit, maxY=Math.ceil(top/unit)*unit;
  const X=z=>44+(z-lo)/(hi-lo)*493, Y=z=>233-(z-minY)/(maxY-minY)*202;
  const line=f=>samples.map((n,j)=>(j?'L':'M')+X(n).toFixed(1)+' '+Y(f(n,j)).toFixed(2)).join(' ');
  const path=line((_,j)=>vals[j]);
  let g=`<defs><linearGradient id="fog" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#9c80ff" stop-opacity=".4"/><stop offset="1" stop-color="#987bff" stop-opacity=".03"/></linearGradient></defs>`;
  for(let z=minY;z<maxY+.01*unit;z+=unit){
    g+=ln(44,Y(z),537,Y(z),Math.abs(z)<1e-6?'#64708a':'#303b53')+textAt(32,Y(z)+5,fmt(z,2),soft,13,'end');
  }
  const ticks=hi-lo>6?8:6;
  for(let j=0;j<=ticks;j++){
    const z=lo+(hi-lo)*j/ticks;
    g+=ln(X(z),31,X(z),234,Math.abs(z)<1e-6?'#596581':'#303b53')+textAt(X(z),256,fmt(z,2),soft,13);
  }
  g+=textAt(551,225,'x',soft,14)+textAt(34,16,'y',soft,14);
  g+=`<path d="${path} L537 ${Y(0)} H44 Z" fill="url(#fog)"/>`;
  if(cmp)g+=`<path d="${line(cmp[1])}" fill="none" stroke="${mint}" stroke-dasharray="6 5" stroke-width="2.6"/>`;
  const px=X(a),py=Y(fn(a));
  g+=`<path d="${path}" fill="none" stroke="${violet}" stroke-width="3.8" stroke-linejoin="round" stroke-linecap="round"/>`;
  g+=ln(px,233,px,py,orange,1.4,'4 4')+ln(44,py,px,py,orange,1.4,'4 4');
  if(cmp)g+=dot(px,Y(cmp[1](a)),4,mint);
  g+=dot(px,py,14,orange+'33')+dot(px,py,6,orange,'#fff0dd',2);
  const title=`(${fmt(a,2)}, ${fmt(fn(a),3)})`;
  const w=title.length*10.5+22,bx=clip(px-w/2,41,545-w),by=py>66?py-49:py+16;
  g+=rect(bx,by,w,30,'#ffca8a','none',7)+textAt(bx+w/2,by+20,title,'#322010',14,'middle',700);
  const focusY=S.step===0?233:middle?Y(cmp[1](a)):py;
  g+='<g class="ring">'+dot(px,focusY,10,'none',S.step===0?violet:middle?mint:orange,3)+'</g>';
  g+=rect(44,20,493,219,'transparent','none',0,'class="plotPick" data-plot="true"');
  return viewHeader('函数曲线',legend(op.title.replace('Foreach ',''),violet)+(cmp?legend(cmp[0],mint,'dash'):''))+svg(g,'函数曲线。点击图中横坐标设定输入，或使用下方滑块。');
}
function laneView(op,x,k,y,gate){
  const i=op.id, xs=x.slice(0,op.inputs), colors=[violet,mint,sky,orange];
  let rows=xs.map((v,j)=>[gate?['左半 a','右半 b'][j]:'abcd'[j],v,colors[j]]);
  if(gate){
    const mid=x[0].map((a,j)=>i===2?sig(x[1][j]):i===3?a*sig(a):i===4?gelu(a):Math.min(2,a)*sig(1.702*Math.min(a,2)));
    rows.splice(i===2?2:1,0,[i===2?'σ(b)':i===3?'SiLU':i===4?'GELU':'门值',mid,sky]);
    if(i===52) rows[2]=['限幅+1',x[1].map(b=>clip(b,-2,2)+1),mint];
  }else if(rows.length===2&&[5,42].includes(i)){
    rows.push([i===5?'a − b':'b − a',x[0].map((a,j)=>(a-x[1][j])*(i===5?1:-1)),sky]);
  }
  rows.push(['输出 y',y,orange]);
  const H=rows.length===4?59:80;
  const paths={2:[1,2,3],3:[0,1,1,3],4:[0,1,1,3],5:[0,2,3],29:[[0,1],[0,1],3],32:[1,[0,1],3],42:[2,2,3],43:[[1,2],[1,2],3],44:[[1,2],[1,2],3],52:[0,2,1,3]};
  const focus=[(paths[i]||[0,1,2])[S.step]].flat();
  let s='';
  for(let j=0;j<4;j++){
    let g=textAt(137+111*j,20,'['+j+']',j===k?'white':soft,14);
    rows.forEach(([name,vals,col],r)=>{
      const X=137+111*j,Y=52+r*H;
      if(!j)s+=textAt(75,Y+5,name,col,15,'end');
      if(r) g+=ln(X,Y-H+19,X,Y-19,j===k?col:'#445069',j===k?2:1);
      const lit=j===k&&focus.includes(r);
      if(lit)g+='<g class="ring">'+rect(X-51,Y-23,102,46,'none','#fff',9,'stroke-width="2"')+'</g>';
      g+=rect(X-47,Y-19,94,38,lit?col:col+(j===k?'38':'15'),lit?col:col+'60',7)+textAt(X,Y+5,fmt(vals[j],3),lit?'#15182e':col,16,'middle',650);
    });
    s+=pick(j,g);
  }
  return viewHeader(gate?'门控分支':'逐列计算',legend('点击任一列查看',orange))+svg(s,'四列输入、中间值和输出，可选列',265);
}
function indexView(x,k,y){
  let s='';
  const X=j=>112+123*j;
  ['输入 a',S.step===1?'偏移':'索引','输出 y'].forEach((label,j)=>s+=textAt(57,[46,181,245][j],label,soft,14,'end'));
  for(const j of [0,1,2,3].filter(j=>j!==k).concat(k)){
    const px=X(x[1][j]),py=X(j),clr=j===k?orange:'#677392';
    s+=`<path d="M${px} 64 C${px} 110 ${py} 112 ${py} 149" stroke="${clr}" stroke-width="${j===k?3:1.6}" fill="none"/>`;
    s+=`<path d="M${py-5} 145 l5 8 5 -8" stroke="${clr}" fill="none" stroke-width="2"/>`;
    s+=ln(py,195,py,217,clr,2);
  }
  for(let j=0;j<4;j++){
    const xx=X(j),on=x[1][k]===j;
    s+=textAt(xx,14,'['+j+']',on?mint:soft,13);
    if((j===k&&S.step!==1)||(on&&S.step===1)){
      const Y=[156,19,214][S.step];
      s+='<g class="ring">'+rect(xx-47,Y,94,S.step===0?38:48,'none','#fff',10,'stroke-width="2"')+'</g>';
    }
    s+=pick(j,rect(xx-43,23,86,41,on?mint:mint+'20',mint)+textAt(xx,49,x[0][j],on?'#102436':mint,17),'选择输入下标','srcidx');
    s+=pick(j,rect(xx-43,160,86,98,'transparent')+pill(xx,176,S.step===1?4*x[1][j]+' B':x[1][j],j===k?orange:soft,77)+rect(xx-43,218,86,40,j===k?orange:violet+'20',j===k?orange:violet)+textAt(xx,244,y[j],j===k?'#38250b':violet,17));
  }
  return viewHeader('索引映射',legend('选输出，再点输入改连线',mint))+svg(s,'选择输出，再点击输入可改变索引');
}
function barsView(op,x,k,y){
  const i=op.id, a=x[0], q=i===10, l2=i===45;
  const probs=i===46||i===51;
  let b=l2?a.map(t=>t*t):q?y.map(v=>v*trace(i,x,0).scale):y;
  const steps=trace(i,x,k).steps;
  const interim=S.step>0&&S.step<steps.length-1;
  if(interim)b=a.map((_,j)=>trace(i,x,j).steps[S.step].value);
  const peak=Math.max(...a.concat(b).filter(Number.isFinite).map(Math.abs),.0001);
  const ht=v=>v/peak*66,zero=130;
  let g=ln(28,zero,535,zero,'#5b6886');
  for(let j=0;j<4;j++){
    const px=89+129*j;
    let lane=rect(px-57,10,114,219,j===k?'#303451':'transparent',j===k?'#7868ba':'none',10);
    for(const [v,delta,c] of [[a[j],-25,violet],[b[j],25,mint]]){
      const h=Number.isFinite(v)?ht(v):0;
      lane+=rect(px+delta-15,Math.min(zero,zero-h),30,Math.max(1.5,Math.abs(h)),c,'none',4);
      const label=fmt(v,2);
      const labelY=zero-h+(h<0?18:-9);
      lane+='<g transform="translate('+ (px+delta)+' '+labelY+') scale('+Math.min(1,3.7/label.length)+' 1)">'+textAt(0,0,label,c,14)+'</g>';
    }
    lane+=textAt(px,27,'['+j+']',j===k?'white':soft,13);
    if(q) lane+=pill(px,256,'q = '+y[j],j===k?orange:soft,106);
    else if(i===51) lane+=pill(px,256,x[1][j]?'已屏蔽':fmt(100*y[j],1)+'%',x[1][j]?orange:mint,108);
    else if(probs) lane+=pill(px,256,fmt(100*y[j],2)+'%',mint,106);
    else if(!l2)lane+=textAt(px,259,'y = '+fmt(y[j],3),j===k?orange:soft,14);
    g+=pick(j,lane);
  }
  if(l2) g+=pill(280,255,'L2 = '+fmt(y[0]),orange,180);
  return viewHeader(q?'量化与重建':l2?'平方和归约':probs?'概率分布':'整行联动',legend(i===47?'概率 a':'输入 a',violet)+legend(interim?steps[S.step].name:l2?'平方':q?'重建值':probs?'概率':'输出 y',mint))+svg(g,'选中一列，调节下方滑块。每根柱子的准确值标在柱端。');
}
function matrixView(op,x,k,y){
  const row=Math.floor(k/3),col=k%3,j=Math.min(S.step,2);
  let g='';
  for(let m=0;m<3;m++){
    const start=12+197*m,c=[violet,mint,orange][m],arr=[x[0],x[1],y][m];
    g+=textAt(start+73,27,['A['+row+', :]','B[:, '+col+']','C['+row+', '+col+']'][m],c,16);
    for(let p=0;p<9;p++){
      const r=Math.floor(p/3),s=p%3,px=start+s*50,py=45+r*50;
      const line=m===0?r===row:m===1?s===col:p===k,lit=m===0?line&&s===j&&S.step<3:m===1?line&&r===j&&S.step<3:p===k;
      const tile=rect(px,py,46,46,lit?c:line?c+'3d':'#28344e',line?c:'#394764',7)+textAt(px+23,py+29,fmt(arr[p],2),lit?'#131c31':line?c:soft,16,'middle',650);
      g+=pick(p,tile,'选择矩阵元素',['ma','mb','lane'][m]);
    }
    if(m<2)g+=textAt(start+172,129,m?'=':'×',soft,24);
  }
  const summands=[0,1,2].map(z=>x[0][3*row+z]*x[1][3*z+col]);
  const parts=summands.slice(0,j+1);
  g+=textAt(280,226,(S.step===3?'写回 C  ·  ':'累加  ·  ')+parts.map(v=>v<0?'('+v+')':v).join(' + ')+' = '+sum(parts),orange,20);
  g+=textAt(280,258,'点击 C 选目标 · 点击 A 或 B 切换乘加项',soft,15);
  const batch=op.id===12?`<div class="mini">${[0,1].map(b=>`<button data-batch="${b}" class="${S.batch===b?'on':''}">批次 ${b}</button>`).join('')}</div>`:legend('3 × 3 局部示例',mint);
  return viewHeader('矩阵点积',batch)+svg(g,'矩阵 A、B 和 C。按行列高亮点积的参与元素。');
}
function artwork(op,x,k,y){
  const type=kind(op.id);
  if(type==='curve')return curveView(op,x,k);
  if(type==='matrix')return matrixView(op,x,k,y);
  if(type==='index')return indexView(x,k,y);
  if(type==='gate'||type==='lanes')return laneView(op,x,k,y,type==='gate');
  return barsView(op,x,k,y);
}
function controls(op,x,k) {
  const type=kind(op.id), idx=Math.min(2,S.step);
  if(type==='matrix') {
    const u=Math.floor(k/3)*3+idx,v=idx*3+k%3;
    return slider(0,x[0][u],u,`A[${Math.floor(k/3)},${idx}]`)+slider(1,x[1][v],v,`B[${idx},${k%3}]`);
  }
  let h='';
  for(let j=0;j<op.inputs;j++){
    const pos=op.id===6&&j===0?x[1][k]:k;
    if(op.id===51&&j===1){
      h+='<div class="mask">屏蔽'+x[1].map((v,p)=>`<button data-mask="${p}" aria-pressed="${!!v}" class="${v?'on':''}">[${p}]</button>`).join('')+'</div>'; continue;
    }
    const name=type==='curve'?(j===0?'输入 a':'上游 b'):(op.id===6&&j===1?'index':'abcd'[j])+`[${pos}]`;
    h+=slider(j,x[j][pos],pos,name);
  }
  return h;
}
