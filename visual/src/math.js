/* The mathematical view uses one representative row with four lanes.
   No performance or machine state is inferred from these calculations. */
'use strict';
const sum = xs => xs.reduce((s,x)=>s+x,0);
const mean = xs => sum(xs)/xs.length;
const clip = (x,l,h) => Math.max(l,Math.min(x,h));
const sig = x => 1/(1+Math.exp(-x));
const gelu = x => .5*x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+.044715*x**3)));
const sp = x => Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)));
const f32 = Math.fround;
const even = x => {
  const p = Math.floor(x);
  return x-p===.5 ? p+(Math.abs(p)%2) : Math.round(x);
};
const fmt = (x,n=4) => {
  if(!Number.isFinite(x)) return x<0?'−∞':'∞';
  if(Math.abs(x)<1e-12) return '0';
  if(Math.abs(x)>=1e5 || (Math.abs(x)<Math.pow(10,-n)/2)) return x.toExponential(2);
  return String(+x.toFixed(n));
};
const fixed = x => Math.abs(x)<1e-7?'0.00':x.toFixed(2);
const kind = id => {
  if([11,12].includes(id)) return 'matrix';
  if(id===6) return 'index';
  if(id===10) return 'quant';
  if([7,8,9,45,46,47,48,49,50,51].includes(id)) return 'bars';
  if([2,3,4,52].includes(id)) return 'gate';
  if([5,29,32].includes(id)||(id>=37&&id<=44)) return 'lanes';
  return 'curve';
};
function initial(i,batch=0) {
  if(i===11||i===12) return batch===0?
    [[1,2,-1,3,1,2,0,-2,1],[2,-1,0,1,3,1,-2,1,2]]:
    [[2,-1,0,0,2,1,1,1,-2],[1,0,2,2,1,3,1,2,-1]];
  const a=[-2,-.5,1,3], b=[.5,-1,2,1], c=[1,.5,2,.25], d=[1,0,-1,0];
  if(i===1) a[2]=2;
  if(i===6) {a.splice(0,4,8,3,6,5); b.splice(0,4,3,0,3,1);}
  if(i===10) a.splice(0,4,-127,1.5,2.5,48);
  if([27,30,31,47].includes(i)) a.splice(0,4,.1,.2,.3,.4);
  if([35,36].includes(i)) a.splice(0,4,.25,1,2,4);
  if(i===39) b.splice(0,4,2,1,.5,4);
  if(i===51) b.splice(0,4,0,1,0,0); // UI uses true=1. Map to negative infinity before exponentiation.
  if(i===52) {a[2]=3;b[2]=4;}
  if(i===15) a[2]=5;
  if(i===46) a[2]=1.5;
  return [a,b,c,d];
}
function limits(i,j) {
  if(i===6&&j===1) return [0,3,1];
  if(i===51&&j===1) return [0,1,1];
  if(i===10) return [-150,150,.5];
  if([11,12].includes(i)) return [-6,6,1];
  if(i===27&&j===0) return [0,1,.01];
  if(i===30) return [-.2,1.2,.01];
  if(i===31&&j===0) return [.05,.95,.01];
  if(i===47&&j===0) return [0,1,.01];
  if(i===35||i===39&&j===1||i===44&&j===2) return [.125,6,.025];
  if(i===36) return [0,6,.05];
  if(i===15) return [-3,9,.1];
  if(i===1) return [-4,4,.05];
  if(i===6) return [-10,10,1];
  return [-5,5,.05];
}
// Each record describes a genuine intermediate value and the expression producing it.
function trace(i,x,k) {
  const [A,B=[],C=[],D=[]]=x;
  const a=A[k], b=B[k], c=C[k], d=D[k], p=fmt(a), q=fmt(b);
  const steps=[];
  const step=(name,expr,value)=>{steps.push({name,expr,value});return value;};
  const out=(expr,val)=>step('得到输出 y',expr,val);
  const prod=(x,y)=>out(fmt(x)+' × '+fmt(y),x*y);
  const read=()=>step('读取输入','a['+k+']',a);
  const sigmoid=(v,z=1)=>step('计算 Sigmoid','1 / (1 + exp('+fmt(-z*v)+'))',sig(z*v));
  const diff=()=>step('计算差值',p+' − ('+q+')',a-b);
  const forwardGelu=()=>{const t=Math.sqrt(2/Math.PI)*(a+.044715*a**3);
    step('计算三次近似','√(2/π) · (a + 0.044715a³)',t);
    return step('得到 GELU','0.5a · (1 + tanh('+fmt(t)+'))',gelu(a));};
  let t,h,r,z,u,v;
  switch(i){
    case 1: read();t=step('截断负值','max('+p+', 0)',Math.max(a,0));step('对结果平方',fmt(t)+'²',t*t);break;
    case 2: step('读取右半行','b['+k+']',b);t=sigmoid(b);prod(a,t);break;
    case 3: read();t=sigmoid(a);u=step('激活左半行',p+' × '+fmt(t),a*t);prod(u,b);break;
    case 4: read();prod(forwardGelu(),b);break;
    case 5: step('读取预测值','a['+k+']',a);t=diff();out('('+fmt(t)+')²',t*t);break;
    case 6: step('读取索引','index['+k+']',b);step('换算字节偏移',q+' × 4 B',b*4);out('a['+b+']',A[b]);break;
    case 7: case 8: case 48:
      h=i===8?A.map((u,j)=>u+B[j]):A;
      if(i===8) step('残差相加',p+' + ('+q+')',h[k]);
      else step('当前元素平方','('+p+')²',a*a);
      t=step('整行平方均值',(i===8?'Σ hⱼ² / ':'Σ aⱼ² / ')+A.length,mean(h.map(x=>x*x)));
      r=step('计算 rstd','1 / √('+fmt(t)+' + 10⁻⁶)',1/Math.sqrt(t+1e-6));
      u=i===8?c:i===48?1+b:b;
      out('('+fmt(h[k])+') × '+fmt(r)+' × '+fmt(u),h[k]*r*u);break;
    case 9: case 49: case 50:
      h=i===49?A.map((x,j)=>x+B[j]):A;
      if(i===49)step('残差相加',p+' + ('+q+')',h[k]);
      t=step('整行均值 μ',(i===49?'Σ hⱼ / ':'Σ aⱼ / ')+h.length,mean(h));
      v=step('总体方差',i===49?'mean((h − μ)²)':'mean((a − μ)²)',mean(h.map(x=>(x-t)**2)));
      r=step('计算 rstd','1 / √('+fmt(v)+' + 10⁻⁵)',1/Math.sqrt(v+1e-5));
      z=step('中心化并缩放',i===49?'(h − μ) × rstd':'(a − μ) × rstd',(h[k]-t)*r);
      u=i===49?c:i===50?1+b:b;
      out(fmt(z)+' × '+fmt(u)+' + ('+fmt(i===49?d:c)+')',z*u+(i===49?d:c));break;
    case 10: {
      const row=A.map(f32), peak=Math.max(...row.map(Math.abs));
      step('找绝对值上界','max(abs(a))',peak);
      t=step('求量化步长',peak===0?'全零行取 1':fmt(peak)+' / 127',peak===0?1:f32(peak/127));
      z=step('缩放到整数域','FP32(a × FP32(1 / scale))',f32(row[k]*f32(1/t)));
      u=step('就近取整，平分取偶','roundEven('+fmt(z,6)+')',even(z));
      step('反量化对照','q × scale',u*t);
      return {steps,y:u,recon:u*t,scale:t};
    }
    case 11: case 12: {
      let acc=0; const row=Math.floor(k/3),col=k%3;
      for(let j=0;j<3;j++){
        const m=A[3*row+j],n=B[3*j+col];
        step('累加 k = '+j,fmt(acc)+' + ('+fmt(m)+') × ('+fmt(n)+')',acc+=m*n);
      }
      step('写回 C','C['+row+', '+col+']',acc);break;
    }
    case 13: read();step('比较零点',p+' > 0 ?  1 : 0',+(a>0));out('max(a, 0)',Math.max(a,0));break;
    case 14: read();t=step('选择斜率',a<0?'负半轴取 1/8':'非负半轴取 1',a<0?.125:1);prod(a,t);break;
    case 15: read();t=step('限制下界','max(a, 0)',Math.max(0,a));out('min('+fmt(t)+', 6)',Math.min(t,6));break;
    case 16: t=step('线性映射',p+' / 6 + 0.5',a/6+.5);z=step('限制下界','max(t, 0)',Math.max(0,t));out('min(t, 1)',Math.min(1,z));break;
    case 17: read();t=step('取负后求指数','exp('+fmt(-a)+')',Math.exp(-a));out('1 / (1 + '+fmt(t)+')',sig(a));break;
    case 18: case 25: read();prod(a,sigmoid(a,i===25?1.702:1));break;
    case 19: case 20: case 21:
      read();u=i===20?2:i===21?1.67326324235438:1;
      t=step('限制指数输入',i===20?'min(a, 0) / 2':'min(a, 0)',Math.min(a,0)/(i===20?2:1));
      z=step('计算负半轴分量',fmt(u)+' × (exp(t) − 1)',u*Math.expm1(t));
      out(i===21?'1.0507 × (ReLU(a) + z)':'ReLU(a) + z',(Math.max(a,0)+z)*(i===21?1.05070098735548:1));break;
    case 22: t=step('限制指数范围','exp(−abs(a))',Math.exp(-Math.abs(a)));z=step('计算校正量','ln(1 + '+fmt(t)+')',Math.log1p(t));out('max(a, 0) + 校正量',Math.max(a,0)+z);break;
    case 23: read();t=step('求分母','1 + abs('+p+')',1+Math.abs(a));out(p+' / '+fmt(t),a/t);break;
    case 24: t=step('计算 Softplus','ln(1 + exp(a))',sp(a));z=step('计算门值','tanh('+fmt(t)+')',Math.tanh(t));prod(a,z);break;
    case 26:read();forwardGelu();break;
    case 27: read();t=step('局部导数','a × (1 − a)',a*(1-a));prod(t,b);break;
    case 28:t=sigmoid(a);z=step('SiLU 的局部导数','σ + a × σ × (1 − σ)',t+a*t*(1-t));prod(z,b);break;
    case 29: t=diff();z=step('平方差的导数','2 × ('+fmt(t)+')',2*t);prod(z,c);break;
    case 30:t=step('夹紧概率','clip(a, 0.01, 0.99)',clip(a,.01,.99));z=step('换算几率','z / (1 − z)',t/(1-t));out('ln('+fmt(z)+')',Math.log(z));break;
    case 31: t=step('计算分母','a × (1 − a)',a*(1-a));z=step('取倒数','1 / '+fmt(t),1/t);prod(z,b);break;
    case 32: t=step('调整缩放系数','1 + ('+q+')',1+b);z=step('缩放特征','a × (1 + b)',a*t);out(fmt(z)+' + ('+fmt(c)+')',z+c);break;
    case 33:read();step('取符号','sign(a)',Math.sign(a));out('abs(a)',Math.abs(a));break;
    case 34:read();step('换到底数 2','a / ln(2)',a/Math.LN2);out('exp('+p+')',Math.exp(a));break;
    case 35:read();step('检查输入域','a > 0 ? 1 : 0',+(a>0));out('ln('+p+')',Math.log(a));break;
    case 36:read();step('检查输入域','a ≥ 0 ? 1 : 0',+(a>=0));out('√'+p,Math.sqrt(a));break;
    case 37:case 38:case 39:case 40:case 41:
      read();step('读取配对元素','b['+k+']',b);
      out(['a + b','a × b','a / b','max(a, b)','min(a, b)'][i-37],[a+b,a*b,a/b,Math.max(a,b),Math.min(a,b)][i-37]);break;
    case 42:t=step('计算位移','b − a',b-a);z=step('沿位移前进 25%','0.25 × (b − a)',t/4);out('a + 位移 × 0.25',a+z);break;
    case 43:case 44:t=step('组合 b 和 c',i===43?'b × c':'b / c',i===43?b*c:b/c);z=step('缩放中间值','0.5 × ('+fmt(t)+')',t/2);out('a + ('+fmt(z)+')',a+z);break;
    case 45:step('当前元素平方','a²',a*a);t=step('整行累加','Σ aⱼ²',sum(A.map(x=>x*x)));out('√'+fmt(t),Math.sqrt(t));break;
    case 46:case 51:{
      const scores=i===51?A.map((v,j)=>B[j]?-Infinity:v/2):A;
      if(i===51) step('缩放并屏蔽',b?'屏蔽位置取 −∞':'a × 0.5',scores[k]);
      const max=Math.max(...scores);
      step('最大值平移','score − '+fmt(max),scores[k]-max);
      const e=scores.map(x=>Math.exp(x-max));
      step('计算指数','exp(score − max)',e[k]);
      step('求分母','Σ exp(scoreⱼ − max)',sum(e));
      out(fmt(e[k])+' / '+fmt(sum(e)),e[k]/sum(e));break;
    }
    case 47:t=step('逐项相乘','a × b',a*b);z=step('整行内积','Σ aⱼ × bⱼ',sum(A.map((x,j)=>x*B[j])));t=step('移除公共项','b − 内积',b-z);prod(a,t);break;
    case 52:t=step('左侧限幅','min(a, 2)',Math.min(a,2));u=step('右侧限幅并平移','clip(b, −2, 2) + 1',clip(b,-2,2)+1);z=step('计算门控','z × σ(1.702z)',t*sig(1.702*t));prod(z,u);break;
    default: throw Error('Unknown lesson '+i);
  }
  return {steps,y:steps[steps.length-1].value};
}
function compute(i,x) {
  return Array.from({length:kind(i)==='matrix'?9:i===45?1:4},(_,j)=>trace(i,x,j).y);
}
if(typeof module!=='undefined') module.exports={initial,trace,compute,limits,kind,even};
