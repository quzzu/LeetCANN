"""Run from the repository with Python + NumPy + Node.js. No third-party JS modules."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from lab.reference import reference

js = """
const {trace,compute,initial,limits,kind}=require('./src/math.js');
const rows = [];
for (let op of require('../catalog.json')){
  let i=op.id;
  for(let t=0;t<9;t++){
    let x=initial(i,t%2);
    if(t>1) {
      for(let j=0;j<op.inputs;j++){
        let [l,h,d]=limits(i,j);
        x[j]=x[j].map((z,k)=>l+d*Math.floor(((k*13+t*21+i*7+j*19)%103)/102*(h-l)/d));
      }
      if(i===51) x[1][0]=0;
      if(i===47) {let sum=x[0].reduce((u,v)=>u+v);x[0]=x[0].map(u=>u/sum);}
      if(i===10&&t===4)x[0]=[0,0,0,0];
    }
    let y=compute(i,x);
    if(!y.every(Number.isFinite))throw Error('invalid output '+i);
    rows.push({i,x,y,steps:trace(i,x,0).steps.length});
  }
}
console.log(JSON.stringify(rows));
"""
rows=json.loads(subprocess.check_output(['node','-e',js],cwd=BASE))
assert len(rows)==52*9
for r in rows:
    i=r['i']
    x=[np.array(v,dtype=np.float64).reshape(3,3) if i in [11,12] else np.array([v],dtype=np.float64) for v in r['x']]
    if i==6: x[1]=x[1].astype(np.int32)
    if i==51: x[1]=np.where(x[1],-np.inf,0.)
    expected=reference(i,x)
    if isinstance(expected,tuple): expected=expected[0]
    np.testing.assert_allclose(r['y'],expected.ravel(),rtol=1e-10,atol=1e-10,err_msg=f"Lesson {i}")
    assert 3<=r['steps']<=6
print('PASS: 52 interactive lessons, 468 examples checked against lab.reference')
