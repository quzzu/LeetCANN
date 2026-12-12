// Check ownership, pipeline order and K coverage for every UI shape and version.
const { plan, counts } = require('./src/schedule.js');
const assert = require('node:assert/strict');
const ops = require('../catalog.json');
const vector = [5,9,17,32].flatMap(rows=>[64,128,255,256,257,512,1024].map(width=>({rows,width})));
const matrix = [32,64,96,128].map(K=>({K}));
const count = {shapes:0,blocks:0,outputs:0};

function checkVector(op,s,p) {
  const calls = p.chunks.flatMap(frame=>frame.slice(0,3).filter(x=>x!==null));
  assert.equal(calls.length,3*p.local.length);
  const cache=Number(s.version===4 && op.shared>0);
  for(let k=0;k<3;k++){
    const trace = p.chunks.map(frame=>frame[k]).filter(x=>x!==null);
    assert.deepEqual(trace,p.local);
    p.local.forEach((job,t)=>{
      const tick = s.version===4 ? t+k+cache : t*3+k;
      assert.equal(p.chunks[tick][k],job);
    });
  }
}

function checkMatrix(op,s,p,done) {
  for(let unit=0;unit<p.local.length;unit++){
    const cur=plan(op,{...s,unit});
    const {tile,span,col,row,batch,chunks}=cur;
    const stores=chunks.filter(f=>f[4]==='c');
    assert.equal(stores.length,span/tile);
    assert.equal(chunks.filter(f=>f[4]==='a').length,s.version===4?1:s.K/tile);
    for(let n=0;n<span;n+=tile){
      const key=[batch,row*tile,col*span+n].join(',');
      assert(batch>=0&&batch<(op.id===12?2:1));
      assert(row*tile+tile<=64 && col*span+n+tile<=128);
      assert(!done.has(key)); done.add(key);
      let k=0,writes=0,ready=false;
      for(const [x,z,size,,stage] of chunks.filter(f=>f[0]===n)){
        if(stage==='b'){assert.equal(z,k);ready=true;}
        if(stage==='m'){
          assert(ready&&!writes&&z===k);ready=false;k+=size;
        }
        if(stage==='c'){assert.equal(k,s.K);writes++;}
      }
      assert.equal(writes,1);
    }
  }
}

assert.equal(ops.length,52);
for(const op of ops){
  const cube=op.layout==='Cube';
  for(const shape of cube?matrix:vector) for(const cap of [1,2,3,4,6,8]) for(const v of [1,2,3,4]){
    const state={...shape,cap,version:v,unit:0,block:0};
    const first=plan(op,state);
    const flat=op.layout==='Flat'&&v>=3;
    const expected=cube?(op.id===12?2:1)*[0,32,32,8,4][v]:
      flat?Math.ceil(shape.rows*shape.width/1024):shape.rows;
    assert.equal(first.jobs,expected);
    assert.equal(first.blocks,v===1?1:Math.min(cap,expected));
    const [jobs,longest,reads,num]=counts(op,state);
    assert.equal(jobs,expected);
    assert.equal(longest,Math.ceil(expected/first.blocks));
    if(cube){
      const mmads=(op.id===12?2:1)*[0,32*shape.K/16,32*shape.K/16,8*shape.K/32,8][v];
      assert.equal(reads,v===4?expected:mmads);
      assert.equal(num,mmads);
    } else {
      const all=expected*op.inputs-(v===4?(expected-first.blocks)*op.shared:0);
      assert.equal(reads,all);
      const aligned=v<3?0:shape.width%8===0?all:
        flat?(expected-1)*Math.ceil(shape.rows*shape.width%8===0?op.inputs:1)+(shape.rows*shape.width%8===0?op.inputs:0):0;
      assert.equal(num,aligned);
    }
    const done = new Set(), owned=new Set();
    for(let b=0;b<first.blocks;b++){
      const s={...state,block:b},p=plan(op,s);
      const q=Math.floor(expected/first.blocks), rem=expected%first.blocks;
      assert.equal(p.local.length,q+Number(b<rem));
      p.local.forEach((job,n)=>{
        assert.equal(job,cube||v<=2?b+n*first.blocks:b*q+Math.min(b,rem)+n);
        assert(!owned.has(job));owned.add(job);
      });
      if(cube)checkMatrix(op,s,p,done);
      else checkVector(op,s,p);
      count.blocks++;
    }
    assert.equal(owned.size,expected);
    if(cube)assert.equal(done.size,expected*(v===4?2:1));
    count.shapes++;
    count.outputs+=done.size;
  }
}
console.log('PASS: 208 schedules, '+count.shapes+' configurations, '+count.blocks+' blocks, '+count.outputs+' Cube output tiles');
