const test=require('node:test'),assert=require('node:assert/strict'),BP=require('./model.js');
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-10,`${a} != ${b}`);
test('Figure 7 schedule sends both directions of every edge once',()=>{
  const r=BP.run();assert.deepEqual(r.phases.map(p=>p.length),[4,4,2,4,4]);
  assert.equal(Object.keys(r.messages).length,18);
  for(const [f,x] of BP.edges){assert.ok(r.messages[BP.key(f,x)]);assert.ok(r.messages[BP.key(x,f)]);}
  assert.deepEqual(r.readyAt,{x1:4,x2:4,x3:3,x4:5,x5:5});
});
test('Teaching calculation and normalization match the independently enumerated joint',()=>{
  const r=BP.run();close(r.messages['C>x3'].values[1],.528);close(r.messages['C>x3'].values[0],.472);
  [5.664,7.920].forEach((v,i)=>close(r.raw.x3[i],v));close(r.exact.z,13.584);
  for(const x of BP.variables){close(r.raw[x][0]+r.raw[x][1],r.exact.z);r.beliefs[x].forEach((v,i)=>close(v,r.exact.beliefs[x][i]));}
});
test('Every message equals enumeration of its sender-side component',()=>{
  let seed=20260918;const random=()=>((seed=(1664525*seed+1013904223)>>>0)/2**32);
  for(let trial=0;trial<70;trial++){
    const p={a:random(),b:random(),q:random()},r=BP.run(p);
    assert.ok(r.maxError<1e-12);
    for(const m of Object.values(r.messages)){
      const seen=new Set([m.from]),queue=[m.from];
      while(queue.length){const node=queue.shift();for(const n of BP.neighbors(node)){if((node===m.from&&n===m.to)||seen.has(n))continue;seen.add(n);queue.push(n);}}
      const factors=[...seen].filter(n=>BP.scopes[n]);
      const vars=[...new Set([m.variable,...factors.flatMap(f=>BP.scopes[f])])];
      const sums=[0,0];for(const assignment of BP.assignments(vars)){const w=factors.reduce((v,f)=>v*BP.factor(f,assignment,p),1);sums[assignment[m.variable]]+=w;}
      sums.forEach((v,i)=>close(v,m.values[i]));
    }
    for(const x of BP.variables){close(r.raw[x][0]+r.raw[x][1],r.exact.z);close(r.beliefs[x][0]+r.beliefs[x][1],1);}
  }
});
test('Boundary priors and neutral XOR agree with exhaustive inference',()=>{
  for(const a of [0,.05,.5,.95,1])for(const b of [0,.05,.5,.95,1])for(const q of [.5,.85,.99,1]){const r=BP.run({a,b,q});assert.ok(r.maxError<1e-12);if(q===.5)r.messages['C>x3'].values.forEach(v=>close(v,.5));}
});
test('Partial beliefs equal inference over exactly the factors received so far',()=>{
  const r=BP.run();
  for(let phase=1;phase<=5;phase++)for(const v of BP.variables){
    const b=BP.beliefAt(r,v,phase),weights=[0,0];
    for(const assignment of BP.assignments(BP.variables))weights[assignment[v]]+=b.factors.reduce((w,f)=>w*BP.factor(f,assignment,r.p),1);
    BP.normalize(weights).forEach((n,i)=>close(n,b.belief[i]));
    assert.equal(b.complete,phase>=r.readyAt[v]);
    if(b.complete)b.belief.forEach((n,i)=>close(n,r.exact.beliefs[v][i]));
  }
  close(BP.beliefAt(r,'x3',1).belief[1],.5);
  close(BP.beliefAt(r,'x3',2).belief[1],15/27);
  close(BP.beliefAt(r,'x3',3).belief[1],7.92/13.584);
});
test('The two central messages summarize disjoint factor sets',()=>{
  assert.deepEqual(BP.senderSide('C','x3').factors,['A','B','C']);
  assert.deepEqual(BP.senderSide('x3','C').factors,['D','E']);
  assert.deepEqual(BP.senderSide('x4','D').factors,[]);
  const before=BP.run(),after=BP.run({a:.95,b:.05,q:.99});
  assert.deepEqual(before.messages['x3>C'].values,[12,15]);
  assert.deepEqual(before.messages['x3>C'].values,after.messages['x3>C'].values);
  assert.notDeepEqual(before.messages['C>x3'].values,after.messages['C>x3'].values);
});

test('The lamp table distinguishes a missing reading from a fixed reading',()=>{
  const counts=BP.lampTable();
  assert.deepEqual(counts.weights,[4,3]);
  close(counts.probabilities[1],3/7);
  close(BP.lampTable('0').probabilities[1],1/4);
  close(BP.lampTable('1').probabilities[1],2/3);
  assert.throws(()=>BP.lampTable('2'),RangeError);
  assert.deepEqual(BP.run().messages['D>x3'].values,counts.weights);
});
test('Every revealed switch sum is the sum of the visible products',()=>{
  const rows=BP.run().messages['C>x3'].terms;
  const cumulative=entries=>entries.map((_,i)=>entries.slice(0,i+1).reduce((s,r)=>s+r.weight,0));
  [[.238,.301,.319,.472],[.042,.399,.501,.528]].forEach((expected,state)=>{
    cumulative(rows[state]).forEach((v,i)=>close(v,expected[i]));
  });
});
test('Branch products give the displayed lamp weights and normalize to the joint result',()=>{
  const model=BP.run(),stages=BP.combine(model);
  assert.deepEqual(stages.map(s=>s.from),['D','E','C']);
  [[4,3],[12,15],[5.664,7.92]].forEach((weights,i)=>weights.forEach((v,j)=>close(v,stages[i].weights[j])));
  close(stages[2].probabilities[1],.5830388692579506);
  close(model.exact.rows.find(r=>Object.values(r.x).join('')==='01111').weight,2.856);
  assert.equal(model.exact.rows.filter(r=>r.x.x3).length,16);
});
test('Independent integer-weight enumeration reproduces all 32 example weights and five marginals',()=>{
  // These integer tables are the values printed in the lesson, scaled by 10, 10 and 100.
  const sums=Array.from({length:5},()=>[0,0]), model=BP.run();
  for(let n=0;n<32;n++){
    const bits=n.toString(2).padStart(5,'0').split('').map(Number);
    const [a,b,t,d,e]=bits;
    const w=[7,3][a]*[4,6][b]*(Number(a!==b)===t?85:15)*[3,1,1,2][2*t+d]*[2,1,1,4][2*t+e];
    close(model.exact.rows[n].weight,w/10000);
    bits.forEach((v,i)=>sums[i][v]+=w);
  }
  assert.deepEqual(sums,[[95970,39870],[52320,83520],[56640,79200],[68880,66960],[53600,82240]]);
  for(const [i,v] of BP.variables.entries()){
    for(const state of [0,1])close(model.beliefs[v][state],sums[i][state]/135840);
  }
});
test('Conditional rows remove the lamp bias from unknown sensors',()=>{
  for(const p of [{},{a:0,b:1,q:.99},{a:.32,b:.76,q:.54}]){
    const r=BP.run({...p,conditional:true});
    for(const f of ['D','E'])assert.deepEqual(r.messages[f+'>x3'].values,[1,1]);
    close(r.exact.z,1);
    assert.ok(r.maxError<1e-12);
    r.messages['C>x3'].values.forEach((v,i)=>close(r.beliefs.x3[i],v));
    for (const [i,row] of BP.run(p).exact.rows.entries()) {
      // Divide the original joint weights by both lamp-specific row sums.
      close(r.exact.rows[i].weight,row.weight/(row.x.x3?15:12));
    }
  }
  close(BP.run({conditional:true}).beliefs.x3[1],.528);
  close(BP.run().beliefs.x3[1],7.92/13.584);
});
