const {test} = require('node:test')
const assert = require('node:assert/strict')
const {trackLevel, scalarPosterior, covarianceGeometry, eigen2} = require('../live/model.js')
const {solve, wls, variational} = require('../live/families.js')

function near(a, b) {
  assert.ok(Math.abs(a-b) < 1e-9, a + ' differs from ' + b)
}

// Independent check. Assemble the full trajectory least-squares normal equations
// for each prefix, including the initial state. No forward recursion here.
function batch(rows, Q, R) {
  const n = rows.length
  const J = Array.from({length:n}, () => Array(n).fill(0))
  const h = Array(n).fill(0)
  J[0][0] = 1/.64
  h[0] = 10/.64
  for (let k=1; k<n; k++) {
    J[k-1][k-1] += 1/Q
    J[k][k] += 1/Q
    J[k-1][k] = J[k][k-1] = -1/Q
    if (rows[k].z !== null) {
      J[k][k] += 1/R
      h[k] += rows[k].z/R
    }
  }
  const last = Array(n).fill(0)
  last[n-1] = 1
  return {mean: solve(J,h).at(-1), variance: solve(J,last).at(-1)}
}

test('every one of 252 filtered means and variances agrees with a separate batch fit', () => {
  for (const Q of [.01,.36,1.5]) for (const R of [.1,1,4]) for (const outage of [false,true]) {
    const rows = trackLevel({Q,R,outage})
    assert.equal(rows.length,15)
    for (const r of rows.slice(1)) {
      const expected = batch(rows.slice(0,r.k+1),Q,R)
      near(r.mean, expected.mean)
      near(r.variance, expected.variance)
      near(r.P, rows[r.k-1].variance + Q)
      if (r.z === null) {
        assert.equal(r.innovation, null)
        assert.equal(r.K, null)
        near(r.mean,r.prediction)
        near(r.variance,r.P)
      } else {
        near(r.variance,(1-r.K)**2*r.P+r.K**2*R)
        near(r.mean,r.prediction+r.K*r.innovation)
      }
    }
  }
})

test('worked example reproduces the equal-weight first reading and both step 9 gains', () => {
  const rows = trackLevel(), full = trackLevel({outage:false})
  near(rows[1].mean,11)
  near(rows[1].variance,.5)
  assert.deepEqual(rows.slice(0,6),full.slice(0,6))
  assert.deepEqual(rows.filter(r=>r.k && r.z===null).map(r=>r.k),[6,7,8])
  near(rows[8].variance-rows[5].variance,3*.36)
  near(rows[9].z,full[9].z)
  near(rows[9].K,.6536042858231319)
  near(full[9].K,.44642238754996105)
  near(rows[9].mean,13.998415344058678)
  assert.ok(trackLevel({R:4})[9].K < rows[9].K)
  assert.ok(trackLevel({Q:1.5})[9].K > rows[9].K)
})

test('a constant state gains no process uncertainty, future readings cannot affect the past', () => {
  const rows = trackLevel({Q:0})
  let precision = 1/.64, info = 10/.64
  for (const r of rows) {
    if (r.z !== null) { precision++; info+=r.z }
    near(r.variance,1/precision)
    near(r.mean,info/precision)
  }
  const samples = [11,10,null,9]
  const short = trackLevel({samples})
  assert.deepEqual(trackLevel({samples:[...samples,99]}).slice(0,-1),short)
  for (const invalid of [{R:0},{Q:-.1},{Q:Infinity},{R:NaN}]) {
    assert.throws(()=>trackLevel(invalid),RangeError)
  }
})

test('shared scalar, WLS and variational defaults give the same estimate and spread', () => {
  const s = scalarPosterior({priorMean:-1.2,priorSigma:1.35,measurement:2.1,measurementSigma:.75})
  near(s.R,.5625)
  near(s.K,81/106)
  near(s.postMean,wls().optimum)
  near(s.postVar,wls().variance)
  near(s.postMean,variational().post.mean)
  near(s.postVar,variational().post.variance)
  for (const mu of Object.values(s.routes)) near(mu,s.postMean)
})

test('2D geometry agrees with information form and the determinant lemma', () => {
  for (const angleDeg of [0,28,90,135,180]) for (const rho of [-.9,0,.5,.9])
  for (const measurementSigma of [.15,1,2.2]) for (const z of [-3.5,0,3.5]) {
    const r = covarianceGeometry({sx:2,sy:1,angleDeg,rho,measurementSigma,z})
    const R = measurementSigma**2
    const J0 = [[1,-2*rho],[-2*rho,4]].map(row=>row.map(x=>x/(4*(1-rho**2))))
    const J = J0.map((row,i)=>row.map((v,j)=>v+r.h[i]*r.h[j]/R))
    const h = J0.map(([a,b],i)=>a*r.m[0]+b*r.m[1]+r.h[i]*z/R)
    const mean = solve(J,h)
    for (let i=0;i<2;i++) {
      near(r.mp[i],mean[i])
      const col = solve(J,[+(i===0),+(i===1)])
      for(let j=0;j<2;j++) near(r.Pp[j][i],col[j])
    }
    const {l1,l2} = eigen2(r.Pp)
    near(l1*l2,r.Pp[0][0]*r.Pp[1][1]-r.Pp[0][1]**2)
    near(r.areaRatio,Math.sqrt(R/r.S))
  }
})
