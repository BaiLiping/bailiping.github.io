import {numberLabel} from "./bp-controls.js";
import {availabilityInputs} from "./bp-data.js?v=ett-damping1";
import {appendPhase} from "./message-player.js";

const softplus = x => Math.max(x,0) + Math.log1p(Math.exp(-Math.abs(x)));
const log2pi = Math.log(2*Math.PI);

function gaussian(dx,dy,p00,p01,p11) {
  const det = p00*p11 - p01*p01;
  const i00 = p11/det, i01 = -p01/det, i11 = p00/det;
  const quad = dx*(i00*dx+i01*dy) + dy*(i01*dx+i11*dy);
  return {logDensity:-log2pi-.5*Math.log(det)-.5*quad,i00,i01,i11};
}

export function ettSteps(frame, pass, measurement, target) {
  const edges = [], targets = new Set();
  for (let m=0; m<frame.measurements.length; m++) {
    if (measurement != null && measurement !== m) continue;
    for (let k=0; k<frame.offsets[m+1]-frame.offsets[m]; k++) {
      if (target != null && target !== k) continue;
      edges.push({m,k}); targets.add(k);
    }
  }
  const steps = [];
  if (pass === 0) appendPhase(steps,Array.from(targets,k=>({m:null,k})),"prior","prior","target");
  appendPhase(steps,edges,"cavity","target","factor");
  appendPhase(steps,edges,"claim","factor","measurement");
  appendPhase(steps,edges,"availability","measurement","factor");
  appendPhase(steps,edges,"likelihood","factor","target");
  return steps;
}

function edgeIndex(frame,pass,m,k) {
  return frame.passRows[pass]*frame.offsets.at(-1) + frame.offsets[m]+k;
}

// Replay the saved scan's sequential PDAF moment matching, omitting the recipient.
// The birth anchor uses the native likelihood integral, evaluated under N(z_own,P0).
export function ettCavity(frame,pass,m,k) {
  const p = frame.messageInputs.tracks[k], logC = p.logC ?? -Infinity;
  const own = frame.tracks[k].birthMeasurement;
  const anchor = own === m+1;
  if (pass === 0) return {shape:own == null ? "gaussian" : "uniform",mean:p.mean,P:p.P,
    logOdds:p.logOdds,logEvidence:0};
  const z = frame.measurements;
  let [x,y] = own == null ? p.mean : [z[own-1].x,z[own-1].y];
  let [p00,p01,p11] = own == null ? p.P : p.Y;
  const [y00,y01,y11] = p.Y;
  const weights = [], limit = own == null ? z.length : own-1;
  for (let j=0; j<limit; j++) {
    if (j === m) continue;
    const logWeight = logC + frame.logAlpha[edgeIndex(frame,pass-1,j,k)];
    const score = logWeight + gaussian(z[j].x-x,z[j].y-y,p00+y00,p01+y01,p11+y11).logDensity;
    if (score > -60) weights.push({j,logWeight,score});
  }
  weights.sort((a,b)=>b.score-a.score);
  let logEvidence = 0;
  for (const {j,logWeight} of weights) {
    const dx = z[j].x-x, dy = z[j].y-y;
    const {logDensity,i00,i01,i11} = gaussian(dx,dy,p00+y00,p01+y01,p11+y11);
    const eta = logWeight + logDensity;
    if (eta < -40) continue;
    logEvidence += softplus(eta);
    const w = Math.exp(-softplus(-eta));
    if (w <= 1e-12) continue;
    const k00=p00*i00+p01*i01, k01=p00*i01+p01*i11;
    const k10=p01*i00+p11*i01, k11=p01*i01+p11*i11;
    const d0=k00*dx+k01*dy, d1=k10*dx+k11*dy, spread=w*(1-w);
    const pk00=p00*k00+p01*k01, pk01=p00*k10+p01*k11, pk11=p01*k10+p11*k11;
    x += w*d0; y += w*d1;
    p00 += -w*pk00+spread*d0*d0; p01 += -w*pk01+spread*d0*d1; p11 += -w*pk11+spread*d1*d1;
  }
  if (anchor) return {shape:"anchor",logEvidence};
  let logOdds = p.logOdds;
  if (own != null) logOdds += frame.logAlpha[edgeIndex(frame,pass-1,own-1,k)] + logC-frame.messageInputs.logArea;
  return {shape:"gaussian",mean:[x,y],P:[p00,p01,p11],logOdds:logOdds+logEvidence,logEvidence};
}

export function describeEtt(frame,pass,step) {
  const {m,k,kind} = step, track = frame.tracks[k], p = frame.messageInputs.tracks[k];
  const own = track.birthMeasurement === m+1;
  const names = {target:(track.birthMeasurement == null ? "Legacy #" : "New #")+track.uid,
    prior:"Prior q", factor:(own ? "Birth factor g" : "Factor h")+" (#"+track.uid+", b"+(m+1)+")",
    measurement:"Measurement b"+(m+1)};
  let label,exact,note,fields;
  const vector = values => values.map(numberLabel).join(", ");
  if (kind === "prior") {
    label = "Prior log odds"; exact = p.logOdds;
    note = "Saved scan prior · sent once before the first association pass.";
    fields = () => p.mean ? [["Position mean (m)",vector(p.mean)],["P [xx, xy, yy] (m²)",vector(p.P)]]
      : [["Uniform position log density", -frame.messageInputs.logArea]];
  } else if (kind === "cavity") {
    const c = ettCavity(frame,pass,m,k);
    if (c.shape === "anchor") {
      label = "Anchor log evidence"; exact = c.logEvidence;
      note = "Replayed extrinsic state message · birth prior times the other return factors. The filter integrates them conditional on the anchor.";
      fields = () => [["Prior log odds",p.logOdds],["Uniform position log density",-frame.messageInputs.logArea],
        ["Anchor-conditioned log evidence",c.logEvidence]];
    } else {
      label = "Extrinsic log odds"; exact = c.logOdds;
      note = c.shape === "uniform" ? "Initial state message · uniform birth position over the sensor area."
        : "Replayed extrinsic state message · the Gaussian position and existence exclude the receiving factor.";
      fields = () => c.shape === "uniform" ? [["Uniform position log density",-frame.messageInputs.logArea]]
        : [["Position mean (m)",vector(c.mean)],["P [xx, xy, yy] (m²)",vector(c.P)],["Other-return log evidence",c.logEvidence]];
    }
  } else {
    const e = edgeIndex(frame,pass,m,k);
    if (kind === "claim") {
      label = "Log claim"; exact = frame.logClaim[e];
      note = "Recorded · the factor-to-assignment message β scores this target as the source of the return.";
      fields = () => [["log β(b = #"+track.uid+")",exact],["log β(other assignment)",0]];
    } else if (kind === "availability") {
      const damped = frame.newWeight===.5;
      const inputs = damped ? availabilityInputs(frame,pass,m,k) : null;
      label = damped ? "Log availability sent" : "Log availability"; exact = frame.logAlpha[e];
      note = damped ? (pass ? "Recorded · ("+numberLabel(inputs.previous)+" previous + "+numberLabel(inputs.fresh)
        +" fresh) / 2 ≈ "+numberLabel(inputs.sent)+" sent."
        : "Recorded · the first pass sends its fresh availability of "+numberLabel(inputs.sent)+".")
        : "Recorded · availability = "+numberLabel(Math.exp(exact))+". The return combines the other targets’ claims and clutter.";
      fields = () => {
        const values = [];
        if (damped) {
          values.push(["Previous sent α",inputs.previous],["Fresh α from current claims",inputs.fresh],["Sent α",inputs.sent]);
        }
        values.push([damped ? "Current log weight · clutter" : "log ν(clutter)",0]);
        for (let j=0; j<frame.offsets[m+1]-frame.offsets[m]; j++) {
          if (!damped || j!==k) values.push([damped ? "Current competitor log weight · #"+frame.tracks[j].uid : "log ν(#"+frame.tracks[j].uid+")",
            j===k ? 0 : frame.logClaim[edgeIndex(frame,pass,m,j)]]);
        }
        return values;
      };
    } else {
      const logScale = frame.logAlpha[e] + (p.logC ?? -Infinity);
      const logPeak = logScale + gaussian(0,0,...p.Y).logDensity;
      label = "Log factor weight at x = z"; exact = own ? logPeak : softplus(logPeak);
      note = "Reconstructed state function · absent weight 1 and present weight "
        +(own ? "α c N(z; x, Y)." : "1 + α c N(z; x, Y).")+" The displayed value evaluates it at the return position.";
      fields = () => [["Return z (m)",vector([frame.measurements[m].x,frame.measurements[m].y])],
        ["Y [xx, xy, yy] (m²)",vector(p.Y)],["log c",p.logC ?? -Infinity],["log availability α",frame.logAlpha[e]]];
    }
  }
  return {from:names[step.from],to:names[step.to],label,value:numberLabel(exact),exact,note,fields};
}
