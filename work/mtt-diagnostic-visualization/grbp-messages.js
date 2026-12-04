import {numberLabel} from "./bp-controls.js";
import {appendPhase} from "./message-player.js";

export function grbpSteps(frame,pass,group,track) {
  const groups = [], edges = [];
  frame.groups.forEach((_,m) => {
    if (group != null && m !== group) return;
    groups.push({m,k:null});
    frame.tracks.forEach((_,k) => {
      if (track == null || k === track) edges.push({m,k});
    });
  });
  const steps = [];
  if (pass === 0) {
    appendPhase(steps,groups,"leaf","newborn","birth");
    appendPhase(steps,groups,"weight","birth","measurement");
  }
  if (frame.changes.length) {
    appendPhase(steps,edges,"claim","target","factor");
    appendPhase(steps,edges,"relayClaim","factor","measurement");
    appendPhase(steps,edges,"availability","measurement","factor");
    appendPhase(steps,edges,"relayAvailability","factor","target");
  }
  if (pass === Math.max(0,frame.changes.length-1)) {
    appendPhase(steps,edges,"finalClaim","target","factor");
    appendPhase(steps,edges,"relayFinal","factor","measurement");
    appendPhase(steps,groups,"birthReturn","measurement","birth");
    appendPhase(steps,groups,"birthUpdate","birth","newborn");
  }
  return steps;
}

export function describeGrbp(frame,pass,step) {
  const {m,k,kind} = step, group = frame.groups[m], g = "G"+(m+1);
  const track = k == null ? "" : "#"+frame.tracks[k].uid;
  const names = {target:"Legacy "+track,factor:"Factor Ψ ("+track+", "+g+")",
    measurement:"Group "+g,birth:"Birth factor ("+g+")",newborn:"New #"+group.uid};
  let exact,label,note,fields;
  switch (kind) {
    case "leaf":
      exact = 1; label = "Unit message";
      note = "Implicit leaf message · this new target has only its birth factor as a neighbor.";
      break;
    case "weight":
      exact = group.xi; label = "Local weight ξ";
      note = "Recorded before BP · the group’s unassigned weight combines clutter and its own birth proposal.";
      fields = () => [["No legacy assignment",group.xi],["Each legacy assignment",1]];
      break;
    case "claim": case "relayClaim":
      exact = frame.claim[pass][m][k]; label = "Claim ratio";
      note = kind === "claim" ? "Recorded target-to-group ratio · the target compares this group with a miss and its other groups."
        : "Consistency relay · Ψ passes the same recorded ratio to the group’s assignment variable.";
      fields = () => kind === "claim" ? [["Miss weight β₀",frame.beta[0][k]],["Group weight β",frame.beta[m+1][k]]]
        : [["Group assigned to "+track,exact],["Other assignment",1]];
      break;
    case "availability": case "relayAvailability":
      exact = frame.kappa[pass][m][k]; label = "Availability κ";
      note = kind === "availability" ? "Recorded group-to-target ratio · the group combines its local weight ξ and competing claims."
        : "Consistency relay · Ψ passes the same recorded κ to the target’s assignment variable.";
      fields = () => kind === "availability" ? [["Unassigned weight ξ",group.xi],...frame.tracks.map((t,i)=>
        ["Group assigned to #"+t.uid,i===k ? 1 : frame.claim[pass][m][i]])]
        : [["Target assigned to "+g,exact],["Other assignment",1]];
      break;
    case "finalClaim": case "relayFinal":
      exact = frame.finalClaim[m][k]; label = "Final claim ratio";
      note = kind === "finalClaim" ? "Recorded after convergence · the target reevaluates its claim using the final κ."
        : "Final consistency relay · this recomputed claim contributes to the birth normalizer.";
      fields = () => kind === "finalClaim" ? [["Miss weight β₀",frame.beta[0][k]],["Group weight β",frame.beta[m+1][k]]]
        : [["Group assigned to "+track,exact],["Other assignment",1]];
      break;
    case "birthReturn":
      exact = group.iota; label = "Birth normalizer ι";
      note = "Recorded final normalization · ι = 1 / (1 + sum of final legacy claims).";
      fields = () => [["Unassigned weight",1],...frame.tracks.map((t,i)=>["Group assigned to #"+t.uid,frame.finalClaim[m][i]])];
      break;
    case "birthUpdate":
      exact = group.r; label = "Final P(exists)";
      note = "Recorded final update · the normalized birth-factor message at this leaf gives its posterior existence.";
      fields = () => [["Birth normalizer ι",group.iota],["Newborn reported",group.reported ? "Yes" : "No"]];
      break;
  }
  return {from:names[step.from],to:names[step.to],label,value:numberLabel(exact),exact,note,fields};
}
