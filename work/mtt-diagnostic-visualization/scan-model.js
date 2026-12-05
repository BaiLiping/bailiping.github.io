import {getTrackRun, getScanContext, getEttPriors} from "./run-data.js?v=ett-damping1";
import {describeEtt} from "./ett-messages.js?v=ett-damping1";
import {availabilityInputs} from "./bp-data.js?v=ett-damping1";
import {numberLabel} from "./bp-controls.js";

export const stages = ["Prediction", "Measurements", "Local factors", "Association", "Posterior", "Track output"];

export async function scanModel(arm, frame) {
  const ett = arm === "ett", n = frame.frame;
  const variant = ett ? frame.run : undefined;
  const [run, context, priors] = await Promise.all([getTrackRun(variant), getScanContext(variant), ett ? getEttPriors(variant) : null]);
  if (run.source.job !== context.source.job || run.source.revision !== context.source.revision ||
      run.frames[n].frame !== n || context.frames[n].frame !== n ||
      (ett && ((run.source.newWeight ?? 1)!==(frame.newWeight ?? 1) || priors.job !== run.source.job || priors.sourceRevision !== run.source.revision))) {
    throw new Error("Full scan inputs refer to different runs");
  }
  const record = context.frames[n], state = record[arm], post = run.frames[n][arm];
  const previous = new Map((context.frames[n-1]?.[arm].keptStates ?? []).map(t => [t.uid,t]));
  const tracks = ett ? frame.tracks : [...frame.tracks, ...frame.groups];
  const legacy = state.predicted.length, retained = new Map(state.keptStates.map(t => [t.uid,t]));
  const merges = new Map(state.merges), indexByUid = new Map(tracks.map((t,k)=>[t.uid,k]));
  if (post.length !== tracks.length || tracks.some((t,k) => t.uid !== post[k].uid) ||
      (ett && priors.frames[n].some((t,k) => t.uid !== tracks[k].uid))) throw new Error("Full scan target ID mismatch");
  if (ett) frame.messageInputs = {tracks:priors.frames[n], logArea:priors.logArea};
  const passes = ett ? frame.passes : frame.changes.length;
  const groups = ett ? frame.measurements : frame.groups;
  const racks = {}, routes = {}, waves = [], network = new Map();
  function node(role, info = {}) {
    const rack = racks[role] ??= [];
    const point = {role, index:rack.length, id:role+"/"+rack.length, ...info};
    rack.push(point);
    return point;
  }
  function link(kind, a, b, info) {
    const edge = {a,b,...info};
    (routes[kind] ??= []).push(edge);
    const key = a.id < b.id ? a.id+"|"+b.id : b.id+"|"+a.id;
    if (!network.has(key)) network.set(key,edge);
  }
  function wave(stage, kind, title, note, pass = null) {
    waves.push({stage,kind,title,note,pass,edges:routes[kind] ?? []});
  }

  const raw = record.returns.map((_,z) => node("returns",{z}));
  const assigned = groups.map((_,m) => node("assignment",{m}));
  const observed = ett ? raw : groups.map((_,m) => node("groups",{m}));
  if (!ett) state.members.forEach((members,m) => members.forEach(z => link("group",raw[z],observed[m],{z,m})));
  const survivors = new Map(state.retained.map(uid=>[uid,node("kept",{k:indexByUid.get(uid)})]));
  const slots = tracks.map((track,k) => {
    const old = k < legacy, branch = old ? "Legacy" : "New";
    const origin = ett ? track.birthMeasurement-1 : k-legacy;
    const descriptor = {k};
    const postNode = node("post"+branch,descriptor);
    let variable, local, assignment;
    if (old) {
      const prev = node("previous",descriptor), transition = node("motion",descriptor);
      const predicted = node("predicted",descriptor);
      link("transition",prev,transition,descriptor);
      link("predict",transition,predicted,descriptor);
      local = node("legacyLocal",descriptor);
      link("priorIn",predicted,local,descriptor);
      assignment = node("legacyState",descriptor);
      link("localOut",local,assignment,descriptor);
      variable = ett ? assignment : predicted;
      if (!ett) {
        observed.forEach((obs,m) => link("evidence",obs,local,{k,m}));
        link("legacyFeedback",assignment,local,descriptor);
        link("legacyUpdate",local,variable,descriptor);
      }
    } else {
      variable = node("newState",{k,m:origin});
      local = node("newLocal",{k,m:origin});
      if (ett) link("localOut",local,variable,descriptor);
      else {
        const info = {k,m:origin};
        link("evidence",observed[origin],local,info);
        link("birthLeaf",variable,local,info);
        link("birthWeight",local,assigned[origin],info);
        link("birthFeedback",assigned[origin],local,info);
        link("birthUpdate",local,variable,info);
      }
    }
    link("posterior",variable,postNode,descriptor);
    const survivor = survivors.get(track.uid);
    if (!ett && (survivor || merges.has(track.uid))) {
      const eligible = node("eligible",descriptor);
      let dest = track.uid;
      while (merges.has(dest)) dest = merges.get(dest);
      link("prune",postNode,eligible,descriptor);
      link("merge",eligible,survivors.get(dest),{k,dest});
    } else link("prune",postNode,survivor ?? node("pruned",descriptor),descriptor);
    if (post[k].reported) link("report",survivor,node("reported",descriptor),descriptor);
    if (survivor && n+1 < run.frames.length) link("carry",survivor,node("carry",descriptor),descriptor);
    return {entry:ett ? variable : assignment};
  });
  groups.forEach((group,m) => {
    const degree = ett ? frame.offsets[m+1]-frame.offsets[m] : legacy;
    for (let k=0; k<degree; k++) {
      const info = {k,m}, side = k < legacy ? "legacyPair" : "newPair";
      const factor = node(side,info), target = slots[k].entry;
      if (ett) link("evidence",observed[m],factor,{k,m,z:m});
      link("out",target,factor,info);
      link("forward",factor,assigned[m],info);
      link("back",assigned[m],factor,info);
      link("in",factor,target,info);
    }
  });

  if (legacy) {
    wave(0,"transition","Previous posterior → motion factor","Each retained state from frame "+(n-1)+" enters its motion and survival model.");
    wave(0,"predict","Motion factor → predicted state","The tracker propagates the state and its uncertainty and applies the survival probability. The resulting mixture was saved before measurement processing.");
  } else wave(0,"predict","No legacy states to predict",n ? "The previous scan retained no targets. This scan starts with its measurements." : "This is the first scan. Both trackers start with an empty legacy mixture.");
  if (!ett) wave(1,"group","Raw returns → measurement groups","Each return travels to its recorded group. Return numbers use the same ordering as the ETT graph.");
  wave(1,"evidence",ett ? "Raw returns → likelihood factors" : "Groups → likelihood factors",ett
    ? "Each observed position conditions every eligible h or g factor for that return. The proposing return conditions g."
    : "Each group supplies its observations to every legacy likelihood and to the one birth factor for that group.");
  if (legacy) wave(2,"priorIn","Predicted states → local factors",ett
    ? "Each predicted Bernoulli enters its scan prior q, which incorporates the probability of zero returns."
    : "Each predicted Bernoulli enters its legacy likelihood. Its missed-detection and group hypotheses form the local assignment weights.");
  if (!ett) wave(2,"birthLeaf","Newborn states → birth factors","Each proposed newborn has a single neighboring factor and sends the implicit unit message.");
  if (ett || legacy) wave(2,"localOut",ett ? "Scan priors q → target states" : "Legacy likelihoods → assignments",ett
    ? "Each q supplies the prior to one state. Legacy states use a predicted Gaussian. New states start with a uniform position prior over the sensor area."
    : "Each legacy likelihood sends one vector of recorded weights β, with one entry for a miss and one per measurement group.");
  if (!ett) wave(2,"birthWeight","Birth factors → group assignments","Each birth factor supplies its recorded weight ξ to the assignment variable of its own group.");
  for (let p=0; p<passes; p++) {
    wave(3,"out",ett ? "Target states → h and g" : "Legacy assignments → Ψ",ett
      ? "Each target sends a state message to every eligible factor, leaving out that factor’s incoming evidence."
      : "Each legacy assignment sends its recorded target-to-group claim to each consistency factor.",p);
    wave(3,"forward",ett ? "h and g → return assignments" : "Ψ → group assignments",ett
      ? "Each likelihood factor sends the recorded log claim that its target generated the return."
      : "Each consistency factor relays the claim to its group assignment.",p);
    wave(3,"back",ett ? "Return assignments → h and g" : "Group assignments → Ψ",ett
    ? (frame.newWeight===.5 ? (p ? "Each return sends the mean of its fresh availability and its previously sent value on every eligible edge."
      : "On pass 1 each return sends its fresh availability directly on every eligible edge.")
      : "Every assignment returns its recorded availability on each eligible edge after accounting for the other claims and clutter.")
      : "Every group sends its recorded availability κ to each neighboring consistency factor.",p);
    wave(3,"in",ett ? "h and g → target states" : "Ψ → legacy assignments",ett
      ? "Each likelihood factor returns a state-dependent message built from the incoming availability and its detection kernel."
      : "Each consistency factor relays the group availability back to the legacy assignment.",p);
  }
  if (!passes) wave(3,"out","No association iterations","There are no competing legacy assignments in this scan. Each group proceeds directly to its birth update.");
  if (!ett) {
    if (legacy && passes) {
      wave(4,"out","Legacy assignments → Ψ · final claims","Each legacy assignment reevaluates its claim using the final group availabilities.");
      wave(4,"forward","Ψ → group assignments · final claims","The final recorded claims enter the group assignments used to normalize the birth updates.");
      wave(4,"legacyFeedback","Legacy assignments → likelihoods","Each legacy assignment returns the relative hypothesis weights to its likelihood, with κ for every group and a unit miss reference.");
      wave(4,"legacyUpdate","Legacy likelihoods → state beliefs","The miss likelihood and κ-weighted group likelihoods supply the state evidence. Combining it with the prediction gives the saved posterior.");
    }
    wave(4,"birthFeedback","Group assignments → birth factors","Each group returns its final birth normalizer ι, including groups with no competing legacy track.");
    wave(4,"birthUpdate","Birth factors → newborn states","Each birth factor combines the group evidence and ι. The resulting existence and state are in the updated mixture.");
  }
  wave(4,"posterior","Target states → posterior mixture","The final state beliefs give one posterior per legacy or new candidate, before pruning.");
  wave(5,"prune","Posterior mixture → pruning decision",ett
    ? "Each candidate is routed by its presence or absence in the saved post-pruning mixture."
    : "The filter applies its existence and field-of-view gates. Candidates that pass proceed to duplicate merging.");
  if (!ett) wave(5,"merge","Gated tracks → retained mixture","Components passing the gates flow to their canonical UID. The replay matches the saved mixture. This scan merged "+merges.size+(merges.size===1 ? " component." : " components."));
  wave(5,"report","Retained tracks → reported estimates","Only retained tracks listed in the native output report appear here.");
  if (n+1 < run.frames.length) wave(5,"carry","Retained tracks → next scan","These retained UIDs reappear as legacy targets for prediction in frame "+(n+1)+".");
  return {arm,ett,n,frame,state,post,previous,tracks,legacy,retained,merges,passes,groups,raw:record.returns,
    racks,network:[...network.values()],waves};
}

const xy = v => v.map(numberLabel).join(", ");
const postPos = t => xy([t.x,t.y])+" m";

// Each readout belongs to the displayed directed transmission. Recorded state
// beliefs describe a local update when the run did not serialize its function.
export function evidence(model, wave, edge) {
  const {ett,frame,state,post,previous,tracks,legacy,retained,merges} = model;
  const {k,m,z} = edge, uid = tracks[k]?.uid, prior = state.predicted[k], after = post[k];
  const name = uid == null ? "" : (k<legacy ? "Legacy #" : "New #")+uid;
  const label = m == null ? "" : (ett ? "b" : "G")+(m+1);
  const sample = [name,label].filter(Boolean).join(" · ");
  const group = !ett && m != null ? frame.groups[m] : null;
  const position = (r,pos) => [["Existence",r],["Position",pos]];
  const updated = () => [...position(after.r,postPos(after)),["Position covariance (xx, xy, yy)",xy(after.cov)+" m²"],
    ["Extent (xx, xy, yy)",xy(after.extent)+" m²"]];
  let facts;
  switch (wave.kind) {
    case "transition": {
      const t = previous.get(uid);
      facts = position(t.r,xy(t.xy)+" m"); break;
    }
    case "predict": case "priorIn":
      facts = [...position(prior.r,xy(prior.xy)+" m"),["Predicted covariance (xx, xy, yy)",xy(prior.cov)+" m²"]]; break;
    case "group":
      facts = [["Return","z"+(z+1)+" · "+xy(model.raw[z])+" m"],["Group members",state.members[m].map(j=>"z"+(j+1)).join(", ")]]; break;
    case "evidence":
      if (ett) facts = [["Observed return","z"+(z+1)+" · "+xy(model.raw[z])+" m"],["Factor",tracks[k].birthMeasurement===m+1 ? "g · proposing return" : "h · ordinary return"]];
      else {
        facts = [["Group members",state.members[m].map(j=>"z"+(j+1)).join(", ")]];
        if (k>=legacy) facts.push(["Birth proposal position",xy(state.births[m].xy)+" m"],["Log birth score",state.births[m].logBirth]);
        else facts.push(["Group log likelihood",state.logLikelihood[m+1][k] ?? -Infinity],
          ["Group-conditioned position",xy(state.conditionedXY[m][k])+" m"],["Local group weight β",frame.beta[m+1][k]]);
      }
      break;
    case "localOut":
      if (ett) {
        const p = frame.messageInputs.tracks[k];
        facts = [["Prior log odds",p.logOdds],p.mean ? ["Position mean",xy(p.mean)+" m"] : ["Uniform log density",-frame.messageInputs.logArea]];
      } else facts = [["Miss weight β₀",frame.beta[0][k]],["Group weights β",frame.beta.slice(1).map((row,i)=>"G"+(i+1)+" "+numberLabel(row[k])).join(" · ")]];
      break;
    case "birthLeaf": facts = [["Implicit leaf message",1],["Proposal position",xy(state.births[m].xy)+" m"]]; break;
    case "birthWeight": facts = [["Local weight ξ",group.xi],["Log birth score",state.births[m].logBirth]]; break;
    case "out": case "forward": case "back": case "in": {
      if (ett) {
        const kind = {out:"cavity",forward:"claim",back:"availability",in:"likelihood"}[wave.kind];
        const message = describeEtt(frame,wave.pass,{kind,k,m});
        facts = [[message.label,message.exact],["Source",message.note.split(" · ")[0]]];
        if (kind==="availability" && frame.newWeight===.5) {
          const a=availabilityInputs(frame,wave.pass,m,k);
          facts.push(["Previous sent α",a.previous],["Fresh α",a.fresh],["Sent α",a.sent]);
        }
      } else if (wave.pass === null) facts = [["Final target claim",frame.finalClaim[m][k]]];
      else if (wave.kind==="out" || wave.kind==="forward") facts = [["Target claim",frame.claim[wave.pass][m][k]]];
      else facts = [["Availability κ",frame.kappa[wave.pass][m][k]]];
      break;
    }
    case "legacyFeedback":
      facts = [["Miss reference",1],["Final group weights κ",frame.kappa.at(-1).map((row,i)=>"G"+(i+1)+" "+numberLabel(row[k])).join(" · ")]]; break;
    case "birthFeedback": facts = [["Birth normalizer ι",group.iota]]; break;
    case "legacyUpdate": facts = [["Replayed log state evidence",state.logEvidence[k] ?? -Infinity],...updated()]; break;
    case "birthUpdate": facts = [["Birth normalizer ι",group.iota],["Log birth score",state.births[m].logBirth],...updated()]; break;
    case "posterior": facts = updated(); break;
    case "prune":
      facts = [["Pre-pruning existence",after.r],["Decision",ett ? (retained.has(uid) ? "Retained" : "Pruned") :
        (retained.has(uid) || merges.has(uid) ? "Passes gates" : "Pruned")]]; break;
    case "merge": {
      const dest = retained.get(edge.dest);
      facts = [["Input UID","#"+uid],["Retained UID","#"+edge.dest],["Input existence",after.r],
        ["Retained existence",dest.r],["Retained position",xy(dest.xy)+" m"]]; break;
    }
    case "report": case "carry": {
      const final = retained.get(uid);
      facts = [...position(final.r,xy(final.xy)+" m"),["Reported",after.reported ? "Yes" : "No"]]; break;
    }
  }
  return {sample, facts};
}
