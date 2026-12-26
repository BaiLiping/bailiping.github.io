import {createRequire} from 'node:module';
import {applyDeckExtensions} from '../assets/deck-extensions.mjs';
const require=createRequire(import.meta.url),BP=require('./model.js'),G=require('./graph.js');
const r=BP.run(),trace=BP.trace(r),fixed=x=>x.toFixed(4),pct=x=>(x*100).toFixed(2)+'%';
const C={paper:'#F7F5EF',panel:'#FFFEFB',ink:'#203129',muted:'#66756E',rule:'#D8DED7',green:'#2F6B4F',soft:'#E7F0EA',rust:'#A94F2A',warm:'#F5E8DF',blue:'#496E87',cool:'#E7EEF3'};
const serif="Georgia, 'Times New Roman', serif",sans="Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",mono="'SFMono-Regular', Consolas, monospace";
const R=String.raw,I=s=>`<span class="math-tex math-inline">\\(${s}\\)</span>`,M=s=>`<span class="math-tex math-display">\\[${s}\\]</span>`;
export const bounds={x:72,y:180,width:1136,height:475};
const T=(id,x,y,w,h,html,size=20,opts={})=>({id,type:'text',x,y,w,h,html,fontSize:size,fontFamily:sans,fontWeight:400,color:C.ink,lineHeight:1.36,align:'left',valign:'top',rotation:0,opacity:1,...opts});
const B=(id,x,y,w,h,fill=C.panel,opts={})=>({id,type:'shape',shape:'rect',x,y,w,h,fill,stroke:'none',strokeWidth:0,rotation:0,opacity:1,...opts});
const box=(id,x,y,w,h,fill=C.panel)=>B(id,x,y,w,h,fill,{radius:14,stroke:C.rule,strokeWidth:1});
const label=(id,x,y,w,html,color=C.green,opts={})=>T(id,x,y,w,23,html,11,{fontFamily:mono,fontWeight:800,letterSpacing:.8,color,...opts});
const equation=(id,x,y,w,h,latex,size=25,color=C.ink)=>T(id,x,y,w,h,M(latex),size,{align:'center',valign:'middle',color});
const num=n=>String(n).padStart(2,'0');
function L(id,x1,y1,x2,y2,color=C.rule,width=2){
  const len=Math.hypot(x2-x1,y2-y1);
  return B(id,(x1+x2-len)/2,(y1+y2-width)/2,len,width,color,{rotation:Math.atan2(y2-y1,x2-x1)*180/Math.PI});
}
function panel(id,x,y,w,h,heading,body,fill=C.panel,size=20,accent=C.green){
  return [box(id+'-bg',x,y,w,h,fill),label(id+'-label',x+23,y+18,w-46,heading,accent),
    T(id+'-body',x+23,y+53,w-46,h-65,body,size)];
}
function band(id,y,html,fill=C.soft,size=20) {
  return [box(id+'-bg',72,y,1136,642-y,fill),T(id,96,y+7,1088,628-y,html,size,{valign:'middle'})];
}
function graph(x,y,w,step='none'){
 const scale=w/760,out=[];
 for(const [a,b] of G.edges)out.push(L('edge-'+a+'-'+b,x+G.nodes[a].x*scale,y+G.nodes[a].y*scale,x+G.nodes[b].x*scale,y+G.nodes[b].y*scale,'#adbbb1',2));
 for(const [a,b] of G.paths(step,0,0)){const p=G.segment(a,b),angle=Math.atan2(p.y2-p.y1,p.x2-p.x1),k=a+'-'+b;out.push(L('message-'+k,x+p.x1*scale,y+p.y1*scale,x+p.x2*scale,y+p.y2*scale,C.rust,3));for(const side of [-1,1])out.push(L('arrow-'+k+'-'+side,x+p.x2*scale,y+p.y2*scale,x+(p.x2-10*Math.cos(angle+side*.5))*scale,y+(p.y2-10*Math.sin(angle+side*.5))*scale,C.rust,3));}
 for(const [id,n] of Object.entries(G.nodes)){
  const circle=n.kind==='variable',sz=(circle?36:n.kind==='constraint'?12:28)*scale,cx=x+n.x*scale,cy=y+n.y*scale;
  out.push(B('node-'+id,cx-sz/2,cy-sz/2,sz,sz,n.kind==='transition'?'#CAE2CE':circle?'#FFFEFB':'#F6DDCE',{shape:circle?'ellipse':'rect',stroke:'#3e5449',strokeWidth:1.4,radius:3}));
  out.push(T('label-'+id,cx-39*scale,cy+(n.kind==='constraint'?-35:-16)*scale,78*scale,39*scale,I(n.label),(n.kind==='constraint'?17:20)*scale,{align:'center'}));
 }
 return out;
}
const source='Meyer et al. (2018)',paperURL='https://doi.org/10.1109/JPROC.2018.2789427';
const errata='https://winslab.lids.mit.edu/wp-content/uploads/2019/07/ProcIEEE_MTT_Suppl_Mat.pdf';
const fulltext='https://winslab.lids.mit.edu/wp-content/papercite-data/pdf/meykrowillauhlabrawin-j18.pdf';
function chrome(cite) {
  const foot={fontFamily:mono,color:C.muted};
  return [
    B('footer-rule',72,669,1136,1,C.rule),
    T('home',72,684,278,20,'BAI LIPING · RANDOM THOUGHTS',10,{...foot,link:'https://bailiping.com/random-thoughts/'}),
    T('source',350,684,580,21,cite,10,{...foot,align:'center',link:paperURL}),
    T('slide-number',940,684,82,20,'',10,{...foot,align:'center'}),
    T('chrome-index',1032,684,176,20,'CONTENTS ↗',10,{...foot,color:C.green,align:'right',link:'contents'})];
}
export const slides=[];
function slide(id,section,title,sub,elements,notes,ref='pp. 242–243'){

  slides.push({id,background:C.paper,transition:'none',notes:`${notes}\n\n${source+', '+ref+'. '+paperURL}`,elements:[
    label('section',72,35,1110,section.toUpperCase(),C.rust,{letterSpacing:1.3}),
    T('title',72,70,1136,58,title,38,{fontFamily:serif,fontWeight:700,lineHeight:1.15}),
    T('subtitle',72,129,1136,44,sub,16,{color:C.muted}),...elements,
    ...chrome(`${source} · ${ref}`)]});
}
const labs=[];
function live(id,demo,prompt,alt,notes) {
  const intro=slides.at(-1);
  if(intro.id!==id)throw new Error('Missing intro '+id);
  const title=intro.elements.find(e=>e.id==='title').html;
  const {x,y,width:w,height:h}=bounds;
  labs.push({introSlide:id,slide:id+'-live',demo,title});
  slide(id+'-live',`Lab ${num(labs.length)} · Step by step`,title,prompt,[
    {id:'fallback',type:'image',x,y,w,h,rotation:0,opacity:1,src:`./fallback/${demo}.png`,fit:'contain',alt},
    B('live-demo-mount',x,y,w,h,'rgba(255,255,255,0)',{opacity:0})
  ],notes,intro.elements.find(e=>e.id==='source').html.split(' · ').slice(1).join(' · '));
}


slide('overview','Message passing / a field guide','Message passing for multitarget tracking.',
  'A two-track example of belief propagation (BP) in Figure 4 of Meyer et al. (2018).',[],
  'One sensor has returned two measurements. Follow a single scan through the two-cell teaching model. The paper supplies the graph and algorithm. The example and numbers are ours.');
slide('contents','A guide to the examples','Follow one scan from prediction to belief.',
  'Each lab starts from the same two readings. Follow them through a prediction, a message exchange and an exact check.',[],
  'Every experiment opens with the same readings. In the full graph, use Page Up and Page Down to change slides. Escape returns focus to the deck.');

// The position strip uses exactly the coordinates of the finite model.
slide('scan','01 · The observation','Which track produced the first reading?',
  'In this point-target model, each track produces at most one reading per scan. Each reading has one source.',[
  box('scan-picture',72,184,666,347),label('scan-id',97,204,530,'TWO TRACKS · TWO POSSIBLE POSITIONS'),
  ...['Left cell','Right cell'].map((name,i)=>T('cell-'+i,236+308*i,251,156,31,name,18,{align:'center',fontWeight:600})),
  ...['Track 1','Track 2'].flatMap((name,j)=>{
    const y=296+j*53,color=j?C.blue:C.green;
    return [T('track-'+j,97,y,120,31,name,19,{color,fontWeight:700}),...[0,1].flatMap(i=>{
      const v=BP.priors[j][i+1],x=239+i*308;
      return [B('axis-'+j+i,x,y+9,92,11,C.rule,{radius:5}),B('mass-'+j+i,x,y+9,92*v,11,color,{radius:5}),
        T('prob-'+j+i,x+105,y,64,32,Math.round(v*100)+'%',18,{color,fontWeight:600})];
    })];
  }),
  B('strip',251,441,432,2,'#9bab9f'),
  ...[0,1].flatMap(x=>[B('location-'+x,308+308*x,435,14,14,C.ink,{shape:'ellipse'}),
    T('location-text-'+x,236+308*x,461,158,29,'Position '+x,16,{align:'center'})]),
  ...r.z.flatMap((z,i)=>[B('reading-'+i,313+z*308,424,4,36,C.rust),
    T('reading-text-'+i,268+z*308,392,94,29,`R${i+1} · ${z.toFixed(2)}`,16,{align:'center',fontWeight:700,color:C.rust})]),
  ...panel('scan-prior',758,184,450,163,'BEFORE THIS SCAN',
    'Track 1 favored the left cell and track 2 favored the right. The missing 10% and 20% are their chances of being absent.',C.soft,19),
  ...panel('scan-options',758,363,450,168,'WHAT COULD EXPLAIN A READING?',
    'Either track could have moved. A reading could also be clutter (a false alarm) or the first detection of a new target.',C.panel,19),
  ...band('scan-try',550,'<b>Try it next.</b> Put the two readings at the same position. Can the tracker still tell which reading came from track 1?',C.cool)
],'The bars show the previous unconditional probabilities at the two cells. The sensor has continuous noise, so it can return a position between the cells. We use reading and measurement interchangeably. R1 and R2 label observations, not the right cell.','pp. 236–243');
live('scan','scan','Choose Associate, then Together. Compare the two reading columns within each row. Switch to Apart and check track 1 again.',
  'Predicted detection densities for two tracks, readings at 0.30 and 0.62, and the previous state probabilities.',
  'The curves are the joint density of a detection and its location for each existing track, averaged over the prediction. The area over the real line equals predicted existence times detection probability. The curves are a preview and stay fixed when the reading moves. At Together, the two distinct labels share the same position, so each receives 38.29% from track 1. At Apart, the first reading receives 58.35%. These are three-sweep BP estimates. Update also counts a present but missed track.');

slide('graph','02 · Figure 4, redrawn','Read the factor graph from the outside in.',
  'The two beliefs on the left summarize the previous scan. In the center, each track connects to both readings.',[
  box('graph-bg',72,184,1136,363),label('previous-label',96,202,160,'PREVIOUS'),
  label('legacy-label',293,202,417,'LEGACY TRACKS'),label('new-label',862,202,313,'POSSIBLE NEW TARGETS',C.blue),
  ...graph(113,190,1050),
  ...band('legend',568,'Circles represent variables. Green squares describe motion and survival. Peach squares score observations or enforce agreement between the two sides.',C.soft,19)
],'This is the current time slice of Figure 4 on printed page 242. The two previous beliefs stand in for the earlier slice. Crossed lines are separate edges. Only a square or circle creates a node. Each reading has its own new-target branch.','Figure 4 · p. 242');
slide('variables','02 · The variables','A missed detection can still leave a track present.',
  'A legacy track comes from the previous scan. A zero assignment can mean either absence or a missed detection.',[
  box('state-bg',72,184,534,356),label('state-label',96,203,461,'STATE AND EXISTENCE'),
  equation('state',94,242,488,69,R`y=(x,r),\qquad r\in\{0,1\}`,28),
  T('legacy-meaning',97,333,475,90,`The position ${I('x')} matters when ${I('r=1')}. The variable ${I(R`\underline y^j`)} describes legacy track ${I('j')}.`,21),
  T('new-meaning',97,433,475,86,`Each reading ${I('m')} introduces a possible new target ${I(R`\overline y^m`)}. Its existence is uncertain too.`,21),
  box('assignment-bg',625,184,583,356,C.soft),label('choice-label',649,203,470,'TWO VIEWS OF ONE ASSIGNMENT'),
  equation('association-domain',640,241,545,70,R`a^j\in\{0,1,2\},\quad b^m\in\{0,1,2\}`,24),
  T('a-def',651,333,527,91,`${I('a^j=m')} assigns track ${I('j')} to reading ${I('m')}.<br>${I('a^j=0')} means the track produced no reading.`,20),
  T('b-def',651,427,527,94,`${I('b^m=j')} assigns reading ${I('m')} to track ${I('j')}.<br>${I('b^m=0')} leaves a new target or clutter.`,20),
  ...band('candidate-not-target',559,`<b>Example.</b> If ${I('a^1=2')}, then ${I('b^2=1')}. Track 2 can take reading 1 or have no reading at all.`,C.cool)
],'The zero values have different meanings. Track 1 can be absent or missed when its choice is zero. Reading 1 with a zero owner was not generated by either legacy track. The new-target factor separates birth from clutter.','pp. 236–243');
slide('teaching-model','02 · The numerical example','Predict motion and survival in two cells.',
  'This example replaces continuous positions with two cells and combines all absent states into one.',[
  box('prior-bg',72,184,536,353),label('prior-head',96,203,454,'PREVIOUS BELIEFS'),
  equation('discrete-states',90,250,500,56,R`y\in\{\varnothing,L,R\},\quad x_L=0,\quad x_R=1`,23),
  equation('priors',88,324,508,100,R`\begin{aligned}\widetilde f_-^1&=[0.10,\ 0.80,\ 0.10]\\\widetilde f_-^2&=[0.20,\ 0.15,\ 0.65]\end{aligned}`,23),
  T('state-order',98,446,475,75,'Each row gives probabilities in the order absent, left and right.',20),
  box('transition-bg',625,184,583,353),label('trans-head',649,203,498,'TRANSITION PROBABILITIES'),
  equation('transition',638,248,555,126,R`F=\begin{pmatrix}1&0&0\\0.05&0.8075&0.1425\\0.05&0.1425&0.8075\end{pmatrix}`,25),
  T('matrix-order',652,396,523,104,'Rows are old states and columns are new states. A present track survives with probability 0.95. Given survival, it stays in its cell with probability 0.85.',19),
  box('predict-bg',72,555,1136,88,C.soft),label('predict-head',97,589,309,'PREDICTED TRACK 1'),
  equation('prediction',355,566,812,64,R`\alpha_1=\widetilde f_-^1 F=[0.145,\ 0.66025,\ 0.19475]`,25)
],'Rows and columns are ordered absent, left, right. The absent entry aggregates the normalized dummy state density. The probability of moving from left to right is 0.95 times 0.15. An absent legacy candidate stays absent. New detections have separate branches.','Eqs. (54)–(55), (76)–(77)');

slide('weights','02 · Local evidence','Turn a predicted position into a reading weight.',
  'The readings are 0.30 and 0.62. Noise is Gaussian with standard deviation 0.35. A present track is detected with probability 0.85.',[
  box('q-bg',72,184,584,351),label('q-label',96,204,500,'LEGACY TRACK · SCORE EACH CHOICE'),
  equation('q-definition',81,236,566,164,R`q^j(y,a)=\begin{cases}\mathbf1[a=0]&y=\varnothing\\1-p_D&y\ne\varnothing,\ a=0\\p_D L_a(x)/\lambda_c&y\ne\varnothing,\ a>0\end{cases}`,21),
  equation('beta-rule',95,401,530,68,R`\beta_j(a)=\sum_y q^j(y,a)\alpha_j(y)`,21),
  equation('beta-default',90,476,544,44,R`\beta_1\approx[${r.beta[0].map(fixed).join(R`,\ `)}]`,21,C.green),
  box('v-bg',675,184,533,351,C.soft),label('v-label',699,204,458,'NEW TARGET OR CLUTTER'),
  equation('xi-rule',689,251,502,60,R`\xi_m(0)=1+B_m,\quad\xi_m(j)=1`,23),
  equation('birth-evidence',689,327,503,79,R`B_m=\sum_{x\in\{0,1\}}\frac{\mu_n f_n(x)L_m(x)}{\lambda_c}`,22),
  T('xi-copy',699,433,478,94,`If neither track owns the reading, add the new-target weight to 1 for clutter. For reading 1 this gives ${I(R`\xi_1(0)\approx ${fixed(r.xi[0][0])}`)}.`,18),
  ...band('model-boundary',551,`${I(R`L_m(x)=\mathcal N(z_m;x,0.35^2)`)}. Clutter intensity ${I(R`\lambda_c=0.5`)}. We expect ${I(R`\mu_n=0.3`)} newly detected targets per scan, with equal probability of starting in each cell.`,C.cool,19)
],'For an absent legacy target, the only possible assignment is zero. For a present target, the positive choices have likelihood-ratio weights. The new-target rate already counts detections, so do not multiply by detection probability again. The unit contribution to the new branch when a legacy target owns the reading is the absent state.','Eqs. (72)–(74), (78)–(79)');

slide('association','03 · One exchange','How much does track 1 favor reading 1?',
  'The first message is a ratio. Compare the weight for reading 1 with the combined weight of no reading and reading 2.',[
  box('choices-bg',72,184,525,348),label('choices-label',97,205,470,'TRACK 1 · LOCAL WEIGHTS'),
  ...['No reading','Reading 1','Reading 2'].flatMap((name,i)=>{
    const y=265+i*65,color=i===1?C.green:C.blue;
    return [T('option-'+i,98,y,140,38,name,20,{color,fontWeight:600}),
      B('choice-'+i,247,y+6,195*r.beta[0][i],16,color,{radius:4}),T('choice-value-'+i,456,y,106,38,fixed(r.beta[0][i]),20,{align:'right',color,fontWeight:650})];
  }),
  T('alternatives',98,473,463,41,'Both blue bars belong in the denominator.',18,{color:C.muted}),
  box('claim-bg',615,184,593,348,C.soft),label('ratio-label',640,205,531,'INITIAL MESSAGE · MATCHING ENTRY'),
  equation('initial-rule',633,245,552,90,R`\varphi^{[0]}_{1,1}(1)=\frac{\beta_1(1)}{\beta_1(0)+\beta_1(2)}`,25),
  equation('initial-value',637,348,547,85,R`\approx\frac{${fixed(r.beta[0][1])}}{${fixed(r.beta[0][0])}+${fixed(r.beta[0][2])}}\approx ${fixed(trace.start)}`,24,C.green),
  T('ratio-note',642,453,529,72,'The two nonmatching entries scale to 1. The matching entry is a ratio and can exceed 1.',19),
  ...band('correction',552,`The <b>2019 errata</b> correct page 232. Including every nonmatching choice gives the ratio implied by equation (29).`,C.cool,19)
],'For the selected match, only reading 1 is compatible. For a nonmatch both no reading and reading 2 are compatible. Divide the entire vector by this latter sum. Scaling by a common positive constant preserves the normalized belief. The original scalar expression after (31) omitted the other positive choices. See the authors’ errata, page 1.','p. 232 · Eq. (29) and 2019 errata');
live('association','pair','Compare Claim and Revise. Why does the ratio rise from 1.2512 to 1.8829? Trace the green reply from reading 2.',
  'Track 1 sends its first ratio to reading 1, using no reading and reading 2 as alternatives.',
  'The first two steps show messages computed in parallel. Each line in this close-up abbreviates a consistency factor and both its edges. For a reply, the reading uses the competing track. For a revised claim, the track uses the other reading. The reply discounts the competing alternative in the denominator. The displayed value is the matching entry. All other entries are one.');


slide('rules','03 · Inside the association loop','Leave out the neighbor receiving the message.',
  'The factor accepts two choices only when the track and the reading agree about their match.',[
  box('psi-bg',72,184,1136,98,C.soft),
  equation('psi-rule',87,195,1104,71,R`\Psi^{j,m}(a,b)=\mathbf1\big[(a=m)\Longleftrightarrow(b=j)\big]`,27),
  box('nu-bg',72,300,1136,139),label('nu-head',96,318,820,'FIRST · READING TO TRACK'),
  equation('nu-rule',92,342,1096,79,R`\nu^{[\ell]}_{m,j}(a)\propto\sum_b\Psi^{j,m}(a,b)\,\xi_m(b)\!\prod_{i\ne j}\varphi^{[\ell-1]}_{i,m}(b)`,24),
  box('phi-bg',72,456,1136,139),label('phi-head',96,474,820,'THEN · TRACK TO READING'),
  equation('phi-rule',92,493,1096,87,R`\varphi^{[\ell]}_{j,m}(b)\propto\sum_a\Psi^{j,m}(a,b)\,\beta_j(a)\!\prod_{n\ne m}\nu^{[\ell]}_{n,j}(a)`,24),
  T('excluded-meaning',75,615,1131,35,'Each product excludes the incoming message on the return edge. The consistency factor still applies.',17,{color:C.muted})
],'One full sweep updates the four reading-to-track messages in parallel, then the four track-to-reading messages. The nonmatching entries are equal, so a single ratio is sufficient. The two forms are equivalent up to a common scale.','Eqs. (27)–(31) · pp. 232–233');

slide('schedule','03 · The full Figure 4 walkthrough','Follow a message through the graph.',
  'Only the association block repeats. The return messages carry the result to the state variables.',[
  box('schedule-bg',72,184,723,353),label('schedule-head',97,204,640,'READING 1 SENDS A REPLY TO TRACK 1'),
  ...graph(94,247,678,'nu'),
  T('schedule-hint',99,484,665,40,'The orange path follows one pair. The other pairs update in parallel.',17,{color:C.muted}),
  ...[['Predict','Apply motion and survival.'],['Evaluate','Score the possible assignments.'],['Associate','Exchange claims and replies.'],['Return','Bring replies to the state factors.'],['Form beliefs','Normalize the state weights.']].flatMap(([h,body],i)=>{
    const y=188+72*i;
    return [label('stage-n-'+(i+1),830,y+4,39,num(i+1),C.rust,{fontSize:14}),
      T('stage-h-'+(i+1),874,y,333,32,h,21,{fontWeight:650}),T('stage-body-'+(i+1),874,y+31,333,34,body,17,{color:C.muted})];
  }),
  ...band('watch',559,'<b>Try it next.</b> Choose Associate to revisit the first ratio. Select output 0 to see the two terms in its denominator. Then choose Beliefs to inspect each candidate.',C.soft,19)
],'Equation (79) evaluates the new-target branch. Each sweep starts with nu, then calculates phi. Kappa and iota return all incoming consistency messages to q and v respectively. Gamma and varsigma carry those results to the track states. The demonstration uses the single-sensor schedule in Section IX-A.');
live('schedule','schedule','Choose Beliefs, then New. Set Expected new detections to zero. What happens to both new candidates and the two legacy tracks?',
  'The first message sends the previous belief for track 1 to its transition factor.',
  'The three default sweeps yield seventeen steps. The selected path is orange and incoming evidence is green. The graph exposes all entries, including the zero association. Try reducing expected new detections to zero. Both new candidates then have zero existence. Escape restores slide focus.');

const candidates=[...r.legacy.map((v,j)=>['Legacy '+(j+1),v,r.exact.legacy[j]]),...r.newTargets.map((v,m)=>['New '+(m+1),v,r.exact.newTargets[m]])];
slide('beliefs','04 · The result','A track can exist without owning a reading.',
  'Sum the probabilities of the left and right cells. Each possible location includes a chance of going undetected.',[
  box('outputs',72,184,519,344,C.soft),label('outputs-label',97,204,465,'NORMALIZE ACROSS THREE STATES'),
  equation('legacy-belief',90,250,481,54,R`\widetilde f(\underline y^j)\propto\alpha_j(\underline y^j)\gamma_j(\underline y^j)`,23),
  equation('new-belief',90,321,481,51,R`\widetilde f(\overline y^m)\propto\varsigma_m(\overline y^m)`,23),
  T('output-note',97,403,460,100,'A legacy track combines prediction and new evidence. A new candidate already has its location weight in the observation factor.',19),
  box('results',609,184,599,344),
  ...['Candidate','BP existence','Exact existence'].map((h,i)=>T('belief-heading-'+['name','bp','exact'][i],636+i*183,215,173,32,h,18,{fontWeight:650,align:i?'right':'left'})),
  ...candidates.flatMap(([n,v,e],i)=>{
    const y=276+60*i;
    return [B('belief-line-'+i,635,y-17,546,1,C.rule),
      T('belief-name-'+i,636,y,172,40,n,21),
      T('belief-bp-'+i,819,y,173,40,pct(1-v[0]),21,{align:'right',color:C.green,fontWeight:700}),
      T('belief-exact-'+i,1002,y,173,40,pct(1-e[0]),21,{align:'right',color:C.blue,fontWeight:700})];
  }),
  ...band('belief-boundary',549,`<b>Track 1 after three BP sweeps.</b> Reading 1 (${pct(r.da.aBeliefs[0][1])}), reading 2 (${pct(r.da.aBeliefs[0][2])}) and a missed detection (${pct(trace.miss)}) together give <b>${pct(1-r.legacy[0][0])}</b> existence.`,C.cool,19)
],'The table gives probabilities of existing after the scan. The legacy and new state updates are (83)–(86). Each row is a different event, so the four existence probabilities need not sum to one. Exact inference here is for the finite model with its specified prior beliefs, not a measure of real-world accuracy.','Eqs. (81)–(86) · p. 243');

const matches=r.exact.rows.filter(row=>row.a[0]===1);
slide('exact','04 · An independent check','Count the seven possible assignments.',
  'Three choices per track give nine pairs. Exclude the two conflicts and normalize the seven remaining weights.',[
  box('exact-grid',72,184,595,359),label('exact-head',96,204,540,'TRACK 1 DOWN · TRACK 2 ACROSS'),
  ...['None','Reading 1','Reading 2'].flatMap((n,i)=>[
    T('col-'+i,246+i*135,247,130,31,n,17,{color:C.blue,fontWeight:650,align:'center'}),
    T('row-'+i,97,304+i*75,126,37,n,18,{color:C.green,fontWeight:650})]),
  ...trace.matrix.flatMap((cells,j)=>cells.flatMap((v,m)=>{
    const x=246+135*m,y=289+75*j;
    return [B('square-'+j+m,x,y,126,59,v?(j===1?C.soft:C.paper):C.warm,{radius:7}),
      T('mass-'+j+m,x,y+14,126,34,v?pct(v.probability):'Conflict',18,{align:'center',color:v?j===1?C.green:C.ink:C.rust,fontWeight:650})];
  })),
  box('sum-bg',686,184,522,359,C.soft),label('sum-head',711,204,460,'WHEN DOES TRACK 1 OWN READING 1?'),
  T('sum-why',711,256,469,90,'Read across the middle row. Track 2 either has no reading or takes reading 2.',21),
  equation('sum',702,357,489,76,R`${matches.map(row=>fixed(row.probability)).join('+')}\approx ${pct(r.exact.aBeliefs[0][1]).replace('%',R`\%`)}`,23),
  T('sum-meaning',711,449,464,67,'The other five valid cells give track 1 either reading 2 or no reading.',19),
  ...band('exact-note',560,'<b>Try it next.</b> Choose the top row for no reading. Can the BP estimate settle without reaching the exact row sum?',C.cool,19)
],'The seven joint weights are products of the two beta and two xi entries consistent with the chosen track assignments. Normalize by their sum. Each unclaimed reading includes both new-target and clutter contributions. The middle row gives an association probability, distinct from track existence.','Eq. (80) · p. 243');
live('exact','exact','Choose Compare, then a top-row cell. Change BP sweeps from 1 to 12. Does the gap to the exact probability vanish?',
  'A three-by-three grid lists seven valid joint assignments and two conflicts.',
  'The tuple gives the choices of tracks 1 and 2, respectively. For the default selection both readings are assigned. Select a different row to change the marginal event. The top row is the event that track 1 produces no reading. Its exact probability is 26.89%. At sweep 1 BP gives 26.06%, and by sweep 12 it settles near 28.79%. The gap need not shrink as the messages settle.');

slide('next-scan','05 · Across time','Retained candidates enter the next scan together.',
  'This filtering schedule passes the updated beliefs forward. Earlier scans stay fixed.',[
  box('legacy-bg',72,184,535,163),label('legacy-box',98,206,459,'UPDATED LEGACY TRACKS'),
  equation('legacy-outputs',97,248,482,70,R`\widetilde f(\underline y_k^1),\quad\widetilde f(\underline y_k^2)`,28),
  box('new-bg',72,366,535,163),label('new-box',98,388,459,'POSSIBLE NEW TARGETS',C.blue),
  equation('new-outputs',97,430,482,70,R`\widetilde f(\overline y_k^1),\quad\widetilde f(\overline y_k^2)`,28),
  T('forward-arrow',608,326,96,79,'→',44,{color:C.green,align:'center'}),
  box('next-tint',705,184,503,345,C.soft),label('next-title',731,206,442,'PREDICT EACH RETAINED TRACK'),
  equation('next-states',721,256,470,89,R`\alpha_{k+1}^j(y')=\sum_y f(y'\mid y)\widetilde f_k^j(y)`,21),
  T('next-explain',731,378,450,121,'Every retained candidate becomes a legacy track. Apply the same motion and survival model to each.',21),
  ...band('declaration',552,'A tracker can declare likely targets and prune unlikely ones using existence thresholds. We keep all four candidates visible in this example.',C.cool,19)
],'Section IX-A6 describes declaration, estimation and pruning. A new candidate is a hypothesis, not a confirmed target. Without pruning these four candidates provide the four legacy inputs to the following scan. The equation uses the finite-state approximation of the demo.','pp. 236–237, 243–244');
slide('scalability','05 · Takeaways','Local messages replace a global assignment sum.',
  'Two tracks and two readings give seven valid assignments. Four of each already give 209.',[
  ...panel('local',72,184,556,333,'WORK PER ASSOCIATION SWEEP',
    `Each pair sends a ratio in both directions. Reuse shared sums across ${I('n_p')} tracks and ${I('n_m')} readings.`,C.soft,22),
  equation('pair-cost',90,401,518,80,R`O(n_p n_m)\quad\text{per sweep}`,27),
  ...panel('limits',647,184,561,333,'WHAT THE COST LEAVES OUT',
    'More sweeps cost more time. Predicting states and evaluating likelihoods also take work.<br><br>On this graph, a loop can leave a gap between a stable BP estimate and the exact probability.',C.panel,21),
  ...band('takeaway',539,'<b>Keep the questions separate.</b> Which reading belongs to a track? Does the track exist? Where could it be? The graph connects all three through the local factors.',C.cool,20)
],'For four tracks and four readings, count assignments with zero through four matches. The counts are 1, 16, 72, 96 and 24. The work estimate assumes the scalar ratio implementation with shared sums and positive denominators. It covers the association sweep, not the entire tracker or the illustrative exact reference. Particle counts, gating and the state model affect total cost.','Section VI-B · pp. 232–234');

slide('references','Sources and scope','Read Figure 4 alongside the authors’ correction.',
  'The paper supplies the graph and update rules. The two cells, numerical inputs and results belong to this example.',[
  box('paper-panel',72,184,1136,207),
  T('paper-title',98,207,1078,46,'Message Passing Algorithms for Scalable Multitarget Tracking',28,{fontFamily:serif,fontWeight:700,link:paperURL}),
  T('authors',98,267,1068,36,'Florian Meyer, Thomas Kropfreiter, Jason L. Williams, Roslyn A. Lau, Franz Hlawatsch, Paolo Braca and Moe Z. Win.',18),
  T('journal',98,309,1040,32,'Proceedings of the IEEE, 106(2), 221–259, February 2018.',18,{color:C.muted}),
  T('doi-link',98,349,450,34,'DOI 10.1109/JPROC.2018.2789427 ↗',17,{color:C.green,link:paperURL}),
  T('paper-copy',645,349,509,34,'Australian National University repository ↗',17,{color:C.green,link:'https://openresearch-repository.anu.edu.au/items/7bffe07d-bd73-4fcb-ab87-18ba3e100d40'}),
  ...panel('paper-guide',72,409,556,234,'FIGURE 4 · PAGE 242',
    'Section IX-A follows the messages through one scan. Pages 232–233 give the association updates and their scalar form.',C.soft,19),
  T('full-paper',96,591,495,39,'Read the paper at Figure 4 ↗',18,{link:fulltext+'#page=22',color:C.green,fontWeight:650}),
  ...panel('correction-guide',647,409,561,234,'ERRATA · JULY 2019',
    'The correction for page 232 includes every alternative in the initialization denominator. It agrees with the vector calculation here.',C.panel,19),
  T('errata-link',672,591,488,39,'Read the authors’ errata ↗',18,{link:errata,color:C.green,fontWeight:650})
],'The original paper, the 2019 supplement and the finite example are distinct sources. The supplement corrects the scalar initialization and clarifies the assumptions about newly detected targets. The Extensions page links the printable calculations and the factor graph primer.','pp. 221–259 · 2019 errata');

export const deck=applyDeckExtensions({format:'bento/slides',version:1,docId:'message-passing-tracking-fig4',title:'Message Passing for Multitarget Tracking',readonly:true,meta:{author:'Bai Liping',subject:'A step-by-step reading of Figure 4 in Meyer et al. (2018)',company:'bailiping.com'},size:{width:1280,height:720},theme:{background:C.paper,color:C.ink,accent:C.green,fontFamily:sans},slides},'message-passing-tracking');
export const inlineLiveMap=labs.map(({introSlide,slide,demo,title})=>({introSlide,slide,slideIndex:deck.slides.findIndex(s=>s.id===slide),inline:true,layout:'region',bounds,src:`./live/?demo=${demo}&embed=region`,source:`./live/?demo=${demo}`,title,sandbox:'allow-scripts',hideSource:true,readyMessage:true,unloadWhenHidden:true}));
for(const [i,s] of deck.slides.entries()){
  const page=s.elements.find(e=>e.id==='slide-number');
  if(page)page.html=`${num(i+1)} / ${deck.slides.length}`;
}
const chapters=[
  ['scan','Follow one scan','Two tracks and two readings'],
  ['graph','Read Figure 4','Variables, factors and branches'],
  ['variables','Interpret a zero','Absence, a miss or an unclaimed reading'],
  ['teaching-model','Predict the state','Motion and survival in two cells'],
  ['weights','Compute local weights','A first score for each reading'],
  ['association','Trace one exchange','Where the denominator comes from'],
  ['rules','Read the equations','Why one neighbor is left out'],
  ['schedule','Walk every message','Inspect the full graph and its numbers'],
  ['beliefs','Check existence','Four candidates after three sweeps'],
  ['exact','Count assignments','Compare BP with all seven valid choices'],
  ['next-scan','Look ahead','Pruning and the cost of a sweep'],
  ['references','Read the sources','The paper and its published corrections']
];
const first=deck.slides[0].elements;
first.push(
  T('claim',72,190,617,65,'Which track produced',47,{fontFamily:serif,fontWeight:700,lineHeight:1.13}),
  T('cover-answer',72,248,617,65,'the first reading?',47,{fontFamily:serif,fontWeight:700,lineHeight:1.13,color:C.green}),
  T('cover-copy',74,344,574,110,'Two tracks compete for two readings. Follow their messages and check the resulting probabilities against all seven valid assignments.',22,{color:C.muted}),
  ...[['01','Follow a scan','scan'],['02','Trace a message','association'],['03','Check the result','exact']].flatMap(([n,copy,id],j)=>{
    const x=72+[0,193,407][j],w=[178,199,196][j];
    return [box('chapter-'+j,x,467,w,91,[C.soft,C.cool,C.soft][j]),
      T('toc-number-'+j,x+16,483,w-32,26,n,14,{fontFamily:mono,color:C.green,link:id}),
      T('toc-'+j,x+16,514,w-29,33,copy,17,{fontWeight:650,link:id})];
  }),
  label('cover-nav',74,596,625,`${deck.slides.length} SLIDES · ${labs.length} LIVE DEMOS · ARROW KEYS TO ADVANCE`),
  box('route',709,184,499,451),label('route-heading',735,205,442,'TWO TRACKS · TWO READINGS'),
  ...[0,1].flatMap(j=>[0,1].map(m=>L('link-'+j+m,844,286+j*113,1072,286+m*113,m===0?C.green:'#b7c8be',m===0?3:2))),
  ...[0,1].flatMap(i=>{
    const y=286+113*i;
    return [T('track-'+i,729,y-15,79,35,'Track '+(i+1),18,{fontWeight:600,align:'right'}),
      B('track-node-'+i,824,y-20,40,40,C.soft,{shape:'ellipse',stroke:C.green,strokeWidth:2}),
      B('reading-node-'+i,1052,y-20,40,40,i?C.cool:C.warm,{shape:'ellipse',stroke:i?C.blue:C.rust,strokeWidth:2}),
      T('reading-'+i,1104,y-15,102,35,'Reading '+(i+1),18,{fontWeight:600,color:i?C.blue:C.rust})];
  }),
  B('cover-line',735,461,446,1,C.rule),
  ...[['graph','Read the graph'],['schedule','Walk every message'],['contents','Browse all topics']].map(([id,copy],i)=>
    T('route-'+i,735,481+i*45,440,36,`${num(i+1)} &nbsp; ${copy} →`,18,{link:id}))
);

const contents=deck.slides[1].elements;
for(const [i,[id,name,detail]] of chapters.entries()){
  const x=i<6?72:651,y=182+(i%6)*76;
  const page=deck.slides.findIndex(s=>s.id===id)+1;
  const demo=labs.findIndex(l=>l.introSlide===id);
  contents.push(
    B('rule-'+i,x,y,557,1,C.rule),
    label('page-'+i,x+3,y+17,53,num(page),C.rust,{link:id,fontSize:15}),
    T('entry-'+i,x+60,y+10,383,33,name,21,{fontWeight:650,link:id}),
    T('detail-'+i,x+60,y+41,458,28,detail,16,{color:C.muted,link:id})
  );
  if(demo!==-1)contents.push(label('demo-'+i,x+437,y+19,114,`LAB ${num(demo+1)} →`,C.green,{align:'right',link:id}));
}
const extra=deck.slides.at(-1);
extra.elements.find(e=>e.id==='deck-extension-title').fontFamily=serif;
extra.elements.push(T('chrome-index',918,684,140,20,'CONTENTS ↗',10,{fontFamily:mono,align:'right',color:C.green,link:'contents'}));
