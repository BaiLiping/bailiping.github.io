import {applyDeckExtensions} from '../assets/deck-extensions.mjs';
import {labs, initialState, experiment} from './live/model.mjs';
const C={paper:'#F7F5EF',panel:'#FFFEFB',ink:'#203129',muted:'#66756E',rule:'#D8DED7',green:'#2F6B4F',soft:'#E7F0EA',rust:'#A94F2A',warm:'#F5E8DF',blue:'#496E87',cool:'#E7EEF3',amber:'#986B22'};
const serif="Georgia, 'Times New Roman', serif",sans="Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",mono="'SFMono-Regular', Consolas, monospace";
const R=String.raw;
const M=s=>`<span class="math-tex math-display">\\[${s}\\]</span>`;
const I=s=>`<span class="math-tex math-inline">\\(${s}\\)</span>`;
function text(id,x,y,w,h,html,o={}){return {id,type:'text',x,y,w,h,rotation:0,opacity:1,html,fontSize:18,fontFamily:sans,fontWeight:400,color:C.ink,align:'left',valign:'top',lineHeight:1.4,...o};}
function box(id,x,y,w,h,fill=C.panel,stroke=C.rule,o={}){return {id,type:'shape',shape:'rect',x,y,w,h,fill,stroke,strokeWidth:1,radius:14,rotation:0,opacity:1,...o};}
function panel(id,x,y,w,h,label,html,o={}){return [box(id+'-bg',x,y,w,h,o.fill||C.panel,o.stroke||C.rule),text(id+'-label',x+22,y+17,w-44,23,label,{fontFamily:mono,fontSize:11,fontWeight:800,color:o.accent||C.green,letterSpacing:.8}),text(id+'-body',x+22,y+57,w-44,h-73,html,{fontSize:o.size||19,lineHeight:1.45,...(o.body||{})})];}
function nativeTable(id,x,y,w,h,headers,rows,o={}){return {id,type:'table',x,y,w,h,rotation:0,opacity:1,header:true,columns:(o.columns||headers.map(()=>1)).map(w=>({w})),rows:[{cells:headers.map(html=>({html}))},...rows.map(row=>({cells:row.map(html=>({html}))}))],style:{headerBg:o.headerBg||C.green,headerColor:'#FFFFFF',zebra:o.zebra||C.soft,borderColor:C.rule,borderWidth:1,cellPadX:o.padX||13,cellPadY:o.padY||10,fontSize:o.fontSize||16,color:C.ink,fontFamily:sans,radius:12}};}

const pct=(p,d=1)=>(100*p).toFixed(d)+'%';
const pad=n=>String(n).padStart(2,'0');
const labelStyle={fontFamily:mono,fontSize:11,fontWeight:800,letterSpacing:1,color:C.green};
const label=(id,x,y,w,html,color=C.green)=>text(id,x,y,w,24,html,{...labelStyle,color});
const figure=(id,x,y,w,h,src,alt)=>({id,type:'image',x,y,w,h,src,alt,fit:'contain',rotation:0,opacity:1});
const rule=(id,x,y,w)=>box(id,x,y,w,1,C.rule,C.rule,{radius:0,strokeWidth:0});
const ref83='Fortmann, Bar-Shalom &amp; Scheffe (1983)';
const ref09='Bar-Shalom, Daum &amp; Huang (2009)';
const reference='JPDA · synthetic two-track example';
const link=(href,title)=>`<a class="deck-extension-link" href="${href}">${title} →</a>`;

function chrome(source) {
  const font={fontSize:10,fontFamily:mono,color:C.muted};
  return [
    rule('chrome-rule',72,669,1136),
    text('chrome-home',72,684,275,20,'<a class="deck-extension-link" href="/">BAI LIPING · ESTIMATION NOTES</a>',font),
    text('chrome-source',350,684,580,21,source,{...font,align:'center'}),
    text('chrome-index',1032,684,176,20,'CONTENTS ↗',{...font,color:C.green,align:'right',link:'contents'})
  ];
}
function band(formula,size=29,height=169) {
  return [box('formula-bg',72,184,1136,height,C.soft),
    text('formula',95,196,1090,height-24,formula.split(R`\qquad`).map(part=>M(part.trim())).join(''),{fontSize:size,align:'center',valign:'middle'})];
}
function pair(l,body,r,other,{y=374,h=260,size=20}={}) {
  return [...panel('left',72,y,556,h,l,body,{size}),...panel('right',652,y,556,h,r,other,{size,accent:C.rust})];
}
const slides=[], live=[];
function add(id,section,title,sub,items,notes,source=reference) {
  const slide={id,background:C.paper,transition:'none',notes,elements:[
    text('eyebrow',72,35,1110,23,section.toUpperCase(),{...labelStyle,color:C.rust,letterSpacing:1.3}),
    text('heading',72,70,1136,58,title,{fontFamily:serif,fontSize:38,fontWeight:700,lineHeight:1.05}),
    text('subtitle',72,129,1136,44,sub,{fontSize:16,color:C.muted,lineHeight:1.35}),
    ...items,...chrome(source)
  ]};
  slides.push(slide);
  return slide;
}
function experimentSlide(demo,alt,notes) {
  const {title,prompt,label}=labs[demo], introSlide=slides.at(-1).id, id=introSlide+'-live';
  const bounds={x:72,y:180,width:1136,height:475};
  const source='./live/?demo='+demo;
  live.push({introSlide,slide:id,inline:true,layout:'region',bounds,source,src:source+'&embed=region',
    title:'JPDA · '+label,sandbox:'allow-scripts',hideSource:true,readyMessage:true,unloadWhenHidden:true});
  add(id,'Experiment '+pad(live.length)+' · '+label,title,prompt,[
    figure('fallback',72,180,1136,475,'./fallback/'+demo+'.png',alt),
    box('live-demo-mount',72,180,1136,475,'transparent','transparent',{opacity:0,strokeWidth:0})
  ],notes+' Use the arrow keys on a slider for fine adjustments. Page Up and Page Down change slides. Escape returns focus to the deck.');
}

const defaults = id => experiment(id,initialState(id));
const shared = defaults('shared'), two = defaults('events'), three = defaults('mixture');
const a = shared.updates[0], mix = three.updates[0];
const probability=(result,id)=>result.events.find(e=>e.id===id).probability;
const weight=id=>Math.exp(shared.events.find(e=>e.id===id).logWeight).toFixed(5);

const cover=add('s-cover','JPDA / A field guide','Joint probabilistic data association.',
  'How to update several tracks when the sensor cannot tell which object produced each measurement.',[
    text('headline',72,202,686,65,'Two tracks, one return.',{fontFamily:serif,fontSize:48,lineHeight:1.13,fontWeight:700}),
    text('headline-question',72,257,686,74,'Which track moves?',{fontFamily:serif,fontSize:48,lineHeight:1.13,fontWeight:700,color:C.green}),
    text('description',74,351,652,86,'A return can have only one origin. Both estimates can move because each track could have produced it.',{fontSize:22,color:C.muted}),
    box('cover-route',788,186,420,452),
    label('route-label',816,214,348,'IN THIS LESSON'),
  ],'A return is a sensor measurement. Think of two people passing close together and a camera reporting one uncertain position. A track is the current estimate of one person’s state. The examples condition on a single scan given prior observations. Advance from each introduction to run the experiment.',ref83+' · '+ref09);
const contents=add('contents','JPDA / Contents','From a measurement to a track update.',
  'Select a topic to jump to it. Each experiment follows its introduction on the next slide.',[],
  'The first experiment compares joint and independent association. The second builds a marginal from individual events. The third compares an exact mixture with its Gaussian approximation.');

add('s-competition','01 · A shared return',labs.shared.title,
  'The sensor reports one position, the black dot. It could come from A, from B or from an unrelated source called clutter.',[
    box('scene-bg',72,186,625,448),
    label('scene-caption',98,207,568,'TWO PREDICTED POSITIONS · ONE MEASUREMENT'),
    figure('scene',88,245,592,267,'./assets/shared.svg','Track A and track B are equally far from the return. Both updated means move inward.'),
    text('legend',100,528,562,79,'Rings mark the predicted positions. Diamonds show the updated means. Dashed circles show one standard deviation of the predicted measurements.',{fontSize:17,color:C.muted}),
    ...panel('pda',718,186,490,208,'INDEPENDENT PDA',
      `Each track competes only with clutter. Both assign <b>${pct(shared.independent[0][1])}</b> to the same return.<br><br>Those two answers cannot describe a single choice of origin.`,{size:19}),
    ...panel('jpda',718,411,490,223,'JOINT PDA',
      `After accounting for the other track, each gets <b>${pct(shared.beta[0][1])}</b>. Clutter gets the remaining <b>${pct(shared.clutter[0])}</b>.<br><br>Next, move the return and watch how these three probabilities change.`,{size:19,fill:C.soft})
  ],'PDA stands for probabilistic data association. Each independent single-target filter models all other returns as clutter. Its probabilities are valid under its own assumptions. JPDA instead assigns a probability to each mutually exclusive explanation of the entire scan. Each diamond represents a posterior mean averaged over those explanations. They do not imply that the return was assigned twice.',ref09+' · (37)–(38), (47), (51)');
experimentSlide('shared','The symmetric return has a 49.2% probability of coming from each track and 1.6% of being clutter.',
  'Start with the centered return. Move it toward A and compare the two independently normalized probabilities with the bar above them. Far away, the clutter explanation dominates. Reset, raise the clutter intensity and lower the detection probability. The circles describe the predictive distribution of a return. Every plotted position remains eligible.');


add('s-model','02 · Assumptions','How the sensor produces returns.',
  'Start with two established point targets. All probabilities in this scan are conditional on the previous observations.',[
    ...panel('tracks',72,184,556,217,'TWO PREDICTED POSITIONS',
      `The predicted positions are independent Gaussians with means ${I(R`(-1,0)`)} and ${I(R`(1,0)`)} metres. Both have covariance ${I(R`P_t^-=1.21 I\,\mathrm{m}^2`)}.`,{size:20,fill:C.soft}),
    ...panel('detections',652,184,556,217,'DETECTION OR MISS',
      `Each target independently produces one return with probability ${I('P_D=0.90')} or none with probability ${I('0.10')}. A single return has only one origin.`,{size:20}),
    ...panel('noise',72,419,556,217,'POSITION SENSOR',
      `The sensor measures position directly, so ${I('H=I')}. Independent, zero-mean Gaussian noise has covariance ${I(R`R=(0.65\,\mathrm{m})^2 I`)}. The observed return is ${I(R`z_1=(0,0.25)\,\mathrm{m}`)}.`,{size:20}),
    ...panel('clutter',652,419,556,217,'BACKGROUND CLUTTER',
      `An independent Poisson process produces an average of ${I(R`\lambda=0.020`)} false returns per square metre per scan. We keep all candidates, so the gate probability is ${I(R`P_G=1`)}.`,{size:20,accent:C.rust})
  ],'These are the initial settings of the first experiment. The positions are two-dimensional column vectors. The detection probability is independent of the state. An area of 100 square metres contains two clutter returns on average. The graph is a viewing window. Its dashed contours are never used as gates. The large-gate convention is in footnote 5 on printed page 177 of Fortmann et al. A finite validation gate would change the probability of having no validated return. The model excludes births and deaths.',ref83+' · Sec. III, p. 177, note 5');

const ratio=Math.exp(shared.logRatios[0][0]);
const density=ratio*shared.lambda/shared.tracks[0].pd;
add('s-ratio','02 · Local evidence','Compare a target return with clutter.',
  'The likelihood ratio scores a proposed match between track '+I('t')+' and measurement '+I('j')+'. Its value can exceed one.',[
    ...band(R`\ell_{tj}=\frac{P_{D,t}\,\mathcal N(z_j;\mu_t,S_t)}{\lambda},
      \qquad \mu_t=H\hat x_t^-,\quad S_t=HP_t^-H^\top+R`,29),
    ...pair('PREDICTED MEASUREMENT',
      `Map the predicted state mean ${I(R`\hat x_t^-`)} into measurement space to get ${I(R`\mu_t`)}. The covariance ${I('S_t')} combines track and sensor uncertainty.<br><br>The Gaussian density and the clutter intensity have the same units, so their ratio has no units.`,
      'SHARED RETURN',
      `Both tracks give the return the same density, about ${density.toFixed(5)} per square metre. For A,${M(R`\ell_{A1}\approx\frac{0.90\times ${density.toFixed(5)}}{0.020}\approx ${ratio.toFixed(2)}.`)}Single-track PDA gives ${I(R`\ell_{A1}/(0.10+\ell_{A1})\approx ${shared.independent[0][1].toFixed(3)}`)}.`)
  ],'The innovation is the difference between the observed and predicted measurements. Its covariance is 1.6325 times the identity in square metres for both tracks. Dividing by the Poisson clutter intensity compares the assigned return to the background model. In single-target PDA, only this ratio and the miss term compete for the one return. In JPDA the scores for the other tracks also matter.',ref09+' · (37)–(38), (48)');

add('s-events','02 · Feasibility','A single return has three possible origins.',
  'Write one entry per track in '+I('a=(a_A,a_B)')+'. The entry '+I('0')+' means a miss. A positive entry identifies the return that track produced.',[
    ...[
      ['A PRODUCED THE RETURN','1,0','Track B was missed.',R`\ell_{A1}(1-P_{D,B})`,C.soft,C.green],
      ['B PRODUCED THE RETURN','0,1','Track A was missed.',R`(1-P_{D,A})\ell_{B1}`,C.warm,C.rust],
      ['THE RETURN IS CLUTTER','0,0','Both tracks were missed.',R`(1-P_{D,A})(1-P_{D,B})`,C.cool,C.blue]
    ].flatMap(([name,tuple,meaning,score,fill,color],i)=>{
      const x=72+i*386;
      return [box('card'+i,x,186,364,300,fill),label('name'+i,x+22,206,320,name,color),
        text('assignment'+i,x+22,251,320,51,I('a=('+tuple+')'),{fontSize:29,color}),
        text('meaning'+i,x+22,318,320,51,meaning,{fontSize:20}),
        rule('rule'+i,x+22,368,320),
        text('score'+i,x+22,386,320,80,'Weight<br>'+I(score),{fontSize:19,lineHeight:1.55})];
    }),
    ...panel('invalid',72,507,1136,127,'EXCLUSIVITY',
      `The assignment ${I('a=(1,1)')} would give the same return to both tracks. Exclude it before normalizing the weights.`,{size:19})
  ],'Every positive index appears at most once in the assignment. Zero can appear repeatedly because any number of targets can be missed. Unassigned measurements are clutter. The 1983 paper uses measurement-oriented indicators. The tuple here records the same feasible matching in track order. Each missed target contributes its own miss probability.',ref83+' · Sec. III, pp. 176–177');

add('s-weights','02 · Joint probabilities','Normalize over complete explanations.',
  'For scan '+I(R`Z=\{z_1,\ldots,z_m\}`)+', multiply the match and miss factors in each event. Sum the weights over the feasible set '+I(R`\mathcal A`)+'.',[
    ...band(R`w(a)=\prod_{t:\,a_t=0}(1-P_{D,t})\prod_{t:\,a_t>0}\ell_{t,a_t},
      \qquad p(a\mid Z)=\frac{w(a)}{\sum_{a'\in\mathcal A}w(a')}`,27),
    nativeTable('weights',72,376,615,248,['Origin','Weight','Probability'],
      [['A','1-0'],['B','0-1'],['Clutter','0-0']].map(([name,id])=>[name,weight(id),pct(probability(shared,id))]),
      {columns:[1,1,1.22],fontSize:19}),
    ...panel('example',709,376,499,248,'ONE RETURN',
      `An assigned track contributes about ${ratio.toFixed(3)}. A missed track contributes 0.10.<br><br>The three weights sum to about ${Math.exp(shared.logNormalizer).toFixed(4)}. Divide each weight by this total to get the probabilities in the table.`,{size:19})
  ],'Z is this scan’s measurement set with past data implicit. With independent predictions and homogeneous Poisson clutter, factor out one clutter intensity per measurement. Each assigned return replaces that clutter intensity with a detection probability times a Gaussian density. Unassigned measurements have already been accounted for. The count factorial cancels in this Poisson model. The lab normalizes the log weights using a maximum shift. Values are rounded only for display.','Fortmann et al. (1983), (3.18) · Bar-Shalom et al. (2009), (47)');

add('s-marginals','02 · Marginal probabilities','Sum over the events that agree on one outcome.',
  'The marginal '+I(R`\beta_{tj}=P(a_t=j\mid Z)`)+' gives the probability of one track’s outcome, summing over every possibility for the other tracks.',[
    ...band(R`\beta_{tj}=\sum_{a\in\mathcal A:\,a_t=j}p(a\mid Z),\qquad j=0,\ldots,m`,29,148),
    nativeTable('marginals',72,358,533,261,['Origin','Return 1','Miss'],[
      ['Track A',pct(shared.beta[0][1]),pct(shared.beta[0][0])],
      ['Track B',pct(shared.beta[1][1]),pct(shared.beta[1][0])],
      ['Clutter',pct(shared.clutter[0]),'—']],{fontSize:19,columns:[1.2,1.1,1]}),
    ...panel('row',627,351,581,138,'EACH TRACK HAS ONE OUTCOME',
      `Including a miss, ${I(R`\sum_{j=0}^{m}\beta_{tj}=1`)}. Both tracks can miss in the same event.`,{size:18}),
    ...panel('column',627,503,581,138,'EACH RETURN HAS ONE ORIGIN',
      `For ${I('j>0')}, clutter gets ${I(R`1-\sum_t\beta_{tj}`)}. The probabilities for that return, including clutter, sum to one.`,{fill:C.soft,size:18})
  ],'There are m measurements. A miss for A includes both the event that B produced the return and the event that it is clutter. The miss entry in each track row makes that row sum to one. The clutter row has no miss entry. The miss column has no corresponding exclusivity constraint and its sum can exceed one.', 'Fortmann et al. (1983), (3.19)–(3.20) · Bar-Shalom et al. (2009), (51)');

add('s-explore','03 · Two measurements',labs.events.title,
  'Two tracks 1.2 m apart and two returns at '+I(R`(-0.9,0.4)`)+' and '+I(R`(0.9,-0.4)`)+' metres give seven feasible events.',[
    ...band(R`\beta_{A1}=p((1,2)\mid Z)+p((1,0)\mid Z)\qquad\approx ${probability(two,'1-2').toFixed(5)}+${probability(two,'1-0').toFixed(5)}\approx ${two.beta[0][1].toFixed(3)}`,27,146),
    ...pair('TWO EVENTS SUPPORT THE SAME MATCH',
      `In ${I('(1,2)')}, B produces return 2. In ${I('(1,0)')}, B is missed and return 2 is clutter.<br><br>Both events support the match between A and return 1. Together they have probability <b>${pct(two.beta[0][1])}</b>.`,
      'NEXT · SELECT A CELL',
      `Select <b>Miss</b> for track A. Track B can use either return or miss as well, so three events contribute.<br><br>Choose <b>Coincident tracks</b> to see what happens when the two predictions are identical.`,
      {y:352,h:282,size:19})
  ],'Here the predicted positions are 1.2 metres apart and the returns are at (−0.9, 0.4) and (0.9, −0.4) metres. Detection, noise and clutter initially match the first lab. The seven cases are both missed, four ways to get just one detection and two ways to get two detections. If the priors coincide, interchanging A and B changes no score. The sum uses full precision before rounding.',ref09+' · (47), (51)');
experimentSlide('events','Two of the seven assignments associate track A with return 1. Their probabilities sum to 76.4% before display rounding.',
  'Try a track match, a miss and a clutter cell. Each highlights its own subset of the same seven feasible events. When both tracks have the same prior, the track rows coincide even though one return cannot have two origins. The horizontal spacing control changes the distance between return x coordinates. Their heights remain fixed at plus and minus 0.4 metres.');


add('s-mean','04 · State estimation','Scale each correction by its probability.',
  'Return to the first experiment. A miss leaves the predicted mean unchanged, so it contributes zero innovation.',[
    ...band(R`\hat x_t^+=\hat x_t^-+K_t\sum_{j=1}^m\beta_{tj}(z_j-\mu_t),\qquad K_t=P_t^-H^\top S_t^{-1}`,30,162),
    ...pair('THE CORRECTION FOR TRACK A',
      `The measurement lies 1 m to the right of A and 0.25 m above it. The gain is ${I(R`K_A\approx ${a.K[0][0].toFixed(3)}I`)}.<br><br>If A produced the return, the horizontal correction would be about ${a.K[0][0].toFixed(3)} m. The association probability reduces it to ${(1+a.mean[0]).toFixed(3)} m.`,
      'THE UPDATED POSITION',
      `Weight the correction by ${I(R`\beta_{A1}\approx ${shared.beta[0][1].toFixed(3)}`)} and add it to the prediction.${M(R`\hat x_A^+\approx\begin{bmatrix}${a.mean[0].toFixed(3)}\\${a.mean[1].toFixed(3)}\end{bmatrix}\,\mathrm{m}`)}Track B moves the same distance to the left.`,
      {y:370,h:265,size:19})
  ],'The Kalman gain maps a measurement residual, also called an innovation, into a state correction. For this sensor the state and measurement are both two-dimensional positions. The miss branch retains the prior mean because detection is state independent. In each detection branch the mean is the usual Kalman update. Their weighted mean minimizes expected squared error for each track under the stated model.',ref09+' · (39)–(41), (51)');

add('s-covariance','04 · State estimation',labs.mixture.title,
  'Each possible outcome has a conditional mean '+I(R`\hat x_{tj}`)+' and covariance '+I('P_{tj}')+'. The miss is branch '+I('j=0')+'.',[
    ...band(R`P_t^+=\underbrace{\sum_{j=0}^m\beta_{tj} P_{tj}}_{\text{within branches}}
      \qquad +\underbrace{\sum_{j=0}^m\beta_{tj}(\hat x_{tj}-\hat x_t^+)(\hat x_{tj}-\hat x_t^+)^\top}_{\text{spread between branch means}}`,26,182),
    ...pair('WITHIN EACH BRANCH',
      `A miss keeps ${I('P_{t0}=P_t^-')}. A detection gives the Kalman covariance ${I(R`P_{tj}=P_t^--K_tS_tK_t^\top`)}.<br><br>In the next example, their weighted average contributes <b>${mix.base[0][0].toFixed(3)}</b> square metres to A’s horizontal variance.`,
      'BETWEEN THE BRANCH MEANS',
      `The possible corrections disagree. Their spread adds <b>${mix.spread[0][0].toFixed(3)}</b> square metres, giving <b>${mix.cov[0][0].toFixed(3)}</b> in total.<br><br>The two-return example now includes ${I(R`z_3=(0,2.8)\,\mathrm{m}`)}. Compare the mixture with a Gaussian of the same mean and variance.`,
      {y:386,h:251,size:18})
  ],'This is the law of total covariance. The first term averages conditional covariances. The second is positive semidefinite and can vanish if all supported branches have the same mean. This example uses the two returns from the second experiment and an extra return at (0, 2.8) metres. With two established tracks there are thirteen feasible assignments. The plotted density integrates out the vertical coordinate.',ref09+' · (42)–(44), (51)');
experimentSlide('mixture','The horizontal variance for track A is about 0.623 square metres, including 0.288 from uncertainty about the assignment.',
  'Track A has four outcomes, including the miss. Each conditional mean and covariance comes from the same two-dimensional model. The plot is the one-dimensional marginal. Split peaks places the tracks together and lowers the sensor noise. Two dominant alternatives can put the mean between peaks of the density. Separated makes one branch dominate. The horizontal spacing control changes returns 1 and 2, keeping return 3 at (0, 2.8) metres.');

add('s-connection','05 · Extended targets','One object can produce several returns.',
  'The handover model compares groups of measurements with clutter. Its count model changes the likelihood.',[
    ...panel('point',72,184,556,345,'POINT TARGET · JPDA',
      `One target can generate at most one return in this scan.<br><br>${I('P_D')} is a Bernoulli detection probability, between zero and one.<br><br>The clutter intensity ${I(R`\lambda`)} gives the expected number of false returns per unit area.`,{size:20,fill:C.soft}),
    ...panel('group',652,184,556,345,'EXTENDED TARGET · HANDOVER EXAMPLE',
      `A single object can generate several returns. This example groups them before association.<br><br>${I(R`\mu_m`)} is a Poisson mean count and can exceed one. The likelihood includes ${I(R`e^{-\mu_m}`)}, a factor for each return and a clutter term for the group.`,{size:20,accent:C.rust}),
    text('return',75,562,1100,40,link('/et-handover/#/3','Compare the two likelihoods in the handover slides'),{fontWeight:650,fontSize:21,color:C.green}),
    text('roles',75,609,1100,40,`The clutter location density ${I('f_c')} integrates to one. The intensity ${I(R`\lambda`)} integrates to an expected count over a region.`,{fontSize:18,color:C.muted})
  ],'The linked example uses a fixed partition into groups. Its nonempty group likelihood for an existing target has an exponential count factor and an inverse clutter-group mean outside the product. A mean measurement count is different from the probability of at least one measurement. For a Poisson count with mean μ, that probability is one minus exp(−μ). Other extended-target models can infer the partition as well.','Extended-target handover · Intuitive Interpretation · slide 4');

add('s-limits','05 · Takeaways','What JPDA keeps between scans.',
  'Joint association accounts for competition in the current scan. The usual decoupled filter then keeps one Gaussian per track.',[
    ...panel('exact',72,184,553,238,'ONE SCAN · EXACT UNDER THE MODEL',
      'The labs enumerate all feasible assignments. Their probabilities give the marginal means and covariances for the assumed independent predictions.',{size:20,fill:C.soft}),
    ...panel('scale',649,184,559,238,'WHY ENUMERATION GETS EXPENSIVE',
      `For two tracks and ${I('m')} eligible returns, there are ${I('1+2m+m(m-1)')} events.<br><br>One, two and three returns give <b>${shared.events.length}, ${two.events.length} and ${three.events.length}</b> events. Adding tracks makes this count grow rapidly.`,{size:19}),
    ...panel('compression',72,441,553,200,'NEXT SCAN · GAUSSIAN APPROXIMATION',
      'The decoupled JPDA filter discards separate peaks and cross-track covariances. A coupled filter (JPDACF) also carries those cross-covariances.',{size:19}),
    ...panel('risk',649,441,559,200,'TRACK COALESCENCE',
      'Repeated ambiguous measurements can pull two estimates together until they are hard to distinguish. The one-scan examples show the inward pull only.',{size:19,fill:C.warm,accent:C.rust})
  ],'Choose which targets are detected, choose the same number of returns, and permute the matches. For two tracks this gives one double miss, twice the number of returns for a single detection, and the number of ordered distinct pairs for two detections. In larger problems gating and partitioning the association graph can limit enumeration. Exact summation in one scan does not make the recursive Gaussian approximation exact. See Kropfreiter et al. for coalescence over time.','Bar-Shalom et al. (2009), p. 92 · Kropfreiter et al. (2024), Sec. V');

add('s-references','Sources · Further reading','The papers behind the examples.',
  'The numerical examples use synthetic data. The source papers give the derivations and the multi-scan analysis.',[
    ...[
      ['1983','Joint events and marginal probabilities','Sonar Tracking of Multiple Targets Using Joint Probabilistic Data Association',
        'T. E. Fortmann, Y. Bar-Shalom &amp; M. Scheffe · IEEE Journal of Oceanic Engineering 8(3), 173–184',
        '/et-handover/papers/55JOE.pdf#page=5','Read (3.18)–(3.20)'],
      ['2009','PDA and JPDA updates','The Probabilistic Data Association Filter',
        'Y. Bar-Shalom, F. Daum &amp; J. Huang · IEEE Control Systems Magazine 29(6), 82–100',
        '/et-handover/papers/358CSM.pdf#page=9','Read (37)–(51)'],
      ['2024','Track coalescence','Track Coalescence and Repulsion in Multitarget Tracking: An Analysis of MHT, JPDA, and Belief Propagation Methods',
        'T. Kropfreiter et al. · IEEE Open Journal of Signal Processing 5, 1089–1106',
        'https://arxiv.org/abs/2308.06326','Read Section V']
    ].flatMap(([year,topic,title,details,href,action],i)=>{
      const y=182+i*157, remote=href.startsWith('https');
      return [box('source-'+i,72,y,1136,145,i===1?C.soft:C.panel),
        text(year+'-year',96,y+20,96,60,year,{fontFamily:serif,fontSize:31,fontWeight:700,color:C.green}),
        label(year+'-topic',213,y+15,730,topic.toUpperCase()),
        text(year+'-title',213,y+45,966,62,title,{fontSize:20,fontWeight:650,lineHeight:1.28}),
        text(year+'-authors',213,y+108,964,29,details,{fontSize:16,color:C.muted}),
        text(year+'-link',868,y+13,313,31,remote?action+' →':link(href,action),{fontSize:16,fontWeight:650,align:'right',color:C.green,...(remote?{link:href}:{})})];
    })
  ],'The first two links open the cited pages in the original PDFs. The 2009 tutorial develops the detection-to-clutter ratio and the covariance update before giving the parametric joint association model. The third link leads to the authors’ preprint of the 2024 paper. Section V discusses JPDA and track coalescence.','JPDA · References');


export const deck=applyDeckExtensions({
  format:'bento/slides',version:1,docId:'jpda-companion-20260929',readonly:true,
  title:'JPDA — Joint Probabilistic Data Association',
  meta:{subject:'Learn joint probabilistic data association with a worked example and three interactive experiments on shared measurements, joint events and state uncertainty.'},
  size:{width:1280,height:720},theme:{background:C.paper,color:C.ink,accent:C.green,fontFamily:sans},slides
},'jpda-slides');
const pages=deck.slides;
const pageNum=id=>pages.findIndex(s=>s.id===id)+1;
export const inlineLiveMap=live.map(item=>({...item,slideIndex:pageNum(item.slide)-1}));
const appendix=pages.at(-1);
appendix.elements=appendix.elements.filter(e=>!['deck-extension-footer','deck-extension-page','deck-extension-return'].includes(e.id));
appendix.elements.push(...chrome('JPDA · Companion pages'));
pages.forEach((s,i)=>s.elements.push(text('slide-number',940,684,82,20,pad(i+1)+' / '+pages.length,{fontSize:10,fontFamily:mono,color:C.muted,align:'center'})));

cover.elements.push(text('cover-boundary',74,589,678,42,
  `${pages.length} SLIDES · ${live.length} LIVE EXPERIMENTS · ONE SCAN AT A TIME`,{...labelStyle,fontSize:12}));
const chapters=[
  ['Shared return','s-competition'],['Joint events','s-explore'],['Uncertainty','s-covariance']
];
chapters.forEach(([name,link],i)=>{
  const x=72+i*226;
  cover.elements.push(box('cover-card-'+i,x,459,210,100,[C.soft,C.cool,C.warm][i]),
    text('chapter-'+i,x+16,477,185,69,`<b>Lab ${pad(i+1)}</b><br>${name} →`,{fontSize:18,link,lineHeight:1.55}));
});
const route=[['Contents','contents'],['The measurement model','s-model'],['From scores to probabilities','s-weights'],
  ['The state update','s-mean'],['Limits of JPDA','s-limits'],['Papers and further reading','s-references']];
route.forEach(([name,link],i)=>cover.elements.push(
  text('route-'+i,816,258+58*i,368,40,`${pad(pageNum(link))} &nbsp; ${name} →`,{fontSize:18,link})));

const topics=[
  ['s-competition','One return, two tracks'],['s-model','The one-scan model'],['s-ratio','The likelihood ratio'],
  ['s-events','Feasible events'],['s-weights','Joint event probabilities'],['s-marginals','Marginals and clutter'],
  ['s-explore','Two returns, seven events'],['s-mean','The weighted innovation'],['s-covariance','Mixture uncertainty'],
  ['s-connection','Extended targets'],['s-limits','What JPDA keeps'],['s-references','The source papers']
];
topics.forEach(([link,name],i)=>{
  const x=i<6?72:652, y=184+77*(i%6);
  const lab=live.findIndex(d=>d.introSlide===link);
  contents.elements.push(box('topic-bg-'+i,x,y,556,63,lab>=0?C.soft:C.panel),
    text('topic-'+i,x+20,y+17,423,34,`${pad(pageNum(link))} &nbsp; ${name} →`,{fontSize:19,link}));
  if (lab>=0) contents.elements.push(text('topic-lab-'+i,x+430,y+22,105,24,'LAB '+pad(lab+1),{...labelStyle,align:'right',link}));
});
