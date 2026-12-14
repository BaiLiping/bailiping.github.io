import {
  chapters, num, metrics, ranked, byClass, sources, code, figureUrl, figureDetailUrl,
  figures, exampleUrl, frames, logUrl, failureCases
} from './data.mjs';

const C = {
  paper:'#faf9f5', white:'#ffffff', ink:'#192f27', text:'#344d42', muted:'#53675d', rule:'#cddacf',
  green:'#226348', wash:'#e7f0e9', rust:'#974321', warm:'#f7e9dc'
};
const sans = 'Arial, Helvetica, sans-serif';
const serif = 'Georgia, Times, serif';
const mono = 'Consolas, monospace';
const heading = {fontFamily:serif, fontWeight:600, lineHeight:1.13, color:C.ink};
const center = {align:'center', valign:'middle'};
export const theme = {background:C.paper, color:C.ink, accent:C.green, fontFamily:sans};

const T = (id,x,y,w,h,html,fontSize=24,options={}) => ({
  id,type:'text',x,y,w,h,html,fontSize,fontFamily:sans,fontWeight:400,color:C.text,
  align:'left',valign:'top',lineHeight:1.32,rotation:0,opacity:1,...options
});
const R = (id,x,y,w,h,fill=C.rule,options={}) => ({
  id,type:'shape',shape:'rect',x,y,w,h,fill,stroke:'none',strokeWidth:0,rotation:0,opacity:1,...options
});
const I = (id,n,x,y,w,h,alt) => ({
  id,type:'image',src:figureUrl(n),x,y,w,h,alt,fit:'contain',rotation:0,opacity:1
});
const tag = (id,x,y,w,text,color=C.green) => T(id,x,y,w,26,text.toUpperCase(),15,{
  fontFamily:mono,fontWeight:600,color,letterSpacing:.5
});
const ref = (url,label) => `<a href="${url}">${label}</a>`;
const figureLink = n => ref(figureDetailUrl(n), 'Figure ' + num(n));
const source = html => T('source',72,621,1136,33,html,17,{color:C.muted});
const jump = (id,x,y,w,h,html,link,opts={}) => T(id,x,y,w,h,html,18,{
  color:C.green,fontWeight:600,valign:'middle',link,...opts
});
const band = (html, warm=false) => [
  R('band-bg',72,508,1136,89,warm ? C.warm : C.wash),
  T('band',96,511,1088,83,html,24,{valign:'middle',color:warm ? C.rust : C.green})
];
const row = (id,y,title,body) => [
  R(id+'-rule',72,y,1136,1),
  T(id+'-heading',72,y+23,356,74,title,30,heading),
  T(id+'-body',453,y+23,750,95,body,23)
];

// Keep the DOM in reading order. Portrait mode reflows these same elements.
function slide(id,chapter,topic,title,intro,elements,notes) {
  const section = chapters[chapter-1];
  return {id,chapter,notes,transition:'none',background:C.paper,elements:[
    tag('section',72,33,900,section ? `${num(chapter)} / ${section.label}     ·     ${topic}` : topic),
    ...(section ? chapters.map((_,i) => R('step-'+i,963+i*63,41,56,5,i===chapter-1?C.green:C.rule)) : []),
    T('title',72,71,1136,66,title,45,{...heading,letterSpacing:-.8}),
    ...(intro ? [T('intro',72,142,1136,64,intro,23,{color:C.muted})] : []),
    ...elements
  ]};
}

function footer(slides,i) {
  const {id,chapter}=slides[i];
  const topic=chapters[chapter-1];
  return [
    R('footer-rule',72,658,1136,1),
    jump('index',72,666,118,43,id==='contents'?'← Cover':'Contents',id==='contents'?'cover':'contents'),
    T('article',217,666,233,43,ref(topic ? './#'+topic.id : './','Project page'),18,{valign:'middle'}),
    jump('extensions',464,666,142,43,id==='s-extensions'?'Start over':'Extensions',id==='s-extensions'?'cover':'s-extensions'),
    ...(i ? [jump('previous',884,666,104,43,'← Back',slides[i-1].id,{align:'center'})] : []),
    T('slide-number',990,666,112,43,`${num(i+1)} / ${num(slides.length)}`,16,{...center,fontFamily:mono,color:C.muted}),
    ...(i+1<slides.length ? [jump('next',1107,666,101,43,'Next →',slides[i+1].id,{align:'right'})] : [])
  ];
}

function cover() {
  return {
    id:'cover',transition:'none',background:C.paper,
    notes:'Ask the audience to follow one object across the intersection. A detector supplies boxes. The tracking problem is to keep each box attached to the right history. The opening animation is the original crossing example played at twice its recorded speed.',
    elements:[
      tag('section',72,39,850,'Bai Liping    /    Random finite sets'),
      T('title',72,147,647,168,'Multitarget tracking<br>on <i>nuScenes</i>',61,{...heading,letterSpacing:-1.9}),
      T('intro',72,342,570,132,'A detector misses a car. When the car reappears, should the tracker give it the same ID?',31,{color:C.text}),
      R('open-bg',72,520,235,60,C.green,{radius:5,link:'contents'}),
      jump('open',72,520,235,60,'Start the talk →','contents',{...center,fontSize:21,color:C.white}),
      jump('watch',343,520,310,60,'Watch the sequences →','sequences-live',{fontSize:20}),
      R('cover-bg',718,68,490,504,C.white),
      I('cover-figure',6,728,75,470,487,'Crossing tracks in an original nuScenes bird’s-eye sequence'),
      T('cover-caption',718,584,490,34,`${figureLink(6)} &nbsp; Crossing tracks · 2× speed`,17,{color:C.muted})
    ]
  };
}

function contents(slides) {
  const first = chapters.map(c=>slides.findIndex(s=>s.id===c.start));
  first.push(slides.findIndex(s=>s.id==='s-extensions'));
  if (first.some((n,i)=>n<0 || (i && n<=first[i-1]))) throw new Error('Invalid chapter order');
  return slide('contents',0,'Contents','When should a tracker keep the same ID?',
    'Follow a single decision from a four-frame example to the errors we see in real traffic.',[
      ...chapters.flatMap((c,i)=>{
        const y=212+99*i;
        // A single link covers each two-line entry, including its description.
        return [
          R('divider-'+i,72,y,1136,1),
          T('number-'+i,72,y+19,65,58,num(i+1),32,{fontFamily:mono,fontWeight:500,color:C.green,link:c.start}),
          jump('entry-'+i,155,y+9,832,82,`${c.question}<br><span>${c.topic}</span>`,c.start,{fontSize:27}),
          T('range-'+i,1002,y+27,206,35,`${num(first[i]+1)}–${num(first[i+1])} &nbsp; →`,19,{fontFamily:mono,color:C.green,align:'right',link:c.start})
        ];
      }),
      jump('watch',72,610,480,40,'Replay the four sequences →','sequences-live'),
      jump('resources',662,610,546,40,'Figures, code and logs →','s-extensions',{align:'right'})
    ],'Start with the car, then move from aggregate metrics to specific failure mechanisms. The last chapter asks what a local repair costs across the dataset. Each question jumps to the first slide of its chapter.');
}

function workedExample() {
  const table=[
    R('sheet',72,202,1136,233,C.white),
    R('miss',72+3*227,202,227,233,C.warm),
    R('line-time',72,272,1136,1),R('line-detector',72,352,1136,1),
    T('row-time',98,224,190,38,'Time',21,{fontWeight:600}),
    T('row-detector',98,294,190,38,'Detector x',23,{fontWeight:600}),
    T('row-tracker',98,375,190,38,'Tracker x',23,{fontWeight:600})
  ];
  frames.forEach((f,i)=>{
    const x=299+i*227;
    const style={...center,fontFamily:mono,color:f.detection===null ? C.rust : C.text};
    table.push(
      T('time-'+i,x,208,227,58,f.time.toFixed(1)+' s',20,style),
      T('detector-'+i,x,278,227,67,f.detection===null?'Miss':f.detection+' m',25,style),
      T('tracker-'+i,x,358,227,67,f.estimate+' m',26,{...style,fontWeight:600,color:f.detection===null ? C.rust : C.green})
    );
  });
  return slide('question',1,'Worked example','One car, four frames, three detections',
    'The car moves at 2 m/s. At 0.9 s the detector misses it. Should the track end?',[
      ...table,
      T('calculation',72,468,1136,57,'11 m + 2 m/s × 0.4 s = 11.8 m',36,{...heading,color:C.rust}),
      T('explanation',72,535,1107,72,'The tracker predicts the car’s position during the gap. The next box fits that prediction, so all four estimates keep the ID <b>street_car_1</b>.',24),
      source(`${ref(exampleUrl,'Synthetic GNN-PMB example')} · Positions along the x-axis, rounded to two decimals.`)
    ],'The detector gives positions at 0, 0.5 and 1.5 seconds. The 0.4-second interval starts at the last observation, at 0.5 seconds. The tracker predicts 11.8 metres with no box at 0.9 seconds. At 1.5 seconds the detector reports 13.1 metres and the filtered estimate is 13.09 metres. This is the repository’s synthetic scene. The validation run comes later.');
}

function tracking() {
  return [
    workedExample(),
    slide('pipeline',1,'Association','Which object owns the next box?',
      'The tracker predicts each object’s motion and rules out implausible matches. A box near the predicted car can still have three explanations.',[
        ...row('same',224,'The same car','Match the box to the existing track. Update the estimated position and velocity, then keep the ID.'),
        ...row('new',353,'A new vehicle','Start a new track. The original car may still be nearby, even if the detector missed it.'),
        ...row('clutter',482,'A false detection','Leave the box unassigned. Predict the old track through the gap while there is enough evidence that the car is still there.'),
        source(ref(code.runner,'nuScenes tracking runner')+' · The runner processes precomputed boxes separately for each class.')
      ],'The simplest decision is to update the old track. In a crowded scene a new detection may instead belong to a new vehicle or be clutter. Different trackers handle this ambiguity differently.'),
    slide('rfs',1,'Random finite sets','PMBM keeps several possible matches',
      'A random finite set represents uncertainty about how many objects exist and where they are. The Poisson multi-Bernoulli mixture (PMBM) filter separates three questions.',[
        ...row('poisson',222,'Who might arrive?','A Poisson component describes objects yet to be detected. The birth intensity models where new objects may enter.'),
        ...row('bernoulli',353,'Who is still here?','A Bernoulli component gives a candidate track an existence probability and a distribution over position and velocity.'),
        ...row('mixture',484,'Which box belongs to whom?','Each possible assignment gives a different set of updated tracks. PMBM weights these alternatives and can keep several of them.'),
        source(`The archived ${ref(code.procedure,'PMBMGNN procedure')} carries only the highest-weight global hypothesis forward.`)
      ],'Connect these questions to the car. A missed measurement can reduce its probability of existence. The next measurement can still support several objects. A Poisson intensity is distinct from a single track’s existence probability. The examples describe the models in RFS_Filters. The archived score does not establish which exact settings were used.')
  ];
}

function classChart() {
  const bestPosition = byClass.Car.amotp;
  return slide('per-class',2,'Seven classes','Buses lead on accuracy, cars on position error',
    'The same validation run looks different depending on which type of object we follow.',[
      ...['Class','AMOTA ↑','AMOTP ↓ (m)','ID switches'].map((h,i)=>
        T('column-'+i,[72,292,787,1004][i],202,[185,450,180,185][i],39,h,19,{align:i>1?'right':'left',fontWeight:600})),
      ...ranked.flatMap((r,i)=>{
        const y=243+i*48;
        return [
          R('line-'+i,72,y-6,1136,1),
          T('class-'+i,72,y+1,202,36,r.name,23),
          R('scale-'+i,292,y+10,350,14,'#e1e9e3'),
          R('bar-'+i,292,y+10,350*r.amota,14,C.green),
          T('accuracy-'+i,663,y,105,38,r.amota.toFixed(3),23,{fontFamily:mono,color:C.green,fontWeight:i?400:600}),
          T('error-'+i,787,y,180,38,r.amotp.toFixed(3),23,{align:'right',fontFamily:mono,...(r.amotp===bestPosition?{color:C.green,fontWeight:600}:{})}),
          T('ids-'+i,1004,y,185,38,String(r.ids),23,{align:'right',fontFamily:mono})
        ];
      }),
      source(`${ref('./#results','All class metrics')} · AMOTA ranges from 0 to 1. Switch counts also depend on how often each class appears.`)
    ],'Read across the top two rows. Buses have the highest AMOTA, while cars have the lowest AMOTP. Cars also account for '+byClass.Car.ids+' of the '+metrics.IDS+' switches. These counts do not measure error rates per object.');
}

function identityExample(id,x,value,title,labels,copy) {
  return [
    T(id+'-metric',x,211,530,93,String(value),70,{...heading,color:C.green}),
    T(id+'-heading',x,301,530,52,title,31,heading),
    ...labels.flatMap((name,i)=>{
      const left=x+i*106;
      return [
        R(id+'-block-'+i,left,377,96,55,name==='ID A'?C.wash:name==='ID B'?C.warm:'#e9e9e5',{radius:4}),
        T(id+'-frame-'+i,left,377,96,55,name,20,{...center,fontFamily:mono,fontWeight:600,color:name==='ID A'?C.green:name==='ID B'?C.rust:C.muted})
      ];
    }),
    T(id+'-copy',x,462,518,117,copy,25)
  ];
}

function results() {
  const score = (id,x,value,title,copy)=>[
    T(id+'-metric',x,224,537,112,value,82,{...heading,color:C.green}),
    T(id+'-heading',x,353,537,54,title,31,heading),
    T(id+'-copy',x,420,525,137,copy,24)
  ];
  return [
    slide('validation',2,'Archived validation','How well did the tracker do on nuScenes?',
      'The October 12, 2022 validation run covered 6,019 samples across seven object classes.',[
        ...score('amota',72,metrics.AMOTA.toFixed(3),'AMOTA · higher is better','Tracking accuracy accounts for missed objects, false positives and identity switches. AMOTA averages recall-normalized accuracy across recall thresholds.'),
        R('divider',634,226,1,310),
        ...score('amotp',684,metrics.AMOTP.toFixed(3)+' m','AMOTP · lower is better','How far is a matched box from the true position? AMOTP averages the ground-plane position error across recall thresholds.'),
        T('scope',72,567,1136,45,'The log does not specify the detector checkpoint or all tracker settings.',22,{color:C.rust}),
        source(`${ref(logUrl,'Saved validation log')} · v1.0-trainval / val &nbsp; · &nbsp; ${ref(sources.evaluation+'#evaluation-metrics','nuScenes metric definitions')}`)
      ],'These are archived full-validation results. Neither the synthetic example nor the separate mini validation in the maintained repository produced these numbers. The log does not identify a complete configuration. Avoid attributing the result to any one implementation.'),
    classChart(),
    slide('identity',2,'Identity and continuity','A track can change ID or disappear for a while',
      'Follow one object from left to right. These two examples show different ways to lose continuity.',[
        ...identityExample('switch',72,metrics.IDS,'ID switches',['ID A','ID A','ID A','ID B','ID B'],'The object stays in view, but a different ID takes over. Look for competing matches near a crossing.'),
        R('divider',638,230,1,326),
        ...identityExample('frag',684,metrics.FRAG,'Track fragmentations',['ID A','ID A','Gap','ID A','ID A'],'The tracker loses the object, then finds it again. A gap can occur even if the original ID returns.'),
        source(`${ref(logUrl,'Recorded counts')} at the selected threshold for each class. The five-frame examples are schematic.`)
      ],'The diagrams illustrate the definitions. They do not reconstruct individual evaluator events. Switch and fragmentation counts are measured at class-specific confidence thresholds. A trajectory can contribute to both counts. Now look at the recorded scenes for possible explanations.')
  ];
}

function caseSlide(c) {
  return slide(c.id,3,c.label,c.title,null,[
    tag('observed-label',72,199,505,'Observation'),
    T('observed',72,242,512,155,c.observed,27),
    tag('test-label',72,418,505,'What to check',C.rust),
    T('test',72,459,510,146,c.test,24),
    I('figure',c.figure,643,141,565,466,c.caption),
    source(`${figureLink(c.figure)} &nbsp; · &nbsp; ${ref('./#archive-'+c.group,'More examples')}`)
  ],`${c.observed} ${c.caption} ${c.test} The proposed check is a question for a follow-up experiment. The archive documents the observation.`);
}

function pair(id,chapter,topic,title,intro,left,right,copy,links) {
  return slide(id,chapter,topic,title,intro,[
    ...[left,right].flatMap(([n,caption,alt],i)=>{
      const x=72+i*580;
      return [
        T('pair-'+i+'-heading',x,205,556,44,caption,24,{fontWeight:600,color:C.green,align:'center'}),
        I('figure-'+i,n,x,252,556,287,alt)
      ];
    }),
    T('finding',72,557,1136,62,copy,22),
    source(`${figureLink(left[0])} &nbsp; · &nbsp; ${figureLink(right[0])} &nbsp; · &nbsp; ${links}`)
  ],`${intro} ${left[2]} ${right[2]} ${copy} These are selected examples from the visual analysis. Use the original captions to check the interpretation.`);
}

function failures() {
  const intro=slide('sequences',3,'Occlusion','A pedestrian goes undetected for 13 frames',null,[
    I('figure',2,72,172,557,418,'A pedestrian trajectory annotated with 13 frames of missed detection'),
    tag('observed-label',688,183,520,'Observation'),
    T('observed',688,222,510,130,'Our car had one missing box. This pedestrian goes unseen by the detector for 13 consecutive frames.',26),
    tag('test-label',688,378,520,'What to watch',C.rust),
    T('test',688,418,510,118,'Follow the path into the gap. How far could the person move before the next detection?',25),
    jump('watch',688,548,490,49,'Replay four recorded scenes →','sequences-live',{fontSize:23}),
    source(`${figureLink(2)} · The annotation counts missed detections. It does not show how long the tracker kept the ID.`)
  ],'This is a gap in the input, not automatically a fragmentation in the output. Ask what the motion prediction and the probability of continued existence should look like over a much longer gap. The next slide opens the recorded sequences.');
  const bounds = {x:72,y:183,width:1136,height:454};
  const live=slide('sequences-live',3,'Sequence viewer','Replay the four scenes',
    'Watch for a gap, a restart or a change of ID.',[
      I('fallback',2,72,209,543,381,'The pedestrian goes undetected for 13 frames'),
      T('fallback-heading',657,229,530,50,'What survives the gap?',32,heading),
      T('fallback-copy',657,315,520,233,'There are 13 frames without a pedestrian detection. Compare the direction of motion before and after the gap. A plausible continuation needs both a surviving track and a compatible box.',25),
      T('fallback-link',657,566,516,38,ref('./#sequences','View the four recorded sequences'),20),
      R('live-demo-mount',bounds.x,bounds.y,bounds.width,bounds.height,'transparent',{opacity:0})
    ],'Choose a scene to start the archived animation at 2× speed. Stop shows the corresponding still or a related example. The viewer runs no tracker. Escape returns focus to the slides. Page Up and Page Down leave the viewer.');
  live.__demo={introSlide:intro.id,slide:live.id,inline:true,layout:'region',bounds,
    src:'./live/?embed=region',source:'./live/',title:'Original nuScenes tracking sequences',
    sandbox:'allow-scripts',hideSource:true,readyMessage:true,unloadWhenHidden:true};
  return [
    intro,live,...failureCases.map(caseSlide),
    pair('mht-pmb',3,'Method comparison','How do two trackers handle the same path?',
      'Compare multiple hypothesis tracking (MHT) with track-oriented Poisson multi-Bernoulli (TO-PMB).',
      [43,'MHT','The MHT result favours a hypothesis that ends the track.'],
      [44,'TO-PMB','The TO-PMB result for the same object.'],
      'Follow the blue curve. MHT favours ending this track. A single pair of outputs cannot establish an overall ranking.',ref('./#comparison','Comparison notes'))
  ];
}

function tradeoffs() {
  return [
    pair('birth',4,'Track initiation','A lower birth rate saved this car track',
      'Reducing the birth rate makes the tracker less likely to start a new ID for the next box.',
      [15,'Original setting · track ends','The original car track ends prematurely.'],
      [16,'Birth rate 0.001 · track continues','The lower birth rate resolved this premature termination.'],
      'This change also helped a pedestrian track. A turn and a class change still caused early termination.',
      `${ref(figureDetailUrl(14),'Pedestrian')} &nbsp; · &nbsp; ${ref(figureDetailUrl(18),'Turn')} &nbsp; · &nbsp; ${ref(figureDetailUrl(20),'Class change')}`),
    slide('tradeoff',4,'Separate tuning experiment','Fewer restarts came with more wrong matches',
      'The earlier tuning notes report a drop in the overall score after lowering the birth rate.',[
        T('before-metric',72,226,425,110,'0.707',81,{...heading,color:C.green}),
        T('before-heading',72,350,460,56,'Baseline reported in the notes',25),
        T('arrow',536,241,140,100,'→',68,{color:C.muted}),
        T('after-metric',701,226,487,110,'0.690',81,{...heading,color:C.rust}),
        T('after-heading',701,350,496,56,'AMOTA at a birth rate of 0.001',25),
        T('reason',72,422,1126,78,'The analysis attributes the drop to incorrect matches. Some detections from new objects went to existing tracks.',25),
        ...band('The <b>0.761</b> validation result belongs to a different run. The available settings do not support a direct comparison.',true),
        source(ref('./#tuning','Tuning notes and paired figures')+' · The saved tuning log confirms the 0.690 endpoint.')
      ],'The original analysis reports both values. Only the endpoint is separately confirmed by the lower-birth-rate log. The notes attribute the decline to wrong associations. Complete matched configurations are unavailable, so the change is an observation, not a controlled estimate of the effect of this parameter.'),
    pair('coalescence',4,'Wrong matches','A longer track can still be wrong',
      'Even when an ID survives, check that it still follows one physical object.',
      [66,'Coalescence','The estimated paths of different objects can become indistinguishable.'],
      [73,'A long association','The archive flags the connection across distant positions.'],
      'On the left, check whether two paths remain distinct. On the right, follow the dotted link and ask how far the object could have moved in that time.',
      ref('./#archive-coalescence','More examples')),
    slide('next',4,'Proposed experiments','What would reduce both kinds of error?',
      'Keep the detections and validation split fixed. Count premature restarts and wrong associations alongside the average score.',[
        ...row('birth-test',224,'Birth rate','Compare a fixed rate with a higher one in crowded regions and a lower one in sparse regions. Do fewer tracks restart in sparse scenes?'),
        ...row('label-test',351,'Class evidence','Combine class probabilities across frames. How often does a brief change of label still interrupt the track?'),
        ...row('motion-test',478,'Motion and survival','Test a turning model on curves. Separately, vary survival through occlusions and measure which gaps the tracker can bridge.'),
        source(`${ref('./#lessons','Experiment plan')} · Save the detector checkpoint, tracker settings, code revision and evaluation protocol for each test.`)
      ],'These are proposed tests, not measured gains. The birth-rate proposal comes directly from the original observations. To isolate causes, change one setting at a time and use the same evaluation inputs.'),
    slide('takeaways',4,'Takeaway','When should the tracker keep the same ID?',null,[
      T('answer',72,191,565,188,'Keep the ID while the motion and the new detection still support the same object.',36,{...heading,color:C.green}),
      T('car',72,404,541,94,'For the car, predicting 11.8 m bridged the missing frame. The next box fit the same path.',23),
      T('buses',72,515,541,115,'At a crossing, two paths can fit. Check which object each ID follows after the paths separate.',23),
      I('figure',5,683,152,525,435,'A crossing in which the recorded analysis identifies an ID switch'),
      T('caption',683,602,525,40,`${figureLink(5)} · ID switch at a crossing`,17,{color:C.muted})
    ],'Return to the opening question. Moving through a gap requires a prediction. Resolving competing objects also requires evidence about which path belongs to whom. A more continuous trajectory is useful only when the identity is right.')
  ];
}

function extensions() {
  return slide('s-extensions',0,'Extensions','Figures, code and experiment records',
    'Revisit the evidence behind the talk or run the four-frame example.',[
      ...row('figures',209,ref('./#archive','Original figures →'),`${figures.length} figures with their captions, including ${ref('./#sequences','four recorded sequences')} and the ${ref('./#comparison','MHT and TO-PMB comparison')}.`),
      ...row('code',341,ref(sources.repo,'RFS_Filters →'),`Run the ${ref(exampleUrl,'synthetic car example')}, inspect the ${ref(code.runner,'nuScenes runner')} or compare classical and random finite set ${ref(code.filters,'filters')} in ${ref(code.simulation,'simulation')}.`),
      ...row('results',472,ref(logUrl,'Validation log →'),`Read the ${ref('./#results','per-class results')} alongside the ${ref(sources.evaluation,'nuScenes metric definitions')}. The ${ref(code.evaluation,'archived evaluation code')} and ${ref(code.archivedTrackers,'tracker implementations')} provide historical context.`),
      source(`${ref('./#code','Sources and attribution')} &nbsp; · &nbsp; ${ref(code.archivedReadme,'Historical README')} &nbsp; · &nbsp; ${ref(code.procedure,'PMBMGNN procedure')}`)
    ],'The repository includes GNN, PDA, JPDA, GM-PHD, GM-CPHD, PMB, PMBM and GNN-PMB. Keep the current examples separate from archived configurations. The historical README describes implementation limitations and credits prior MATLAB work. The original published figures retain their original labels.');
}

export function buildSlides() {
  const slides = [cover(),{id:'contents'},...tracking(),...results(),...failures(),...tradeoffs(),extensions()];
  slides[1] = contents(slides);
  const ids = new Set(slides.map(s=>s.id));
  return slides.map(({chapter,...s},i)=>{
    s.elements.push(...footer(slides,i));
    for (const e of s.elements) {
      if (e.link && !ids.has(e.link)) throw new Error(`Broken slide link ${s.id} → ${e.link}`);
    }
    if (s.__demo) {
      if (slides[i-1]?.id !== s.__demo.introSlide) throw new Error('Missing sequence introduction');
      s.__demo.slideIndex = i;
    }
    return s;
  });
}
