import {createRequire} from 'node:module';
import {applyDeckExtensions} from '../assets/deck-extensions.mjs';
const require=createRequire(import.meta.url),BP=require('./model.js'),G=require('./graph.js');
const result=BP.run();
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
function graph(x,y,w,phase=0){
  const scale=w/720,shapes=[];
  for(const [f,v] of BP.edges){
    const a=G.nodes[f],b=G.nodes[v];
    shapes.push(L(`edge-${f}-${v}`,x+a[0]*scale,y+a[1]*scale,x+b[0]*scale,y+b[1]*scale,'#9BAB9F',3));
  }
  for(const m of Object.values(result.messages).filter(m=>phase==='in'?m.to==='x3':m.phase===phase)){
    const p=G.segment(m.from,m.to,phase===3?8:0),dx=p.x2-p.x1,dy=p.y2-p.y1,angle=Math.atan2(dy,dx),k=m.from+'-'+m.to;
    const color=m.from==='x3'?C.rust:C.green;
    shapes.push(L(`message-${k}`,x+p.x1*scale,y+p.y1*scale,x+p.x2*scale,y+p.y2*scale,color,4));
    for(const side of [-1,1])shapes.push(L(`arrow-${k}-${side}`,x+p.x2*scale,y+p.y2*scale,x+(p.x2-14*Math.cos(angle+side*.52))*scale,y+(p.y2-14*Math.sin(angle+side*.52))*scale,color,4));
  }
  for(const [n,[nx,ny]] of Object.entries(G.nodes)){
    const isX=n.startsWith('x'),sz=(isX?58:36)*scale,cx=x+nx*scale,cy=y+ny*scale;
    shapes.push(B('node-'+n,cx-sz/2,cy-sz/2,sz,sz,isX?(n==='x3'?C.soft:C.panel):C.ink,{shape:isX?'ellipse':'rect',stroke:isX?(n==='x3'?C.green:C.ink):'none',strokeWidth:2,radius:3}));
    shapes.push(T('label-'+n,cx-35*scale,cy+(isX?-21:21)*scale,70*scale,42*scale,I(G.tex(n)),Math.max(17,23*scale),{align:'center',valign:'middle'}));
  }
  return shapes;
}
const source='Kschischang, Frey & Loeliger (2001)',paperURL='https://doi.org/10.1109/18.910572';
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
function slide(id,section,title,sub,elements,notes,ref='Section II · pp. 499–503'){
  const teaching=ref.startsWith('Teaching');
  slides.push({id,background:C.paper,transition:'none',notes:`${notes}\n\n${teaching?ref:source+', '+ref+'. '+paperURL}`,elements:[
    label('section',72,35,1110,section.toUpperCase(),C.rust,{letterSpacing:1.3}),
    T('title',72,70,1136,58,title,38,{fontFamily:serif,fontWeight:700,lineHeight:1.15}),
    T('subtitle',72,129,1136,44,sub,16,{color:C.muted}),...elements,
    ...chrome(teaching?ref:`${source} · ${ref}`)]});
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
  ],notes,demo==='lamp'?'Teaching example · seven equally likely snapshots':'Example 1 · illustrative weights');
}

slide('overview','Factor graphs / a field guide','Factor graphs and the sum-product algorithm.',
  'A worked example based on the factor graph of Frank R. Kschischang, Brendan J. Frey and Hans-Andrea Loeliger.',[],
  'Start with the lamp as a counting problem. The original paper supplies the graph and message rules. The lamp, switches, sensors and all numerical weights are teaching choices.');
slide('contents','A guide to the examples','Follow one question through the graph.',
  'Choose a topic or use the arrow keys. Each interactive example follows its introduction.',[],
  'The first three demonstrations build a single marginal. The last one computes the other four using the same messages.');

slide('marginal-problem','01 · A marginal probability','How often is the lamp on?',
  'Pick one of seven snapshots at random. Each shows a lamp and what a nearby sensor reported.',[
  box('count-bg',72,184,610,356),label('count-head',96,204,542,'SEVEN SNAPSHOTS · EACH DOT COUNTS ONCE'),
  ...['Sensor off','Sensor on','Total'].map((s,i)=>T('col-'+i,250+i*132,259,128,30,s,18,{align:'center',fontWeight:600})),
  B('count-line',96,303,558,1,C.rule),B('row-line',96,397,558,1,C.rule),
  ...BP.tables.D.flatMap((row,i)=>{
    const y=351+96*i,color=i?C.green:C.blue;
    return [
      T('lamp-'+i,99,y-15,142,36,i?'Lamp on':'Lamp off',21,{fontWeight:650,color}),
      ...row.flatMap((n,j)=>Array.from({length:n},(_,k)=>B(`dot-${i}-${j}-${k}`,304+j*132+(k-(n-1)/2)*28,y-10,20,20,color,{shape:'ellipse'}))),
      T('total-'+i,514,y-23,128,48,String(row[0]+row[1]),30,{color,align:'center',fontFamily:serif,fontWeight:700})
    ];
  }),
  box('norm-tint',704,184,504,356,C.soft),label('question',730,204,440,'KEEP THE LAMP STATE'),
  T('prob-note',730,247,452,90,'The lamp is on in three snapshots. Count both sensor readings, since either can occur.',22),
  equation('norm',730,334,452,92,R`P(\text{lamp on})=\frac{1+2}{4+3}=\frac37`,25),
  T('marginal',730,441,452,82,'This is a <b>marginal probability</b>. We added over the sensor readings to leave just the lamp state.',19),
  ...band('try',564,'<b>Try it next.</b> If the sensor says “on,” which snapshots still count?',C.cool,21)
],'The seven illustrative snapshots define an isolated two-variable model. The row counts are 4 and 3. If the sensor reads on, only the right column remains, so the probability is 2/3. The next model uses the same counts as one factor in a larger product.','Teaching example · seven equally likely snapshots');
live('marginal-problem','lamp','Use Next step to add each row. At the last step, change the sensor reading from Unknown to On.',
  'The lamp is off in four snapshots and on in three. The two columns show what the sensor reported.',
  'Unknown keeps all seven snapshots. With an off reading one of four matching snapshots has the lamp on. With an on reading it is two of three. Reset restores the unknown reading. The next slides use unknown readings throughout.');


slide('factor-graph','01 · Read a factor graph','Two switches and two sensors share one lamp.',
  'Each variable has two states. A switch can be up or down, the lamp can be off or on, and each sensor can report off or on.',[
  box('diagram',72,184,666,347),label('diagram-heading',96,202,600,'THE TREE FROM EXAMPLE 1 · LAMP IN GREEN'),
  ...graph(94,231,617),
  ...panel('variables',758,184,450,167,'CIRCLES · VARIABLES',
    `${I('x_1,x_2')} are the two switches. ${I('x_3')} is the lamp. ${I('x_4,x_5')} are the sensor readings. All five are unknown.`,C.soft,20),
  ...panel('factors',758,370,450,161,'SQUARES · FACTORS',
    `A factor assigns a weight to each setting of its neighbors. The lines show which variables it uses. For example, ${I('f_D')} uses only ${I('x_3')} and ${I('x_4')}.`,C.panel,19),
  ...band('topology-note',551,`This is the paper’s graph with our own weights. We want ${I(R`P(x_3=1)`)}, the probability that the lamp is on.`,C.cool)
],'Trace an edge from the lamp to each of the three adjacent squares. Each square reads only the circles it touches. These are undirected edges. A later arrow indicates a calculation, not causation. The lamp story is an illustration of the five-variable tree in the paper.','Example 1 · Eq. (2) · Fig. 1');

slide('numerical-example','01 · The numerical model','Each factor assigns a local weight.',
  'Read every pair in state order [0, 1]. Larger weights favor a setting. The seven snapshots supply one table in this larger model.',[
  box('weights',72,184,552,360),label('switch-head',96,203,500,'TWO SWITCHES AND THE LAMP'),
  equation('unary',86,232,524,56,R`f_A=[0.7,0.3],\quad f_B=[0.4,0.6]`,23),
  T('binary',96,303,502,64,`The weights favor 0 for switch 1 and 1 for switch 2. When the switches differ, ${I('f_C')} favors the lamp being on.`,19),
  equation('xor',84,380,528,94,R`f_C=\begin{cases}0.85&x_3=x_1\oplus x_2\\0.15&\text{otherwise}\end{cases}`,23),
  T('xor-def',96,483,502,52,`${I(R`\oplus`)} means XOR. It gives 1 for different settings and 0 for matching settings.`,18),
  box('sensor',644,184,564,360,C.soft),label('sensor-head',668,203,510,'TWO SENSORS'),
  equation('D',660,233,260,116,R`f_D=\begin{pmatrix}3&1\\1&2\end{pmatrix}`,24),
  equation('E',928,233,260,116,R`f_E=\begin{pmatrix}2&1\\1&4\end{pmatrix}`,24),
  T('matrix-note',668,366,514,77,`Rows give the lamp state ${I('x_3')}. Columns give the sensor reading ${I('x_4')} for ${I('f_D')} or ${I('x_5')} for ${I('f_E')}.`,20),
  T('matrix-read',668,455,514,82,`For example, the bottom right entry of ${I('f_E')} gives weight 4 when both the lamp and the second sensor are on.`,19),
  ...band('weights-note',561,'<b>These are relative weights.</b> Only after combining the factors and dividing by the total can we read off probabilities.',C.warm,19)
],'State 1 represents the second switch position, lamp on or a positive sensor reading. The adjustable agreement weight q defaults to 0.85. These tables are potentials. Their row sums are meaningful and must not be divided out. Neither sensor is observed in the full model.','Teaching model · binary states and illustrative weights');

slide('joint','01 · From one setting to a marginal','Multiply within a setting. Add across settings.',
  'Five binary variables give 32 possible settings. To find the lamp probability directly, group their weights by the lamp state.',[
  box('product-bg',72,184,1136,139,C.soft),
  label('product-title',96,202,1088,'THE WEIGHT OF ONE COMPLETE SETTING'),
  equation('example-product',84,229,1112,72,R`g(\mathbf x)=f_A(x_1)\,f_B(x_2)\,f_C(x_1,x_2,x_3)\,f_D(x_3,x_4)\,f_E(x_3,x_5)`,24),
  box('one-setting',72,343,557,298),label('setting-title',96,362,496,'ONE OF THE 16 LAMP-ON SETTINGS'),
  T('setting-input',96,410,514,81,`Take ${I(R`\mathbf x=(0,1,1,1,1)`)}. The switches differ, the lamp is on and both sensors report on.`,20),
  equation('setting-weight',89,493,524,66,R`0.7\times0.6\times0.85\times2\times4=2.856`,21),
  T('weight-note',96,574,510,60,'This setting adds 2.856 to the lamp-on total.',19),
  box('all-settings',650,343,558,298),label('all-title',674,362,500,'TWO TOTALS, ONE PROBABILITY'),
  T('sum-copy',674,409,509,77,`Let ${I('g_3(t)')} be the total weight of the 16 settings with the lamp fixed at ${I('t')}.`,20),
  equation('marginal',670,490,518,85,R`P(x_3=1)=\frac{g_3(1)}{g_3(0)+g_3(1)}`,24),
  T('avoid',674,578,506,55,'Can we find both totals with smaller sums?',19,{color:C.green,fontWeight:600})
],'The global function g is a product of local factors. Summing over all variables except one gives the unnormalized marginal for that variable. In a finite model of nonnegative weights, a strictly positive total mass Z lets us normalize. Every setting here has positive weight.','Eqs. (1)–(2) · p. 499');

slide('distributivity','02 · Messages','Each branch sends two numbers to the lamp.',
  'Each branch sends a message with two entries. For each lamp state, the entry is the total weight of that branch’s settings.',[
  box('branch-box',72,184,626,355),label('branch-heading',96,203,577,'THREE INCOMING MESSAGES'),
  ...graph(110,222,548,'in'),
  T('branch-meaning',101,498,563,36,'Each arrow carries a pair in the order [off, on].',18,{align:'center',color:C.green}),
  box('right',718,184,490,355,C.soft),label('d-h',742,203,440,'THE FIRST SENSOR · SUM OVER ITS READING'),
  equation('d-msg',732,235,459,96,R`m_D(t)=\sum_{x_4=0}^{1}f_D(t,x_4)`,24),
  equation('d-values',730,333,464,67,R`m_D=[3+1,\;1+2]=[4,\;3]`,22),
  T('e-values',742,432,442,90,`The second sensor does the same thing. Its row totals give ${I('m_E=[3,5]')}. The switch branch still has to send ${I('m_C')}.`,19),
  box('decomp-bg',72,559,1136,83),label('product-label',96,591,333,'MULTIPLY AT EACH LAMP STATE'),
  equation('g3-decomp',424,567,746,66,R`g_3(t)=m_C(t)\,m_D(t)\,m_E(t),\qquad t\in\{0,1\}`,23)
],'Here m_D is shorthand for the message from factor D to the lamp. Holding the lamp fixed makes the sums over the switch pair, sensor D and sensor E separable by distributivity. The sensor variables have no additional factors, so their incoming contributions are one.','Eq. (4) · Fig. 7');

slide('factor-message','02 · The switch branch','Four switch settings give one message entry.',
  'Hold the lamp on. Multiply the three weights for each switch pair, then add all four products.',[
  box('factor-band',72,184,1136,111,C.soft),
  equation('central-message',94,194,1090,94,R`m_C(1)=\sum_{x_1,x_2}f_A(x_1)\,f_B(x_2)\,f_C(x_1,x_2,1)`,25),
  box('factor-one',72,315,553,221),label('term-label',96,334,494,'ONE PAIR · FIRST SWITCH 0, SECOND SWITCH 1'),
  T('why-term',96,379,507,72,`The switches differ, so XOR gives 1. The lamp agrees and ${I('f_C')} assigns weight 0.85.`,20),
  equation('term',87,451,522,62,R`0.7\times0.6\times0.85=0.357`,23),
  box('factor-all',645,315,563,221),label('four-title',669,334,511,'ALL FOUR PAIRS · 00, 01, 10, 11'),
  equation('four-terms',665,374,523,65,R`0.042+0.357+0.102+0.027=0.528`,21),
  T('sum-output',669,454,514,81,`Repeat with the lamp off to get 0.472. The full message is ${I('m_C=[0.472,0.528]')}.`,20),
  ...band('factor-observe',556,`<b>Try it next.</b> Follow the four products. Then set the XOR agreement weight ${I('q')} to 0.50. What happens to the two entries?`,C.cool,19)
],'This is the factor-to-variable message in step 3. The messages from the switches equal their unary weights. Changing the retained state swaps the agreement and disagreement weights. Only factors A, B and C contribute. The numerical products are specific to this teaching model.','Section II-D · step 3');
live('factor-message','factor','Advance one switch pair at a time. Compare Off and On, then lower XOR agreement to 0.50.',
  'The first switch pair adds 0.042 to the sum for lamp on. The other three rows follow one at a time.',
  'For the default lamp-on case the running sums are 0.042, 0.399, 0.501 and 0.528. The final screen compares both entries. With agreement 0.5 the switch message becomes uniform. The two sensor branches can still favor one lamp state.');

slide('beliefs','02 · Combine the branches','All three messages determine the probability.',
  'The sensor tables have unequal row totals. Even with unknown readings, the first favors off and the second favors on.',[
  ...[0,1].flatMap(i=>{
    const x=72+578*i, color=i?C.green:C.blue;
    return [
      box('state-'+i,x,184,558,215,i?C.soft:C.cool),
      label('state-head-'+i,x+24,204,490,i?'LAMP ON · SECOND ENTRY OF EACH MESSAGE':'LAMP OFF · FIRST ENTRY OF EACH MESSAGE',color),
      equation('default-g3-'+i,x+18,249,522,62,i?R`g_3(1)=0.528\times3\times5=7.920`:R`g_3(0)=0.472\times4\times3=5.664`,23),
      B('track-'+i,x+28,340,500,18,C.panel,{radius:5}),
      B('weight-'+i,x+28,340,500*result.raw.x3[i]/8,18,color,{radius:5})
    ];
  }),
  box('norm-bg',72,420,1136,129),label('normalization',96,439,430,'NORMALIZE · DIVIDE BY THE TOTAL WEIGHT'),
  T('normalization-note',96,479,468,49,`${I('Z=5.664+7.920=13.584')}`,23),
  equation('belief-eq',524,437,653,95,R`P(x_3=1)=\frac{7.920}{13.584}\approx 58.3\%`,28,C.green),
  ...band('verify',569,'<b>Check it next.</b> Compare this answer with the sum of all 32 settings. Look for the setting with weight 2.856.',C.panel,19)
],'All three branches are present exactly once. Sensor D slightly favors off but sensor E favors on more strongly. The three on entries multiply to 7.92 and the three off entries to 5.664. The bars share a scale from 0 to 8. Dividing by the same Z gives probabilities summing to one.','Section II-D · termination');
live('beliefs','combine','Multiply one branch at a time. At the final step, select any of the 32 settings to see its five weights.',
  'The first sensor contributes [4, 3]. Next the other sensor and the switch branch join it.',
  'For each lamp state, we can add 4 switch terms and 2 terms per sensor instead of listing all 16 combinations. This demonstration multiplies the resulting three messages. The first sensor supplies 4 and 3. The second brings the products to 12 and 15. The switches yield 5.664 and 7.92. Direct enumeration independently adds 16 settings per state and recovers the same totals.');

slide('update-rules','03 · From one marginal to all five','A reply leaves out the recipient’s message.',
  'The two directions along the same edge carry different information. Each uses only the factors on its own side.',[
  box('variable',72,184,556,363,C.soft),label('var-head',96,204,503,'CIRCLE → SQUARE · MULTIPLY'),
  T('var-copy',96,251,505,87,`When the lamp replies to ${I('f_C')}, it uses only the two sensors. Multiply entries for the same lamp state.`,20),
  equation('var-example',91,332,517,61,R`\mu_{x_3\to f_C}=[4\cdot3,\;3\cdot5]=[12,15]`,21),
  B('v-rule',98,415,504,1,C.rule),
  equation('var-eq',88,439,525,86,R`\mu_{x\to f}(x)=\prod_{h\in N(x)\setminus\{f\}}\mu_{h\to x}(x)`,21),
  box('factor',649,184,559,363),label('factor-head',673,204,509,'SQUARE → CIRCLE · MULTIPLY, THEN SUM'),
  T('factor-copy',673,251,511,87,`When ${I('f_C')} replies to the lamp, it uses only the switches and its own table. Add over the possible switch pairs.`,20),
  equation('factor-example',666,332,525,61,R`\mu_{f_C\to x_3}=m_C=[0.472,0.528]`,22),
  B('f-rule',675,415,507,1,C.rule),
  equation('factor-eq',660,439,535,86,R`\mu_{f\to x}(x)=\sum_{\mathbf{x}_{N(f)\setminus\{x\}}}f(\mathbf{x}_{N(f)})\!\!\prod_{y\in N(f)\setminus\{x\}}\!\!\mu_{y\to f}(y)`,18),
  ...band('leaf-note',566,`${I('N(v)')} lists the neighbors of node ${I('v')}. The symbol ${I(R`\mu_{u\to v}`)} means the message sent from ${I('u')} to ${I('v')}.`,C.cool,19)
],'Both directions use the same order of states. In the lower right expression the sum ranges over assignments to all neighboring variables except x. The factor itself also depends on x, which stays fixed. At a variable with no other neighbor the empty product equals one. A unary factor simply supplies its own values.','Eqs. (5)–(6) · Fig. 6 · p. 502');

slide('schedule','03 · Figure 7','Five rounds give all five marginals.',
  'A leaf has one neighbor. Start at the leaves, move inward to the lamp, then send replies back out.',[
  box('schedule-figure',72,184,602,357),
  label('phase-focus',96,204,551,'ROUND 1 · THE FOUR LEAVES SEND FIRST'),
  ...graph(105,219,535,1),
  T('leaf-detail',95,483,550,51,`Leaf factors send their own weights. A leaf variable sends ${I('[1,1]')}, giving both states equal weight.`,17,{color:C.muted}),
  box('rounds',694,184,514,357,C.soft),
  ...['Four leaves send initial messages.','The switches pass weights inward. Each sensor factor adds across its rows.','The lamp and its switch factor exchange messages. The lamp marginal is ready.','Both switch marginals are ready.','Both sensor marginals are ready.'].flatMap((copy,i)=>[
    T('phase-number-'+(i+1),718,210+i*63,43,37,num(i+1),18,{fontFamily:mono,color:C.green,fontWeight:700}),
    T('phase-copy-'+(i+1),768,209+i*63,420,60,copy,18)
  ]),
  ...band('observe',562,`<b>Try it next.</b> Select the lamp ${I('x_3')} in round 2. Advance to round 3 and watch the last input turn a partial result into an exact one.`,C.cool,19)
],'This is the parallel schedule in Figure 7. The rounds send 4, 4, 2, 4 and 4 messages. At round 2 the lamp has only the sensor inputs. The switch branch arrives in round 3. Round 4 completes both switch marginals and round 5 completes both sensor marginals. The last round also includes both replies to unary factors.','Fig. 7 · Section II-D · p. 503');
live('schedule','schedule','Choose Next step or Play. Select an arrow to inspect a message, or select a circle to see how its probability changes.',
  'The first four messages move from the leaf factors and the two sensor variables toward the center.',
  'Rust marks the selected message. Green marks its inputs, and blue shows the other new arrows. The selector includes messages from earlier rounds. For the lamp, the partial probability after round 2 is 15/27. The third input changes it to 7.92/13.584 in round 3. Varying either switch weight leaves the reverse message [12, 15] unchanged. Each reset restores the default model.');

slide('tree-exactness','04 · Why this works','Cutting one edge separates the tree.',
  'The two directions on that edge summarize disjoint sets of factors. Their product counts each factor once.',[
  box('tree-bg',72,184,688,355),
  label('left-heading',96,205,280,'SWITCH SIDE · A, B, C'),
  label('right-heading',460,205,275,'SENSOR SIDE · D, E',C.rust,{align:'right'}),
  ...graph(89,233,652,3),
  ...Array.from({length:18},(_,i)=>B(i?'cut-'+i:'cut',403,211+i*17,2,9,C.rust)),
  box('directions',780,184,428,355,C.soft),
  label('cut-label',804,205,378,'TWO DIRECTIONS ON ONE EDGE'),
  equation('edge-forward',793,250,403,59,R`\mu_{f_C\to x_3}=[0.472,0.528]`,20,C.green),
  equation('edge-back',793,319,403,59,R`\mu_{x_3\to f_C}=[12,15]`,20,C.rust),
  T('cut-meaning',804,404,379,112,'Fix the lamp state. The switches and sensors can now be summed separately. Multiply the two results for that state.',20),
  ...band('cut-proof',560,`Nine edges carry 18 directed messages for all five marginals. A factor with many inputs can still require a large local sum.`,C.cool,19)
],'Cut the edge between factor C and the lamp. The components contain disjoint factors and refer to a common boundary state x3. Multiplying the opposite messages gives the unnormalized marginal at x3. The same argument applies to any edge of a tree. For a dense factor with k binary arguments, one outgoing entry may require summing over 2 to the power k minus one assignments.','Section II-B · p. 503 · Appendix A');

slide('beyond-trees','04 · Where the rules apply','What changes when the graph has a cycle?',
  'If a second path connects the two sides, cutting one edge no longer separates them. A message can return through that path.',[
  box('loopy-background',72,184,526,457,C.warm),
  label('loop-head',97,204,482,'A CYCLE · TWO SHARED VARIABLES',C.rust),
  ...[[185,315,335,251],[335,251,485,315],[485,315,335,379],[335,379,185,315]].map(([x,y,u,v],i)=>L('loop-edge-'+i,x,y,u,v,C.rust,3)),
  ...[185,485].flatMap((x,i)=>[B('loop-x-'+i,x-30,285,60,60,C.panel,{shape:'ellipse',stroke:C.ink,strokeWidth:2}),
    T('loop-var-'+i,x-27,294,54,42,I(i?'v':'u'),23,{align:'center',valign:'middle'})]),
  ...[251,379].flatMap((y,i)=>[B('loop-f-'+i,317,y-18,36,36,C.ink,{radius:3}),
    T('loop-f-name-'+i,364,y-22,80,40,I(i?'h':'f'),22,{valign:'middle'})]),
  T('loop-copy',98,442,470,180,'<b>Loopy belief propagation</b> repeats the same local updates. Messages can reuse information that has already traveled around the cycle.<br><br>They may fail to converge. Even if they converge, the marginals can be inaccurate.',19),
  ...[
    ['A CHAIN · FORWARD–BACKWARD','In a hidden Markov model, messages from the past and the future combine to give the probability of each hidden state.'],
    ['A LINEAR GAUSSIAN MODEL · KALMAN FILTER','On a linear Gaussian chain, forward messages use means and covariances. Summation becomes integration.'],
    ['A DIFFERENT QUESTION · VITERBI','To find the best path, replace the sum with a maximum and keep track of the winning choices.']
  ].flatMap(([h,b],i)=>panel('family-'+i,618,184+156*i,590,145,h,b,i===0?C.soft:C.panel,18))
],'A pair of factors f and h sharing u and v forms a four-edge cycle in a bipartite graph. The single-cut proof for a tree no longer applies. This does not imply failure on every cyclic graph. In a chain, ordinary sum-product computes marginals. Viterbi uses a different operation and traceback to find a best path.','Sections IV–V · pp. 507–514');

slide('summary','04 · Takeaways','A marginal uses every incoming message.',
  'With the default weights, the lamp is on with probability 58.3%. This is the result for all three branches together.',[
  box('summary-left',72,184,537,455,C.soft),
  ...[
    ['01 · HOLD ONE STATE FIXED',`For the lamp-on entry, keep ${I('x_3=1')}. Sum over both sensor readings and all switch pairs in their own branches.`],
    ['02 · MULTIPLY MATCHING ENTRIES',`Multiply the three on weights to get 7.920. Repeat for off to get 5.664.`],
    ['03 · DIVIDE BY THE TOTAL',`The total weight is 13.584. The lamp-on share is ${I(R`7.920/13.584\approx0.5830`)}.`]
  ].flatMap(([h,b],i)=>[label('step-head-'+i,98,208+i*141,485,h),T('step-body-'+i,98,244+i*141,479,97,b,19)]),
  box('summary-right',630,184,578,455),label('final-prob',655,210,535,'PROBABILITY OF STATE 1 · DEFAULT WEIGHTS'),
  ...BP.variables.flatMap((v,i)=>{
    const y=275+i*58, p=result.beliefs[v][1],color=i===2?C.green:C.blue;
    return [
      T('belief-label-'+v,655,y,147,36,`${['Switch 1','Switch 2','Lamp','Sensor D','Sensor E'][i]} ${I(G.tex(v))}`,18),
      B('belief-track-'+v,810,y+5,249,16,C.cool,{radius:4}),
      B('belief-bar-'+v,810,y+5,249*p,16,color,{radius:4}),
      T('belief-number-'+v,1072,y-2,106,38,p.toFixed(4),20,{color,fontWeight:700,align:'right'})];
  }),
  T('check-note',655,572,527,57,'Direct enumeration of all 32 settings gives the same probabilities to the four decimal places shown.',17,{color:C.muted})
],'The five probabilities describe separate events, so the five bars need not sum to one. Each variable has its own two-state marginal. With the default inputs, the unnormalized entries at every variable sum to 13.584.','Teaching model · exact check by enumeration');

slide('references','Sources and reading','The original paper and the worked example.',
  'The paper supplies the graph, update rules and schedule. The lamp story and numerical results come from this teaching model.',[
  box('citation',72,184,1136,194),
  T('citation-title',96,203,1090,52,'Factor Graphs and the Sum-Product Algorithm',30,{fontFamily:serif,fontWeight:700,link:paperURL}),
  T('citation-authors',96,262,1090,80,'Frank R. Kschischang, Brendan J. Frey and Hans-Andrea Loeliger<br>IEEE Transactions on Information Theory, 47(2), 498–519, February 2001.',19),
  T('doi-link',96,332,453,36,'DOI 10.1109/18.910572 ↗',18,{color:C.green,link:paperURL}),
  T('author-copy',570,332,530,36,'Read the paper at ETH Zürich ↗',18,{color:C.green,link:'https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf'}),
  ...panel('reading-guide',72,398,555,240,'FIND THE MATH IN THE PAPER',
    'Pages 499–500 give the factorization and its tree.<br><br>Page 502 gives the two message rules. Figure 7 on page 503 shows all five rounds. Section V discusses cycles.',C.soft,19),
  ...panel('reading-check',647,398,561,240,'REVISIT THE EXAMPLES',
    'The reading view includes the numerical tables, the worked calculations and the check against all 32 settings.',C.panel,20),
  T('read-static',671,569,493,38,'Reading and print view ↗',19,{color:C.green,link:'https://bailiping.com/factor-graphs/study.html'})
],'The five-node variable set and the five factor scopes follow Example 1. The four interactive examples make additional teaching choices to evaluate those symbolic expressions.','IEEE Trans. Inf. Theory · 47(2)');


export const deck=applyDeckExtensions({format:'bento/slides',version:1,docId:'factor-graphs-sum-product',title:'Factor Graphs & the Sum-Product Algorithm',readonly:true,meta:{author:'Bai Liping',subject:'The opening example of Kschischang, Frey & Loeliger (2001)',company:'bailiping.com'},size:{width:1280,height:720},theme:{background:C.paper,color:C.ink,accent:C.green,fontFamily:sans},slides},'factor-graphs');
export const inlineLiveMap=labs.map(({introSlide,slide,demo,title})=>({introSlide,slide,slideIndex:deck.slides.findIndex(s=>s.id===slide),inline:true,layout:'region',bounds,src:`./live/?demo=${demo}&embed=region`,source:`./live/?demo=${demo}`,title,sandbox:'allow-scripts',hideSource:true,readyMessage:true,unloadWhenHidden:true}));
for(const [i,s] of deck.slides.entries()){
  const page=s.elements.find(e=>e.id==='slide-number');
  if(page)page.html=`${num(i+1)} / ${deck.slides.length}`;
}

// Populate the index only after extensions and labs have their final page numbers.
const chapters=[
  ['marginal-problem','Count the snapshots','One lamp and one sensor'],
  ['factor-graph','Read the graph','Variables, factors and weights'],
  ['joint','Score one setting','From 32 settings to two totals'],
  ['distributivity','Read a message','One pair of weights per branch'],
  ['factor-message','Calculate a message','Four switch combinations'],
  ['beliefs','Combine the branches','Normalize and check all 32 cases'],
  ['update-rules','Send a reply','Two local update rules'],
  ['schedule','Follow five rounds','Inspect any of the 18 messages'],
  ['tree-exactness','Cut an edge','Why the calculation is exact'],
  ['beyond-trees','Explore cycles','When exactness can fail'],
  ['summary','Review the results','Five marginal probabilities'],
  ['references','Read the paper','Figures, equations and study notes']
];
const first=deck.slides[0].elements;
first.push(
  T('cover-claim',72,190,617,65,'How likely is it that',47,{fontFamily:serif,fontWeight:700,lineHeight:1.13}),
  T('cover-answer',72,248,617,65,'the lamp is on?',47,{fontFamily:serif,fontWeight:700,lineHeight:1.13,color:C.green}),
  T('cover-copy',74,344,574,110,'Start with seven snapshots. Then follow the messages from two switches and two sensors to find one probability.',22,{color:C.muted}),
  ...[['01','Read the graph','factor-graph'],['02','Compute a message','factor-message'],['03','Run five rounds','schedule']].flatMap(([n,copy,id],j)=>{
    const x=72+[0,193,428][j],w=[178,220,184][j];
    return [box('chapter-'+j,x,467,w,91,[C.soft,C.cool,C.soft][j]),
      T('toc-n-'+j,x+16,483,w-32,26,n,14,{fontFamily:mono,color:C.green,link:id}),
      T('toc-t-'+j,x+16,514,w-29,33,copy,17,{fontWeight:650,link:id})];
  }),
  label('cover-nav',74,596,625,`${deck.slides.length} SLIDES · ${labs.length} LIVE DEMOS · ARROW KEYS TO ADVANCE`),
  box('route',709,184,499,451),
  label('route-heading',735,205,442,'FIVE VARIABLES · FIVE FACTORS'),
  ...graph(723,234,469,'in'),
  B('cover-line',735,461,446,1,C.rule),
  ...[['marginal-problem','Start with the lamp'],['beliefs','Check the probability'],['contents','Browse all topics']].map(([id,copy],i)=>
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
