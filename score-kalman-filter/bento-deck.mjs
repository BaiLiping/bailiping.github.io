// The deck and study notes share the same worked examples and source links.
import {applyDeckExtensions} from '../assets/deck-extensions.mjs';
import {labs} from './live/labs.mjs';

const C = {bg:'#F7F5EF', paper:'#FFFEFB', ink:'#203129', muted:'#66756E', line:'#D8DED7',
  green:'#2F6B4F', soft:'#E7F0EA', rust:'#A94F2A', warm:'#F5E8DF', blue:'#496E87', cool:'#E7EEF3'};
const sans='Inter, system-ui, sans-serif', serif="Georgia, 'Times New Roman', serif", mono='SFMono-Regular, Consolas, monospace';
const R=String.raw;
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const M=s=>`<span class="math-tex math-display">\\[${esc(s)}\\]</span>`;
const I=s=>`<span class="math-tex math-inline">\\(${esc(s)}\\)</span>`;
const P=s=>`<p>${s}</p>`;
export const PAPER='https://arxiv.org/html/2605.16644v2';
const COMPANION='https://arxiv.org/src/2605.16644v2/anc/score-kalman-filter-companion.zip';
const cite=(label,anchor='')=>({label,url:PAPER+(anchor?'#'+anchor:'')});
const link=(label,url)=>({label,url});
const slides=[];
export const inlineLiveMap=[];
const page=i=>String(i+1).padStart(2,'0');
const bounds={x:72,y:180,width:1136,height:475};
const small={fontFamily:mono,fontSize:10,color:C.muted};
function text(id,x,y,w,h,html,o={}) {
  return {id,type:'text',x,y,w,h,rotation:0,opacity:1,html,fontFamily:sans,fontSize:21,fontWeight:400,
    color:C.ink,align:'left',valign:'top',lineHeight:1.35,...o};
}
function box(id,x,y,w,h,fill=C.paper) {
  return {id,type:'shape',shape:'rect',x,y,w,h,fill,stroke:C.line,strokeWidth:1,radius:14,rotation:0,opacity:1};
}
function panel(id,x,y,w,h,label,html,{fill=C.soft,size=21}={}) {
  return [box(id+'-box',x,y,w,h,fill),
    text(id+'-label',x+22,y+17,w-44,22,label,{fontFamily:mono,fontSize:12,fontWeight:700,color:fill===C.warm?C.rust:C.green}),
    text(id+'-body',x+22,y+51,w-44,h-65,html,{fontSize:size})];
}
function add(id,section,title,subtitle,elements,notes,sources=[cite('Iwasaki et al. · 2026')]){
  slides.push({id,background:C.bg,transition:'none',lessonTitle:title,lessonSubtitle:subtitle,
    notes:notes+'\n\nSources:\n'+sources.map(s=>s.label+' — '+s.url).join('\n'),elements:[
      text('section',72,35,1110,23,section.toUpperCase(),{fontSize:11,fontFamily:mono,color:C.rust,fontWeight:800,letterSpacing:1.3}),
      text('heading',72,70,1136,58,title,{fontFamily:serif,fontSize:38,fontWeight:700,lineHeight:1.12}),
      text('subtitle',72,129,1136,44,subtitle,{fontSize:16,color:C.muted}),
      ...elements,
      {...box('chrome-rule',72,669,1136,1,C.line),radius:0},
      text('chrome-home',72,684,278,20,'BAI LIPING · ESTIMATION NOTES',{...small,link:'https://bailiping.com/'}),
      text('chrome-source',350,684,440,20,sources[0].label,{...small,align:'center',link:sources[0].url}),
      text('read',805,684,110,20,'READ NOTES',{...small,color:C.green,link:'https://bailiping.com/score-kalman-filter/study.html#'+id,align:'right'}),
      text('contents',1050,684,158,20,'CONTENTS ↗',{...small,color:C.green,link:'contents',align:'right'})
    ]});
}
const examples = {
  'polynomial-belief':'Count sign changes. At each door the score changes from positive to negative. At the middle it changes from negative to positive.',
  'quartic-matrix':'Compare two errors. The residual checks the fitted equations. The RMS score error checks the slopes against the known curve.',
  'closure-problem':'For symmetric doors, both the first and third moments vanish. The center stays put even while probability moves on either side.',
  'stein-identity':'Try a zero-mean Gaussian with variance two. Its score is half as steep. The same calculation gives a fourth moment of twelve.',
  'quartic-closure':'The eighth moment enters the rate of change of the sixth. This is how two extra numbers let a finite prediction move forward.',
  'notation':'For a state with position and velocity, the mixed second moment averages their product. Subtract the product of their means to get covariance.',
  'moment-budget':'For quadratic drift and constant diffusion, the rate of change of each moment needs at most one extra degree. The tracking lab keeps four and asks for five.',
  'gaussian-case':'For the earlier scalar example, the new precision is 2.5 and the new information vector is 2.65. Dividing gives a mean of 1.06.',
  'relation-mem':'When the moments come from the chosen density family, both fits can recover the same curve. Outside the family they can disagree.',
  'moment-prediction':'Apply the generator to position itself. Its second derivative vanishes, so the rate of change of the mean is the expected drift.',
  'score-objective':'The coefficients enter the score linearly. Squaring the score gives a quadratic objective whose derivative is linear in those coefficients.',
  'score-system':'To see a single entry built by hand, multiply two feature derivatives. The next slide does this for the second row and third column.',
  'recovery-theorem':'In the two-door fit, the quartic family produced the data. A quadratic fit also solves its equations but loses the valley.',
  'multivariate-closure':'If only a few untracked terms occur in the dynamics, solving for those terms alone can reduce the size of the closure problem.',
  'prediction-evidence':'Check what the figure measures. Reconstructing a single snapshot tests shape. Tracking accuracy also depends on the later updates.',
  'reading-checks':'For a reproducible comparison, record the number of likelihood additions alongside the energy order, closure strategy and initial moments.'
};
function pair(id,section,title,subtitle,l,L,r,U,notes,sources,size=[21,21]){
  const example=examples[id],h=example?348:450;
  add(id,section,title,subtitle,[
    ...panel('left',72,188,550,h,l,L,{size:size[0]}),
    ...panel('right',646,188,562,h,r,U,{fill:C.paper,size:size[1]}),
    ...(example?[box('example-box',72,553,1136,88,C.cool),
      text('example',94,571,1092,56,example,{fontSize:18,valign:'middle'})]:[])
  ],notes,sources);
}
function experiment(key,sources,oldId) {
  const {intro,title,prompt,method}=labs[key];
  const id=oldId||intro+'-live';
  const source='./live/?lab='+key;
  const slideIndex=slides.length;
  add(id,slides.at(-1).elements[0].html,title,prompt,[
    {id:'fallback',type:'image',x:72,y:180,w:1136,h:475,fit:'contain',rotation:0,opacity:1,
      src:'./fallback/'+key+'.png',alt:title+' '+prompt},
    {...box('live-demo-mount',72,180,1136,475,'transparent'),opacity:0}
  ],method,sources);
  inlineLiveMap.push({slide:id,introSlide:intro,slideIndex,inline:true,layout:'region',bounds,
    src:source+'&embed=region',source,title,sandbox:'allow-scripts',
    hideSource:true,readyMessage:true,unloadWhenHidden:true});
}
function nativeTable(id,columns,heads,rows,h=304,fontSize=18) {
  return {id,type:'table',x:72,y:193,w:1136,h,rotation:0,opacity:1,header:true,
    columns:columns.map(w=>({w})),
    rows:[heads,...rows].map(row=>({cells:row.map(value=>({html:esc(value)}))})),
    style:{headerBg:C.green,headerColor:'#FFFFFF',zebra:C.soft,borderColor:C.line,
      borderWidth:1,cellPadX:15,cellPadY:10,fontSize,color:C.ink,fontFamily:sans,radius:12}};
}

// Cover and contents are populated from the final list, including the appendix.
add('overview','Score Kalman filter / a field guide','The Score Kalman Filter.',
  'Kaito Iwasaki, Anthony Bloch, Taeyoung Lee and Maani Ghaffari · Revised 5 December 2026',[],
  'Start with one uncertain position on a line. Each experiment asks a question about a picture, then connects the answer to an operation in the filter. The derivations and evidence follow the main walkthrough.',
  [cite('Iwasaki et al. · arXiv:2605.16644v2')]);
add('contents','Contents','Choose a question.',
  'Follow the experiments in order, or go straight to the derivations and results.',[],
  'Select a topic to go to its explanation. Advance once from any experiment introduction to use the controls. The reading notes also work on small screens.');

// A worked problem occupies the left side. The right explains a single operation.
function worked(key,section,sub,figure,alt,label,copy,takeaway,notes,ref,liveId){
  const lesson=labs[key];
  add(lesson.intro,section,lesson.title,sub,[
    box('diagram-box',72,184,610,337),
    {id:'diagram',type:'image',src:'./figures/'+figure+'.svg',alt,fit:'contain',x:82,y:203,w:590,h:295,rotation:0,opacity:1},
    ...panel('right',700,184,508,337,label,copy,{size:20}),
    ...panel('watch',72,538,1136,108,'TRY IT NEXT',takeaway,{size:18,fill:C.paper})
  ],notes,ref);
  experiment(key,ref,liveId);
}
function three(id,section,title,sub,items,emphasis,body,notes,ref){
  add(id,section,title,sub,[
    ...items.flatMap(([label,html],i)=>panel('concept-'+i,72+384*i,185,368,290,label,html,{size:20,fill:[C.soft,C.paper,C.cool][i]})),
    ...panel('takeaway',72,493,1136,150,emphasis,body,{size:20,fill:C.paper})
  ],notes,ref);
}

worked('shape','01 · Two doors',
  'A camera pointed at the mean can miss both likely locations.',
  'doors','Two peaks flank the mean. A Gaussian with the same variance peaks between them.',
  'EQUAL MEAN AND VARIANCE',
  P('Two peaks mark the doors. Their mean lies halfway between them, at zero.')+
  P('A Gaussian with the same mean and variance puts its single peak <b>between</b> the doors.')+
  P('The shaded strip contains <b>10.3%</b> of the green distribution and <b>25.3%</b> of the Gaussian.'),
  'Change the shape of the green curve. Each time, the blue Gaussian matches its new mean and variance.',
  'Imagine choosing where to point a narrow camera. The posterior mean minimizes average squared position error, yet a small window around the mean can miss both doors. A probability density describes how probability is distributed across the line. An area under the curve gives the probability of an interval. This example motivates keeping information about shape even if the final reported estimate is the mean.',
  [cite('Section 1 · Motivation','S1')]);

worked('probe','01 · The score',
  'Follow the slope of the log density at a candidate position.',
  'slope','The tangent rises at a probe on the slope leading to the right door.',
  'DIVIDE THE SLOPE BY THE HEIGHT',
  M(R`s(x)=\frac{d}{dx}\log p(x)=\frac{p'(x)}{p(x)}`)+
  P('Where the density is positive, a positive score points uphill to the right. A negative score points left.')+
  P('At the dot, the slope is about 0.281 and the height is 0.210. Their ratio is <b>+1.34</b>.'),
  'Compare the peak and the valley. Both have a score of zero. Look at how the sign changes on either side.',
  'Take a derivative with respect to the candidate position, holding the data fixed. The score measures relative change in density per unit distance. The orange tangent is the derivative of density. The blue score in the next experiment divides that derivative by density. This local direction is unrelated to the velocity of the person.',
  [cite('Section 2.3 · Spatial score','S2.SS3')],'probe-live');

three('bayes-score','02 · One reading','Bayes’ rule becomes addition.',
  'Differentiate with respect to position while holding the reading fixed.',
  [
    ['1 · MULTIPLY',P('Start with a prior belief. Weight every position by how well it explains the reading.')+M(R`p^+(x)=\frac{p^-(x)\,p(z\mid x)}{p(z)}`)],
    ['2 · TAKE LOGS',P('The product becomes a sum. The evidence stays constant as position varies.')+M(R`\log p^+=\log p^-+\log p(z\mid x)`)+M(R`\quad-\log p(z)`)],
    ['3 · TAKE THE SLOPE',P('The evidence drops out. Add the prior and likelihood scores at each position.')+M(R`s^+(x)=s^-(x)+s_{\rm obs}(x)`)]
  ],'WHAT THE PROBE JUST SHOWED',
  'Scaling the whole curve changes its height and slope by the same factor. Their ratio stays fixed, so the score update needs no normalizing constant.',
  'The minus sign labels the belief just before a measurement and the plus sign labels it just afterward. For conditionally independent readings, add each reading’s likelihood score once. This equation is exact when the log densities are differentiable where evaluated. How closely a polynomial represents the score is a separate question.',
  [cite('Equation 13 · Bayes in score form','S5.E13')]);

worked('balance','02 · The familiar Kalman case',
  'Start with one Gaussian peak at 0.50. A sensor reads 1.20. Which value should get more weight?',
  'balance','Prior and measurement scores sum to a line that crosses zero at 1.06.',
  'PRECISION SETS THE SLOPE',
  P('The prior variance is 2. The sensor variance is 0.5. The sensor score is four times as steep.')+
  M(R`s^+(x)=\frac{0.5-x}{2}+\frac{1.2-x}{0.5}`)+
  P('At <b>1.06</b>, the prior contributes −0.28 and the sensor contributes +0.28. This is the new Gaussian mean and peak.'),
  'Increase the noise variance. A flatter observation score gives the reading less influence. The blue peak moves back toward 0.50.',
  'For a Gaussian density, the score is a straight line. Its unique zero gives the mean. Its negative slope gives precision, the reciprocal of variance. The new precision is 2.5, so the new variance is 0.4. The ordinary Kalman gain here is 0.8. Starting at 0.50 and moving 80 percent of the way to 1.20 also gives 1.06. The same zero-crossing rule would be ambiguous with several peaks.',
  [cite('Appendix D · Information-form Kalman filter','A4')],'balance-live');

three('state-and-input','03 · Inside the filter','One belief, two ways to work with it.',
  'Predict with moments. Update with scores. Recover moments for the next scan.',
  [
    ['MOMENTS · PREDICT',P('A moment is an average of a power of position.')+M(R`m_k=\mathbb E[X^k]`)+P('The first gives the mean. Higher powers help distinguish shapes.')],
    ['SCORE · UPDATE',P('The score gives the relative slope at every position.')+M(R`s(x)=\nabla_x\log p(x)`)+P('The gradient of the log likelihood adds to this curve.')],
    ['MOMENTS · CONTINUE',P('Estimate the moments from the updated score. Report the mean and save the list for prediction.')+M(R`\hat x=m_1^+`)]
  ],'WHAT GETS SAVED',
  'For the two doors, the fourth moment is 3.58. The matched Gaussian gives 7.14. Their first two moments agree, but this extra number tells them apart.',
  'The sensor returns a noisy reading. It does not hand you the moments or the score. You start from a prior, for example a Gaussian with a specified mean and variance. The motion model moves those moments forward. Score matching converts moments to coefficients. Stein equations use those coefficients in the opposite direction. A finite list can lose information at either conversion.',
  [cite('Algorithm 1 · One observation per update','alg1')]);

pair('polynomial-belief','03 · The shape behind the score','A Gaussian score crosses zero once.',
  'To describe the two doors, we need a curve with room for two peaks and a valley.',
  'ONE PEAK · QUADRATIC ENERGY',
  P('Write the density as an exponential of a negative energy. Low energy means high density.')+
  M(R`p(x)=\frac{e^{-V(x)}}{Z},\qquad s(x)=-V'(x)`)+
  P('A quadratic energy gives a straight score.')+
  M(R`V(x)=\frac{(x-\mu)^2}{2P}\quad\Rightarrow\quad s(x)=\frac{\mu-x}{P}`),
  'TWO DOORS · QUARTIC ENERGY',
  P('The green curve has a quartic energy. Its score is cubic.')+
  M(R`V(x)=0.35x^4-1.30x^2`)+M(R`s(x)=2.60x-1.40x^3`)+
  P('The two outer zeros are peaks near −1.36 and +1.36. The middle zero is a valley.'),
  'The order r refers to the highest power in the energy. Differentiating lowers the degree by one. Adding a constant to the energy rescales the unnormalized density, so the score cannot identify that constant. The quartic coefficient is positive, which keeps both tails integrable in this example. Higher order allows additional peaks without requiring them.',
  [cite('Equation 6 · Polynomial energy','S2.E6')]);

pair('quartic-matrix','03 · Score matching',labs.score.title,
  'Fit the green curve using its first six raw moments plus unit mass.',
  'WHAT GOES IN',
  P('For the two doors, the stored raw moments begin with unit mass, zero mean and a second moment of 1.54.')+
  M(R`(m_0,\ldots,m_6)\approx`)+M(R`(1,0,1.54,0,3.58,0,9.95)`)+
  P('The highest product in the fit is a cubic times a cubic. Its average uses the sixth moment.'),
  'WHAT COMES OUT',
  P('Each entry of a small linear system uses an average from that list. Solve for the four energy coefficients.')+
  M(R`A(m)\lambda=b(m)`)+M(R`\lambda\approx(0,-1.30,0,0.35)^\top`)+
  P('The quadratic fit uses moments only through degree two. It misses the valley between the doors.'),
  'This is a fit of a function across all possible positions. The unknowns are coefficients, not the target location. The experiment computes the input averages from a known density so that we can check the answer. A running filter supplies the averages by prediction. The unrounded numbers are used in the solve. The full matrix is in the derivation section. Root mean square (RMS) score error averages the squared score difference under the reference density and takes its square root. It is available here because the reference is known.',
  [cite('Equations 8–9 · Score matching','S3.E8')]);
experiment('score',[cite('Proposition 1 · The score fit','S3')],'score-live');

pair('closure-problem','04 · Prediction','Why is the mean alone insufficient?',
  'Nonlinear dynamics can make the next mean depend on the current third moment.',
  'A NONLINEAR MOTION RULE',
  M(R`\dot x=x-x^3`)+
  P('Average the velocity over the uncertain position. The rate of change of the mean depends on the third moment.')+
  M(R`\dot m_1=\mathbb E[X-X^3]=m_1-m_3`)+
  P('Two beliefs with the same mean can have different average velocities.'),
  'THE LIST KEEPS GROWING',
  M(R`\dot m_k=k(m_k-m_{k+2})`)+
  P('To predict the third moment, we need the fifth. Even a list ending at six has two gaps.')+
  M(R`\dot m_5=5(m_5-m_7)`)+M(R`\dot m_6=6(m_6-m_8)`)+
  P('Supplying the missing values is called <b>moment closure</b>.'),
  'This one-dimensional example is deterministic to isolate the closure problem. Apply the chain rule to a power of position and take its expectation. Additive diffusion contributes a lower-degree term, so it leaves the two missing orders unchanged. The generator in the derivation section handles stochastic motion.',
  [cite('Equations 2–5 · Moment dynamics','S2.E2')]);

pair('stein-identity','04 · A bridge between descriptions','Stein’s identity connects the score to moments.',
  'With a known score, use one moment to calculate another.',
  'THE RULE',
  P('Choose a test function. If the boundary term vanishes, the average of its derivative cancels a score-weighted average.')+
  M(R`\mathbb E[f'(X)+f(X)s(X)]=0`)+
  P('For a standard Gaussian the score is '+I(R`-x`)+'. Choose '+I(R`f(x)=x`)+'.')+
  M(R`1-\mathbb E[X^2]=0`),
  'ONE MORE POWER',
  P('Now choose '+I(R`f(x)=x^3`)+'. The same rule supplies the fourth moment from the second.')+
  M(R`3\mathbb E[X^2]-\mathbb E[X^4]=0`)+M(R`m_4=3m_2=3`)+
  P('We used the assumed score shape. A different density with the same variance can have a different fourth moment.'),
  'The identity comes from integrating the derivative of the product of the test function and density. The integral is zero when that product vanishes at both tails. With the moments known, suitable tests determine the fitted score. With the score known, the very same identity becomes equations for moments.',
  [cite('Equation 12 · Stein’s identity','S4.E12')]);

pair('quartic-closure','04 · Fill the two gaps',labs.closure.title,
  'Return to the two doors. The fitted score gives a rule for extending the moment list.',
  'SUBSTITUTE THE CUBIC SCORE',
  M(R`s(x)=2.6x-1.4x^3`)+
  P('Choose '+I(R`f(x)=x^5`)+'. The highest product now contains the missing eighth power.')+
  M(R`5m_4+2.6m_6-1.4m_8=0`)+
  P('Everything except the eighth moment is already known.'),
  'CHECK ONE NUMBER',
  M(R`m_8=\frac{5m_4+2.6m_6}{1.4}\approx31.27`)+
  P('The seventh moment is zero by symmetry. A tilt toward one door breaks that symmetry.')+
  P('<b>Try it next.</b> Recover both moments, then change the tilt. The orange reference points come from integration.'),
  'For a tilted quartic, the score gains a constant term. The fourth and fifth power tests give the missing seventh and eighth moments. If the fitted family matches the density these equations can be exact. With a fitted polynomial that only approximates the true score, the missing moments are estimates.',
  [cite('Section 4.2 · Moment closure','S4.SS2')]);
experiment('closure',[cite('Equation 12 · Higher moments','S4.E12')],'closure-live');

worked('update','05 · Measurement update',
  'The sensor reads 1.10. A position near the right door explains that reading better.',
  'doors-update','A symmetric prior and an updated density with most of its mass on the right.',
  'ADD ONE SENSOR SCORE',
  P('A Gaussian sensor adds a straight line to the old cubic score.')+
  M(R`s^+(x)=s^-(x)+\frac{z-x}{R}`)+
  P('With noise variance 0.70, the probability of being on the right goes from <b>50% to 92.9%</b>. A noisy reading still leaves room for the other door.'),
  'Show the prior alone, then apply the observation. Each setting starts fresh and uses the reading at most once.',
  'The likelihood is proportional to the exponential of a negative squared residual. Expanding it changes the linear energy coefficient by minus the reading divided by the variance and the quadratic coefficient by half the inverse variance. The cubic and quartic coefficients are unchanged. The plot uses quadrature to display probabilities. The filter can add the scores without that numerical integration.',
  [cite('Equations 13–14 · Add the likelihood','S5.E13')],'update-live');

worked('recovery','05 · Return to moments',
  'We have the updated slope. To predict again, we need a new mean and higher moments.',
  'recover','The true Gaussian mean is 0.50. A truncated pair of equations gives −0.20.',
  'A SMALL COUNTEREXAMPLE',
  P('Start with a standard Gaussian and observe 1 with unit noise variance. The updated score is a line.')+
  M(R`s^+(x)=1-2x`)+
  P('The mean is <b>0.50</b>. One truncated choice of Stein equations gives <b>−0.20</b>, even though both equations are satisfied.'),
  'Test the omitted constant equation. The expected score must be zero. At the truncated mean the error is 1.40.',
  'The constant test gives the correct mean immediately because the expected score is zero. The directional truncation instead uses the linear and quadratic tests and drops the third moment. That leaves two equations with the wrong solution. For a general higher-order score, normalization fixes unit mass. With that score held fixed, the remaining truncated linear equations estimate the new moments. The residual checks the retained equations, not the missing terms.',
  [cite('Appendix D · Why analytic recovery matters','A4.SS5'),cite('Equation 15 · Recovery','S5.E15')],'recovery-live');

add('algorithm','06 · The complete loop',labs.track.title,
  'The lab combines recovery and recentering in step 4. The next scan starts the loop again.',
  [
    ['1 · PREDICT MOMENTS','Propagate moments with the motion model. Estimate missing moments from the previous score.'],
    ['2 · FIT THE SCORE','Use predicted moments to solve for the coefficients of the score field.'],
    ['3 · ADD THE READING','Add the likelihood score once. With no measurement, keep the predicted moments.'],
    ['4 · RECOVER MOMENTS','Hold the updated score fixed while estimating the mean, variance and higher moments.'],
    ['5 · RECENTER','Move the origin to the new mean. Shift the higher moments too, so they describe deviations from that mean.'],
    ['6 · REPEAT','Report the updated mean. Refit the score for the next prediction without adding the old reading again.']
  ].flatMap(([label,copy],i)=>panel('step-'+i,72+(i%3)*384,186+Math.floor(i/3)*235,368,217,label,copy,{size:19,fill:[C.soft,C.paper,C.cool,C.cool,C.paper,C.soft][i]})),
  'In the next lab, the first two buttons step through a real scalar calculation. Prediction integrates the first four moments with a quadratic drift and constant diffusion. A cubic energy gives a quadratic score field. The fourth stage includes recentering. Refitting occurs when the next prediction begins. The example uses all test powers from zero through three for recovery rather than the companion driver’s directional choice.',
  [cite('Algorithm 1 · One measurement update','alg1')]);
experiment('track',[cite('Algorithm 1 · Scalar teaching example','alg1')],'track-live');

three('recap','06 · Check your understanding','Three operations make the loop work.',
  'Nonlinear motion calls for higher moments. A fitted score helps estimate them and include the next reading.',
  [
    ['WHY MOMENTS?',P('The motion rule tells us how averages evolve.')+P('Nonlinear motion can ask for more averages than we stored.')],
    ['WHY SCORES?',P('Multiplying by a likelihood becomes adding its slope on the log scale.')+P('The normalization constant vanishes when we differentiate.')],
    ['WHY STEIN?',P('The score and the moments obey the same identities.')+P('These let us fill gaps in prediction and recover averages after a reading.')]
  ],'CHECK THE SIGN',
  'The score is zero halfway between two likely doors. Should you point the camera there? Check the sign on each side. If the score changes from negative to positive, you found a valley.',
  'The simplest mental model is a loop. Predict averages, fit a field of slopes, add the sensor’s contribution, recover averages. The score fit is a linear solve for the chosen basis. Finite closure and recovery are the steps to check carefully. The next section gives the algebra and the evidence behind the pictures.',
  [cite('Sections 3–6 · Filter loop','S6')]);

pair('notation','07 · Derivation','A mixed moment uses one exponent per coordinate.',
  'Start with two coordinates. A pair of exponents tells you which powers to multiply.',
  'MOMENTS IN SEVERAL DIMENSIONS',
  M(R`\alpha=(2,1),\quad x^\alpha=x_1^2x_2`)+
  M(R`m_\alpha=\mathbb E[x_1^2x_2],\qquad|\alpha|=3`)+
  P('A derivative lowers just one exponent. In the first coordinate,')+
  M(R`\partial_1x^\alpha=2x_1x_2=2x^{\alpha-e_1}.`),
  'COEFFICIENTS AND SCORES',
  P('Collect the nonconstant powers in a feature vector. The energy is a weighted sum of those features.')+
  M(R`V_\lambda=\lambda^\top\phi,\qquad s_\lambda=-J_\phi\lambda`)+
  P('Column '+I(R`\alpha`)+' of '+I(R`J_\phi`)+' is the gradient of one feature. Each coordinate has a score component.'),
  'A constant contributes zero derivative. Omitting that feature avoids a zero row in the linear system. The indices on a moment are powers. An index on the state selects a coordinate. This difference is especially helpful when reading the generator and score-matching formulas.',
  [cite('Sections 2–3 · Notation','S2')]);

pair('tracking-model','07 · Derivation','What moved the target in the last lab?',
  'The lab fits a local score field. A nonzero leading cubic term cannot define a probability density on the full real line.',
  'MOTION AND SENSOR',
  M(R`dX=(0.45-0.18X-0.2X^2)\,dt+0.22\,dW`)+
  M(R`z=X+v,\quad v\sim\mathcal N(0,0.09)`)+
  P('Start at a mean of −0.80 and variance 0.09. Each prediction lasts 0.35 time units. The initial density is Gaussian.')+
  P('A quadratic drift needs a fifth moment to predict the fourth.'),
  'WHAT THE BROWSER SOLVES',
  P('Fit cubic energy coefficients to four moments. Hold them fixed in centered coordinates over 24 Runge–Kutta substeps.')+
  P('Recover with powers zero through three, omitting products above degree four.')+
  P('At scan 4 the reading of 0.43 moves the mean from −0.098 to +0.082 and reduces variance from 0.0476 to 0.0297.'),
  'This is an original teaching example. Its moment ODE evolves the mean plus centered variance, third and fourth moments. Closure solves two scalar Stein rows in least squares for the missing fifth moment. Recovery includes the constant test, unlike the directional row set in the reference code. The result is a field approximation. It does not imply a globally normalizable cubic density.',
  [cite('Algorithm 1 · Teaching adaptation','alg1'),cite('Appendix B.5 · Stein rows','A2.SS5')]);

pair('gaussian-case','07 · recover the familiar Kalman update','A quadratic energy is the information form.','Assume a Gaussian prior, linear measurement, independent Gaussian noise and positive-definite covariances.',
 'GAUSSIAN NATURAL PARAMETERS',M(R`V(x)=\tfrac12x^\top Jx-h^\top x`)+M(R`J=P^{-1},\qquad h=P^{-1}\mu`)+M(R`s(x)=h-Jx`)+P('Here h is the information vector. The paper uses the same letter elsewhere for diffusion.'),
 'LINEAR MEASUREMENT',M(R`z=Hx+v,\quad v\sim\mathcal N(0,R)`)+M(R`J^+=J^-+H^\top R^{-1}H`)+M(R`h^+=h^-+H^\top R^{-1}z`)+M(R`P^+=(J^+)^{-1},\qquad\mu^+=P^+h^+`),
 'Appendix D maps the quadratic polynomial coefficients to the information matrix and vector. The coordinate-free quadratic expression avoids off-diagonal monomial factor-of-two mistakes. Under linear dynamics, Gaussian initialization and Gaussian process and measurement noise, the moment hierarchy closes at order two and the prediction covariance satisfies the usual Riccati equation. Merely choosing r=2 in a nonlinear or non-Gaussian problem does not make a Gaussian approximation exact.',[cite('Appendix D · linear Gaussian specialization','A4')]);

pair('relation-mem','07 · motivation','What changes from maximum entropy?','Two methods fit the same polynomial family by matching different quantities.',
 'MAXIMUM-ENTROPY MOMENT FIT',M(R`p_\lambda(x)=Z(\lambda)^{-1}e^{-\lambda^\top\phi(x)}`)+P('Fit coefficients so the represented density matches a set of moments.')+P('Evaluating the partition function and its derivatives can require expensive integration.'),
 'SCORE MATCHING',M(R`s_\lambda(x)=\nabla_x\log p_\lambda(x)`)+P('Fit the spatial derivative of the log density.')+P('For polynomial features, its objective becomes quadratic in the coefficients. Moments provide every matrix entry.'),
 'This is the direct conceptual continuation of the existing MEM-KF lesson. Maximum entropy and score matching use different objectives. They recover the same member when the supplied moments come from a density inside the assumed exponential family and the theorem’s regularity conditions hold. For a density outside that family, or approximate moments, the fitted parameters generally differ. Avoid describing SKF as a faster exact implementation of every MaxEnt fit.',[cite('Sections 2–3','S2'),link('Existing MEM-KF deck','https://bailiping.com/mem-kf/')]);

pair('moment-prediction','07 · prediction','How do moments evolve in time?','Apply the generator to a monomial. Its expected value gives the rate of change of that moment.',
 'GENERATOR · EQ. (2)',M(R`dx=X(x)\,dt+h(x)\,dW`)+M(R`H(x)=\tfrac12 h(x)h(x)^\top`)+M(R`\mathcal A f=\nabla f\cdot X+\operatorname{Tr}(H\nabla^2f)`)+P('Drift moves the state. Diffusion spreads its uncertainty.'),
 'DYNKIN’S FORMULA · EQS. (3)–(4)',M(R`\frac{d}{dt}\mathbb E[f(x_t)]=\mathbb E[\mathcal A f(x_t)]`)+M(R`\dot m_\alpha=\mathbb E[\mathcal A x^\alpha]`)+P('Apply the generator to each monomial, then replace monomials by their expectations.'),
 'The exact generator identity is a continuous-time result under the required smoothness and integrability conditions. A finite implementation additionally chooses a moment budget, a closure for omitted moments and an ODE time integrator. Linear algebra in the density fit does not remove numerical ODE integration. For polynomial drift and diffusion, the right-hand side is a linear combination of moments, although it can involve moments of higher degree than those being propagated.',[cite('Eqs. (1)–(4)','S2.E2')]);

pair('moment-budget','07 · degree accounting','How many moments must we carry?','A quartic energy gives a cubic score. Squaring that score needs moments through degree six.',
 'SCORE FIT BUDGET',M(R`K=2r-2`)+M(R`\begin{array}{c|rrrr} r&2&3&4&6\\ \hline K&2&4&6&10\end{array}`)+P('This is the degree needed by the score-matching equations. It includes the even and odd powers.'),
 'EXTRA DEGREES FOR PREDICTION',M(R`\bar d=\max(d_X-1,\,2d_h-2)`)+M(R`\dot m^{(\le K)}\ \text{uses}\ m^{(\le K+\bar d)}`)+P('If the hierarchy increases degree, its missing moments require closure.')+P('Check the rank of the closure system separately.'),
 'Eq. (5) gives the excess degree. dX is the maximum drift degree and dh is the maximum degree of entries of h. The diffusion tensor hhᵀ/2 can have degree 2dh. K=2r−2 is sufficient to assemble A, while b uses degree at most r−2. Degree r may identify a member of the family abstractly, but this particular quadratic fitting method requires more moments. The table is degree accounting only. In particular, an unrestricted nonzero cubic energy is not globally normalizable on Rn, as discussed later.',[cite('Eq. (5)','S2.E5'),cite('Proposition 1 and Remark 3','S3')]);

pair('score-objective','07 · fitting the score','Why does fitting take one linear solve?','Integration by parts removes the unknown score. A model linear in its coefficients gives a quadratic objective.',
 'HYVÄRINEN OBJECTIVE · EQ. (7)',M(R`J_{\rm SM}=\mathbb E[\nabla\cdot s_\lambda+\tfrac12\|s_\lambda\|^2]+C`)+P('The expectation is under the distribution whose moments are supplied.')+P('Boundary terms must vanish for the identity to hold.'),
 'SUBSTITUTE THE POLYNOMIAL SCORE',M(R`J_{\rm SM}(\lambda)=\tfrac12\lambda^\top A\lambda-b^\top\lambda+C`)+M(R`A=\mathbb E[J_\phi^\top J_\phi],\qquad b=\mathbb E[\Delta\phi]`)+M(R`\nabla_\lambda J_{\rm SM}=A\lambda-b`),
 'The Fisher-divergence formulation contains the unknown true score. Integration by parts rewrites it as an expectation of the model-score divergence and squared norm plus a parameter-independent constant. Since s=−Jφλ, the squared term produces λᵀAλ/2 and the divergence produces −bᵀλ. For polynomial features, every expectation is a moment lookup. The fit has a unique unconstrained minimizer if A is positive definite on the nonconstant features.',[cite('Eq. (7)','S2.E7'),cite('Section 3','S3')],[21,21]);

pair('score-system','07 · the central linear solve','Assemble A and b directly from moments.','No partition function appears in Eqs. (8)–(9).',
 'MATRIX AND RIGHT-HAND SIDE · EQ. (8)',M(R`A_{\alpha\beta}=\sum_i\alpha_i\beta_i\,m_{\alpha+\beta-2e_i}`)+M(R`b_\alpha=\sum_i\alpha_i(\alpha_i-1)m_{\alpha-2e_i}`)+P('Omit the constant feature. Terms with zero derivative factors contribute zero.'),
 'SOLVE · EQ. (9)',M(R`\boxed{A(m)\lambda=b(m)}`)+P('<b>1.</b> Index the nonconstant monomials.<br><br><b>2.</b> Fill A and b by moment lookup.<br><br><b>3.</b> Solve and inspect conditioning.')+P('A unique coefficient vector requires a nonsingular matrix.'),
 'e_i is the multi-index with one in coordinate i and zeros elsewhere. The paper writes λ=A−1b to express the mathematical solution. A numerical implementation should use a stable factorization and explicitly diagnose rank and conditioning. The covariance-like Gram matrix need not be well-conditioned merely because it is positive definite in exact arithmetic. Approximate input moments can perturb it. Solving this system fits the score parameters, not the unknown physical state directly.',[cite('Eqs. (8)–(9)','S3.E8')],[21,22]);

add('matrix-detail','07 · Derivation','Where does a matrix entry come from?',
  'Multiply two feature derivatives and take their expectation. Row two and column three use the third moment.',
  [
    ...panel('matrix',72,188,690,450,'FOUR NONCONSTANT FEATURES',
      M(R`\phi(x)=(x,x^2,x^3,x^4)^\top`)+
      M(R`A=\begin{bmatrix}1&2m_1&3m_2&4m_3\\2m_1&4m_2&6m_3&8m_4\\3m_2&6m_3&9m_4&12m_5\\4m_3&8m_4&12m_5&16m_6\end{bmatrix}`)+
      M(R`b=\begin{bmatrix}0&2&6m_1&12m_2\end{bmatrix}^{\!\top}`),{size:24}),
    ...panel('entry',782,188,426,450,'ROW TWO · COLUMN THREE',
      M(R`(x^2)'(x^3)'=2x\cdot3x^2=6x^3`)+
      P('Its average is '+I(R`6m_3`)+'. For the symmetric doors this entry vanishes. Tilting the curve changes it.')+
      P('The right side averages second derivatives.')+
      M(R`b_4=\mathbb E[(X^4)'']=12m_2.`),{fill:C.paper})
  ],
  'This is Equation 8 written out for one coordinate. The squared derivative of the last feature produces the highest entry, sixteen times the sixth moment. The standalone score-fit lab includes the numerical matrix underneath the graph.',
  [cite('Equations 8–9 · Scalar matrix','S3.E8')]);

pair('stein-detail','07 · Derivation','How does the identity run in reverse?',
  'The same equation asks for different unknowns before and after the sensor reading.',
  'PREDICTION · ONLY THE TAIL IS MISSING',
  M(R`\sum_{j=1}^4j\lambda_jm_{\beta+j-1}=\beta m_{\beta-1}`)+
  P('Set '+I(R`\beta=4`)+' to obtain the seventh moment. Then set '+I(R`\beta=5`)+' for the eighth.')+
  M(R`m_7=\frac{4m_3-\lambda_1m_4-2\lambda_2m_5-3\lambda_3m_6}{4\lambda_4}`),
  'RECOVERY · THE WHOLE LIST CHANGES',
  M(R`\sum_\alpha\lambda_\alpha^+\alpha_i m^+_{\alpha+\beta-e_i}=\beta_i m^+_{\beta-e_i}`)+
  P('Fix the posterior coefficients and unit mass. All the other moments are now unknown.')+
  P('With two coordinates and order four, 12 exact directional equations constrain 27 unknowns. Extra truncated equations can introduce bias.'),
  'The first formula follows from applying the scalar Stein relation to powers. Terms with zero derivatives vanish. In several dimensions each derivative gives a separate row. The count of twelve uses the directional tests in Section 5.2. Additional rows can include tests with zero derivative in the selected coordinate.',
  [cite('Equations 12 and 15 · Stein systems','S5.E15')]);

pair('likelihood-detail','07 · Derivation','When does the measurement fit exactly?',
  'With constant Gaussian noise, the energy increases by the squared residual divided by twice the noise variance.',
  'ONE POSITION READING',
  M(R`-\log p(z\mid x)=\frac{(z-x)^2}{2R}+C`)+
  M(R`\lambda_1^+=\lambda_1^--\frac{z}{R},\qquad\lambda_2^+=\lambda_2^-+\frac{1}{2R}`)+
  P('One linear reading changes only the first two nonconstant coefficients. Apply it once.'),
  'A POLYNOMIAL SENSOR',
  M(R`\nabla_x\log p(z\mid x)=J_g^\top R^{-1}(z-g(x))`)+
  P('A degree '+I(R`d_g`)+' measurement has a squared residual of degree at most '+I(R`2d_g`)+'. It fits whenever')+
  M(R`2d_g\le r.`)+
  P('For a squared position reading, choose at least order four.'),
  'The observation noise must be defined in the measured quantity. Squaring a noisy range reading changes the noise law. For an observation that does not fit the basis, use a larger basis or state the projection approximation explicitly.',
  [cite('Section 5.1 · Measurement model','S5.SS1')]);

pair('recovery-theorem','07 · what the theorem guarantees','When does the fit recover the true score?','The theorem assumes exact moments from the chosen family and a nonsingular score matrix.',
 'CORRECT RECOVERY · EQ. (11)',P('Take moments from a density '+I(R`p_{\lambda_{\rm true}}`)+ ' inside the chosen family, with the required regularity.')+M(R`A(m)\lambda=b(m)\quad\Longrightarrow\quad\lambda=\lambda_{\rm true}`)+P('The associated MaxEnt solution is then the same density.'),
 'OUTSIDE THE MODEL',P('Moment propagation and closure introduce approximation.')+P('Outside the family, score matching and maximum entropy can disagree.')+M(R`\frac{\|\delta\lambda\|}{\|\lambda\|}=O\!\left(\kappa(A)\frac{\|\delta m\|}{\|m\|}\right)`)+P('This local sensitivity estimate shows how poor conditioning can amplify small moment errors.'),
 'Theorem 1 assumes a true member of the polynomial exponential family in the interior of the natural parameter domain. Under the zero-constant convention and positive definiteness of A, the solution recovers its nonconstant coefficients. The perturbation expression is a local sensitivity statement, not an unconditional stability bound for a recursive filter. Inaccurate moments can yield a fitted score whose energy is not integrable. Appendix B.2 Remark 5 explicitly separates existence of an unconstrained score fit from existence of its normalized density.',[cite('Eqs. (10)–(11), Theorem 1','S3.SS1')],[21,21]);

pair('multivariate-closure','07 · closure in several dimensions','A layer of moments becomes a linear system.','The needed degrees and the matrix rank determine the work.',
 'COLLECT THE UNKNOWN MOMENTS',M(R`\Lambda_1(\lambda)\,m^{(K+1)}=c_1(\lambda,m^{(\le K)})`)+P('If several degrees are missing, solve them one degree at a time.')+P('Overdetermined systems can require least squares. Rank and consistency are separate checks.'),
 'REUSE AND ACTIVE CLOSURE',P('Hold λ fixed across a prediction window and reuse the factorization.')+P('Update the right-hand side at ODE substeps.')+P('For structured dynamics, close only higher moments actually requested by the generator.')+P('The paper uses this active closure for 12 to 20 coordinates.'),
 'The paper’s general counting analysis does not guarantee a universally unique closure. A full-basis degree-three construction becomes underdetermined at n=16, while the degree-four crossover occurs between n=35 and n=36. Structured active closure is a distinct construction that avoids requesting every possible high-degree moment. Its least-squares residual may be nonzero. Factorization caching saves repeated decomposition because Λ depends on fixed λ during a window, while c changes with m.',[cite('Section 4.2 and Remark 2','S4.SS2'),cite('Appendix B.5','A2.SS5')],[21,22]);

add('curved-density','08 · a reported density reconstruction','Which orders capture the bend in the density?','Compare the Monte Carlo position marginal with reconstructions of orders two, four, six and eight.',[
 box('figure-bg',72,193,1136,292,C.paper),
 {id:'paper-figure',type:'image',x:89,y:210,w:1102,h:253,src:'./figures/se2-density-paper.png',fit:'contain',rotation:0,opacity:1,alt:'Paper Figure 1. Monte Carlo curved position marginal and reconstructions at polynomial orders two, four, six and eight.'},
 ...panel('figure-note',72,508,1136,133,'HOW TO READ THE PANELS','The quadratic fit gives elliptical contours. Higher orders follow the bend in this example. The comparison tests reconstruction from predicted moments.',{size:22})
],'Reproduced without modification from Figure 1 of Iwasaki, Bloch, Lee and Ghaffari, The Score Kalman Filter, arXiv:2605.16644v1, under CC BY 4.0. The source image compares a Monte Carlo 2D position marginal to score-matching reconstructions for r=2,4,6,8. The displayed parameter counts include the constant feature. The visual demonstrates richer representational shape at higher polynomial order. It does not establish posterior filtering accuracy in a growing mapping state.',[link('Figure 1 · Iwasaki et al. · v1 · CC BY 4.0','https://arxiv.org/html/2605.16644v1#S7.F1'),link('CC BY 4.0','https://creativecommons.org/licenses/by/4.0/')]);

pair('prediction-evidence','08 · evidence','Prediction and filtering are separate tests.','The pose and predator–prey examples test prediction. The oscillators also test repeated sensor updates.',
 'PREDICTION AND RECONSTRUCTION',P('<b>SE(2):</b> a geometry-adapted moment basis closes for the chosen dynamics. Quartic and higher fits represent a curved position marginal.')+P('<b>Lotka–Volterra:</b> Stein closure approximates a nonlinear moment hierarchy.')+P('These tests assess moments and density reconstruction.'),
 'FULL FILTERING EXPERIMENT',P('<b>Coupled oscillators:</b> repeated prediction and measurement updates through 25 steps.')+P('The reported estimate is the posterior mean.')+P('Comparisons use 10 random seeds.')+P('The 12–20 dimensional sweep changes to active Stein closure.'),
 'Section 7.1 reports SE(2) moment prediction using a Fourier × position basis and a score reconstruction of its 2D position marginal. That is different from solving a full pose filtering problem at the same polynomial order. Section 7.2 compares nonlinear prediction moments against Monte Carlo for an additive-noise Lotka–Volterra model. Section 7.3 is the full coupled-oscillator filtering comparison. Appendix J’s SE(3) density illustration uses Monte Carlo moments, so it should not be presented as a complete SE(3) SKF demonstration.',[cite('Sections 7.1–7.3','S7'),cite('Appendix J','A10')],[22,22]);

pair('reading-checks','08 · Reading the results','Which update produced the benchmark?',
  'Version 2 distinguishes Algorithm 1 from an earlier implementation that could reuse a reading.',
  'ALGORITHM 1 · ONE READING',
  M(R`\lambda^+=\lambda^-+\lambda_{\rm lik}`)+
  P('Hold the updated coefficients fixed during recovery. In four dimensions the authors report mean RMSE <b>0.0422</b> with sample standard deviation 0.0199 over ten seeds.'),
  'CONFERENCE RUNS · OPTIONAL REUSE',
  P('The earlier code could refit and add the same likelihood again. Allowing up to three extra passes gave <b>0.0096</b> with sample standard deviation 0.0037.')+
  P('Table A1 reports 0.0103 for the historical run. Appendix E gives the matched rerun.'),
  'The authors reran the same starts and observations with two settings. At each step they took the root mean square error over state coordinates, then averaged those values over 25 steps. Finally they summarized ten seeds. The published conference table reports 0.0103 for four dimensions. The matched rerun gives a slightly different number. Reusing the likelihood changes the information given to the estimator, so an accuracy difference cannot be attributed to score fitting alone. Version 2 also explains that a leading cubic term can serve as a closure field even when it defines no density on the full real line.',
  [cite('Appendix E.3 · Matched runs','A5.SS3'),link('Authors’ Python companion',COMPANION)]);

add('reported-rmse','08 · reported filtering results','How large were the tracking errors?','Table A1 · Earlier code with optional likelihood reuse. Each SKF cell shows the mean and sample spread over ten seeds.',[
 nativeTable('results',[15,24,14,14,14,19],['State size','SKF','EKF','UKF','EnKF','PF (500k)'],[['4','0.0103 ± 0.0040','0.0676','0.0725','0.0762','0.0727'],['8','0.0181 ± 0.0112','0.0713','0.0775','0.0806','0.0747'],['12','0.0029 ± 0.0017','0.0708','0.0731','0.0768','0.0741'],['20','0.0039 ± 0.0050','0.0734','0.0752','0.0806','0.0761']]),
 ...panel('interpret',72,510,1136,131,'INTERPRETATION','The authors switched to active closure at 12 dimensions. That change limits comparisons across state sizes.',{size:22})
],'These are values reported by the authors, not measurements from the browser demonstrations. The table reproduces selected coupled-oscillator rows from Table A1. The baselines’ standard deviations are omitted in this compact comparison, as in A1, and are supplied in Table A2. The paper uses r=3 in these sweeps, centered coordinates and a change to active closure at n=12. Results establish performance on this specific synthetic benchmark and implementation. They do not establish a general accuracy ranking over all nonlinear filters or robotics tasks.',[cite('Table A1','A10.T1'),cite('Table A2','A10.T2')]);

add('reported-time','08 · reported computational cost','How long did 25 updates take?','Seconds for the full 25-step filter on one CPU, as reported in Table A1.',[
 nativeTable('times',[15,24,14,14,14,19],['State size','SKF','EKF','UKF','EnKF','PF (500k)'],[['4','1','< 0.1','< 0.1','1.2','110'],['8','14','< 0.1','0.1','2.9','291'],['12','195','0.02','0.21','4.0','385'],['20','2079','0.03','0.57','6.5','646']]),
 ...panel('time-meaning',72,510,1136,131,'SCOPE OF THE SPEED CLAIM','At 20 coordinates, SKF took about 83 seconds per scan. The 500,000-particle filter took about 26 seconds per scan.',{size:22})
],'Timings are the paper’s full-run values for 25 steps on an Intel i9-11900H CPU using NumPy/SciPy. In particular, 2079 seconds at n=20 means roughly 83 seconds per filter step if divided evenly. The table does not report real-time performance for that setting. SKF is faster than the reported 500,000-particle filter at n=10, but slower at n=20. MEM-KF is not run as a comparable nonlinear closed-hierarchy baseline in these oscillator rows, so no direct measured speedup against MEM-KF should be inferred from them.',[cite('Table A1 and its footnotes','A10.T1')]);

pair('complexity','08 · scaling','How quickly does the moment list grow?','Score matching avoids the partition integral. The number of coefficients still grows rapidly with dimension.',
 'DENSE FULL-BASIS COUNTS',M(R`M=\binom{n+r}{n},\qquad N_m=\binom{n+K}{n}`)+P('For 20 state coordinates, raising the order from three to four takes the moment count from 10,626 to 230,230.')+M(R`\begin{array}{c|rr}r&M-1&N_m\\\hline 3&1{,}770&10{,}626\\4&10{,}625&230{,}230\end{array}`),
 'COSTS TO ACCOUNT FOR',P('A dense score fit costs approximately '+I(R`O(M^3)`)+'.')+P('Stein closure and posterior recovery add their own systems.')+P('Centering, scaling, sparsity and caching can matter as much as the formula.')+P('A larger r expands both representations.'),
 'The counts are calculated from the full total-degree monomial basis. N_m includes the normalization moment m0 and counts all monomials through K. The paper’s M includes the constant term even though the fit removes it. These counts are not claims about exactly how many unknowns the active-closure benchmark solves in every stage. The dense O(M³) estimate is polynomial in n for fixed r, but r and the exponent strongly influence feasibility. Eliminating O(G^n) tensor-product quadrature does not eliminate every dimensional scaling problem.',[cite('Section 6 · complexity','S6'),cite('Appendix F · moment budget','A6')],[21,22]);

pair('numerical-limits','08 · validity and stability','A solved system can still be a poor belief.','A small residual alone cannot guarantee valid moments or stable predictions.',
 'DENSITY AND MOMENT VALIDITY',P('Check integrability before treating the field as a density.')+P('Check the recovered covariance for symmetry and positive semidefiniteness.')+P('Check conditioning in the fit and the closure solve.')+P('An unconstrained score solution can fall outside the normalizable family.'),
 'FINITE CLOSURE IS A MODEL CHOICE',P('Centering improves numerical behavior but does not make truncation exact.')+P('Truncated higher-order equations can be inconsistent.')+P('Appendix L gives a closure blow-up counterexample.')+P('Stability beyond a tested trajectory needs a separate proof.'),
 'These checks are mathematical limitations of the presented filtering construction. Appendix B.2 Remark 5 explicitly notes that unconstrained score fitting does not enforce the natural parameter domain. Appendix L discusses missing convergence and stability guarantees and provides a finite-time closure blow-up counterexample. Positive semidefiniteness of a covariance is necessary but is not sufficient to establish validity of an entire truncated moment sequence. A robust implementation should report failures and sensitivity, rather than silently interpreting every linear-solve output as a density.',[cite('Appendix B.2 · Remark 5','A2.SS2'),cite('Appendix L','A12')],[22,22]);

pair('radio-slam','09 · From the example to tracking','Do we need Lie algebra for this?',
  'Choose coordinates that respect the state you are estimating.',
  'POSITION AND VELOCITY',
  P('For a target moving in a plane, position and velocity are ordinary real coordinates.')+
  M(R`x=(p_x,p_y,v_x,v_y)^\top`)+
  P('Ordinary derivatives and mixed moments are enough. A linear model with Gaussian initialization and independent Gaussian noise closes at order two.'),
  'HEADING AND POSE',
  P('A heading wraps around. The arithmetic mean of 179° and −179° is 0°. Their circular mean is 180°.')+
  P('The paper uses a Fourier basis for the angle in its planar pose example. Rotations require a suitable representation.')+
  P('Range, bearing and uncertain associations also need their own observation model.'),
  'The paper uses Euclidean state vectors for the main polynomial algorithm and the oscillator experiment. A Lie group can matter for rotations and pose. A Fourier representation is one possible way to respect periodicity. A growing radio map introduces additional issues of association and dimension. A small position or clock model is a more tractable place to test a higher-order method.',
  [cite('Section 7.1 · Planar pose','S7.SS1'),cite('Appendix G.7 · Geometry','A7.SS7')]);

add('equation-map','09 · reference map','The equations behind each operation.','Use these equation numbers to check each operation against the original paper.',[
 nativeTable('map',[32,18,50],['Operation','Reference','What is solved or computed'],[['Predict moments','(1)–(5)','Generator and moment ODE, with extra degrees'],['Represent the density','(6)','Polynomial energy and its normalizer'],['Fit its score','(7)–(9)','Solve for energy coefficients'],['Understand fit guarantees','(10)–(11)','Conditioning and recovery inside the model family'],['Close higher moments','(12)','A system linear in unknown moments'],['Assimilate one measurement','(13)–(14)','Add the likelihood score or coefficients'],['Recover posterior moments','(15)','A finite, generally truncated Stein system'],['Recover the Kalman filter','Appendix D','Quadratic information parameters']],448,17),
],'The key distinction is between three uses of linear algebra: score fitting from given moments, supplying missing higher moments from lower moments and a fixed score, and recovering a new posterior moment vector from updated coefficients. The first has an explicit quadratic objective. The second is a model-based closure. The third is underdetermined if restricted to exact low-degree rows and is approximated in the paper. Their mathematical and numerical guarantees are therefore different.',[cite('Sections 2–6','S2'),cite('Appendix D','A4')]);

add('references','09 · Sources','Paper, code and worked examples',
  'Equations follow version 2. Figure 1 comes from version 1. The browser experiments use separate teaching models.',
  [
    ...panel('paper-ref',72,188,1136,194,'PRIMARY SOURCE',
      P('<b>Kaito Iwasaki, Anthony Bloch, Taeyoung Lee and Maani Ghaffari</b><br>The Score Kalman Filter · arXiv:2605.16644v2 · 5 December 2026.'),{fill:C.paper}),
    ...[['paper-html','Read the paper',PAPER],['paper-pdf','Open the PDF','https://arxiv.org/pdf/2605.16644v2'],['code','Authors’ Python code (ZIP)',COMPANION]].map(([id,label,link],i)=>text(id,94+355*i,322,350,42,label,{color:C.green,link})),
    ...panel('related',72,404,550,230,'RELATED LESSONS','',{size:20}),
    ...panel('labs',646,404,562,230,'RETURN TO AN EXAMPLE','',{fill:C.paper}),
    ...[['related-mem','Max Entropy Moment Kalman Filter','https://bailiping.com/mem-kf/'],['related-kf','One Filter, Many Derivations','https://bailiping.com/kalman-filter-derivations/'],['related-notes','Reading notes and sources','https://bailiping.com/score-kalman-filter/study.html']].map(([id,label,link],i)=>text(id,94,463+i*50,500,40,label,{fontSize:20,color:C.green,link})),
    ...[['score','Read a slope'],['quartic-matrix','Fit a curve from moments'],['algorithm','Step through a scan']].map(([link,label],i)=>text('lab-link-'+i,668,463+i*50,510,40,label,{fontSize:20,color:C.green,link}))
  ],
  'The companion archive contains the authors’ numerical utilities, oscillator experiment and Gaussian update tests. The browser examples use small scalar models so that their intermediate quantities remain visible. Use the paper and its companion for the reported oscillator benchmarks.',
  [cite('Primary paper · v2'),link('Authors’ Python companion',COMPANION)]);

export const deck={format:'bento/slides',version:1,docId:'score-kalman-filter',title:'The Score Kalman Filter',readonly:true,
  meta:{author:'Bai Liping',subject:'Score matching, Stein closure and nonlinear filtering',company:'bailiping.com',source:'https://bailiping.com/score-kalman-filter/'},
  size:{width:1280,height:720},theme:{background:C.bg,color:C.ink,accent:C.green,fontFamily:serif},slides};
applyDeckExtensions(deck,'score-kalman-filter');
const all=deck.slides;
const appendix=all.at(-1);
appendix.lessonTitle=appendix.elements.find(e=>e.id==='deck-extension-title').html;
appendix.lessonSubtitle=appendix.elements.find(e=>e.id==='deck-extension-intro').html;
appendix.notes='Use the reading notes on a phone, or compare the experiments side by side in separate windows.\n\nSources:\nPaper — '+PAPER;
all.forEach((s,i)=>{
  if(s.id!=='s-extensions') s.elements.push(text('slide-number',940,684,82,20,`${page(i)} / ${all.length}`,{...small,align:'center'}));
});

const chapterLinks=[
  ['Start with two doors','two-doors'],
  ['Understand the score','score'],
  ['Fit a belief from moments','quartic-matrix'],
  ['Predict and update','closure-problem'],
  ['Run a complete scan','algorithm'],
  ['Derivations and evidence','notation']
];
const first=all[0].elements;
first.push(
  text('hero',72,198,690,123,'Two doors. One average.<br>Where should you look?',{fontFamily:serif,fontSize:43,fontWeight:700,lineHeight:1.13}),
  text('idea-body',74,345,660,85,'Follow a moving target using the slope of its log density. See what that slope reveals about two possible locations.',{fontSize:22,color:C.muted}),
  ...[['See the shape','two-doors'],['Read the slope','score'],['Track a target','algorithm']].flatMap(([label,link],i)=>[
    box('nav-box-'+i,72+i*227,451,210,103,[C.soft,C.cool,C.soft][i]),
    text('nav-'+i,90+i*227,470,180,69,page(i)+'<br><b>'+label+'</b>',{fontSize:18,link})
  ]),
  text('counts',74,586,675,40,`${all.length} SLIDES · ${inlineLiveMap.length} LIVE LABS · ONE-DIMENSIONAL EXAMPLES`,{fontSize:12,fontFamily:mono,color:C.green}),
  box('route',790,188,418,435),
  ...chapterLinks.map(([label,link],i)=>text('route-'+i,815,218+60*i,380,43,page(i)+'   '+label+' →',{fontSize:18,link}))
);
const contents=[
  ['two-doors','Two shapes with the same mean'],['score','What the score measures'],
  ['bayes-score','Why scores add'],['gaussian-numbers','Balance two Gaussian scores'],
  ['state-and-input','Two descriptions of a belief'],['polynomial-belief','Where the peaks come from'],
  ['quartic-matrix','Fit a curve from seven numbers'],['closure-problem','Why prediction needs more moments'],
  ['stein-identity','Stein’s identity'],['quartic-closure','Supply missing moments'],
  ['scalar-update','Correct a two-peak belief'],['posterior-recovery','Check a recovered mean'],
  ['algorithm','Follow one scan'],['recap','The three main ideas'],
  ['notation','Derivations and the tracking model'],['curved-density','What the paper tested'],
  ['reading-checks','Likelihood reuse and benchmark results'],['radio-slam','Coordinates and Lie algebra'],
  ['equation-map','Equation index'],['references','Paper, code and related lessons']
];
contents.forEach(([link,label],i)=>{
  const lab=inlineLiveMap.some(l=>l.introSlide===link);
  const number=page(all.findIndex(s=>s.id===link));
  all[1].elements.push(text('topic-'+link,72+Math.floor(i/10)*578,183+(i%10)*47,556,38,
    number+'&nbsp;&nbsp; '+label+(lab?'&nbsp; · LIVE':''),{fontSize:18,fontFamily:serif,link,color:lab?C.green:C.ink}));
});
