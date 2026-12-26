// Canonical teaching content. The generated page uses the site's native Bento runtime.
const C={bg:'#F7F5EF',paper:'#FFFEFB',ink:'#203129',muted:'#66756E',line:'#D8DED7',teal:'#2F6B4F',soft:'#E7F0EA',rust:'#A94F2A',warm:'#F5E8DF',blue:'#496E87'};
const sans="Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",serif="Georgia, 'Times New Roman', serif",mono="'SFMono-Regular', Consolas, monospace";
const R=String.raw;
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const M=s=>`<span class="math-tex math-display">\\[${esc(s)}\\]</span>`;
const I=s=>`<span class="math-tex math-inline">\\(${esc(s)}\\)</span>`;
const P=s=>`<p>${s}</p>`;
export const PAPER='https://arxiv.org/html/2610.38898v1';
const cite=(label,anchor='')=>({label,url:PAPER+(anchor?'#'+anchor:'')});
const link=(label,url)=>({label,url});
const slides=[],labs=[];
function text(id,x,y,w,h,html,o={}){return{id,type:'text',x,y,w,h,rotation:0,opacity:1,html,fontFamily:sans,fontSize:22,fontWeight:400,color:C.ink,align:'left',valign:'top',lineHeight:1.32,...o};}
function box(id,x,y,w,h,fill=C.paper){return{id,type:'shape',shape:'rect',x,y,w,h,fill,stroke:C.line,strokeWidth:1,radius:14,rotation:0,opacity:1};}
function panel(id,x,y,w,h,label,html,{fill=C.soft,size=22}={}){return[box(id+'-box',x,y,w,h,fill),text(id+'-label',x+22,y+18,w-44,24,label,{fontFamily:mono,fontSize:11,fontWeight:800,letterSpacing:.8,color:C.teal}),text(id+'-body',x+22,y+(h<120?46:57),w-44,h-(h<120?58:73),html,{fontSize:size})];}
function add(id,section,title,subtitle,elements,notes,sources=[cite('Paper')]){
 const heading=/[.?!]$/.test(title)?title:title+'.';
 const foot={fontSize:10,fontFamily:mono,color:C.muted};
 slides.push({id,background:C.bg,transition:'none',lessonTitle:heading,lessonSubtitle:subtitle,notes:notes+'\n\nSources:\n'+sources.map(s=>s.label+' — '+s.url).join('\n'),elements:[
 text('section',72,35,1110,23,section.toUpperCase(),{fontSize:11,fontFamily:mono,color:C.rust,fontWeight:800,letterSpacing:1.3}),
 text('heading',72,70,1136,58,heading,{fontFamily:serif,fontSize:38,fontWeight:700,lineHeight:1.15}),
 text('subtitle',72,129,1136,44,subtitle,{fontSize:16,color:C.muted}),...elements,
 {...box('rule',72,669,1136,1,C.line),strokeWidth:0,radius:0},
 text('home',72,684,264,20,'BAI LIPING · RANDOM THOUGHTS',{...foot,link:'https://bailiping.com/random-thoughts/'}),
 text('sources',335,684,479,21,sources[0].label,{...foot,align:'center',link:sources[0].url}),
 text('read',825,684,105,20,'READ NOTES ↗',{...foot,color:C.teal,link:'https://bailiping.com/latent-field-tracking/study.html#'+id,align:'right'}),
 text('contents',1040,684,168,20,'CONTENTS ↗',{...foot,color:C.teal,link:'contents',align:'right'})]});
}
// Short checks keep the derivation tied to a concrete calculation.
const checks={
 'measurement-representation':['SAME MAGNITUDE, DIFFERENT PHASE',I(R`[1,1]`)+' and '+I(R`[1,-1]`)+' have identical magnitudes. Sum their two entries and the first gives 2 while the second cancels.'],
 'covariance-likelihood':['ONE SOURCE · TWO SENSORS',I(R`a=(1,e^{i\phi})^{\mathsf T}/\sqrt{2}\quad\Longrightarrow\quad \Sigma_{12}=\tfrac{\gamma}{2}e^{-i\phi}`)+' &nbsp; The diagonal stays fixed as the phase changes.'],
 'covariance-setup':['HOLD THE DATA FIXED','Changing the threshold keeps the measurements and likelihood fixed. Changing the separation generates a different scene.'],
 'latent-field':['SAME MEAN, DIFFERENT RISK','Compare constant power 2 with equal chances of 1 or 3. Both average 2. Only the second model assigns any chance to power below 1.5.'],
 'context':['A SYMMETRY CHECK','If the encoder sees angle only through its square, +20° and −20° give the same input when the other features match.'],
 'flow-density':['EXPONENTIAL OUTPUT',I(R`G(\mu)=e^\mu\quad\Longrightarrow\quad -\log|G^{\prime}(\mu)|=-\log\gamma`)+' &nbsp; This is the final correction for a lognormal power model.'],
 'bp-approximation':['WHAT CAN THE RANK-ONE STEP MISS?','Two equally likely responses of opposite sign have zero mean, yet their outer products agree. The rank-one approximation would lose that contribution.'],
 'elbo':['WHEN IS THE BOUND TIGHT?','If the auxiliary density equals the exact posterior, the divergence is zero. An update using approximate marginals has no such guarantee.'],
 'learning-objective':['ONE PARTICLE’S WEIGHT','At 80% existence, a particle carrying 25% of the conditional power belief receives weight '+I(R`0.8\times0.25=0.20`)+' in the sum.'],
 'learning-setup':['TEST THE FIRST FRAME','The filters begin with identical priors. Compare their first estimates, then look for a change in the adaptive median after fitting.'],
 'history':['TWO SCANS',I(R`J_{1:2}(\theta)=J_1(\theta)+J_2(\theta)`)+' &nbsp; A new parameter value changes both scores. The stored particles stay fixed.'],
 'efficient-likelihood':['MATRIX SIZES','With 100 sensors and 3 active objects, '+I(R`\Sigma`)+' has 100 rows. The smaller matrix '+I('K')+' has just 3.'],
 'radar-setting':['HOW TO READ THE NEXT TABLE','Compare the two BP-TkBD rows. Both track before detection using the same complex data and likelihood. The signal-power prior changes.'],
 'limits':['THE MAIN DISTINCTION','The array model predicts relative phase. The learned field predicts a distribution of possible signal powers. Both inform the next tracking update.']
};
function pair(id,section,title,subtitle,l,L,r,U,notes,sources,size=[22,22]){
 const check=checks[id],height=340;
 const elements=[...panel('left',72,193,550,height,l,L,{size:size[0]}),...panel('right',646,193,562,height,r,U,{fill:C.paper,size:size[1]})];
 elements.push(box('check-box',72,550,1136,91,'#E7EEF3'),
    text('check-label',96,563,1090,19,check[0],{fontSize:11,fontWeight:800,fontFamily:mono,color:C.blue,letterSpacing:.7}),
    text('check-body',96,582,1088,54,check[1],{fontSize:18,valign:'middle'}));
 add(id,section,title,subtitle,elements,notes,sources);
}
function live(id,intro,lab,prompt,alt,notes,sources){
 const previous=slides.at(-1);
 if(previous.id!==intro)throw new Error('Missing lab introduction '+intro);
 const title=previous.lessonTitle;
 const bounds={x:72,y:180,width:1136,height:475};
 add(id,'Lab 0'+(labs.length+1)+' · Synthetic data',title,prompt,[
   {id:'fallback',type:'image',x:72,y:180,w:1136,h:475,fit:'contain',rotation:0,opacity:1,src:`./fallback/${lab}.png`,alt},
   {...box('live-demo-mount',72,180,1136,475,'transparent'),opacity:0}
 ],notes,sources);

 labs.push({slide:id,introSlide:intro,inline:true,layout:'region',bounds,src:`./live/?lab=${lab}&embed=region`,source:`./live/?lab=${lab}`,title,sandbox:'allow-scripts',hideSource:true,readyMessage:true,unloadWhenHidden:true});
}
const table=(heads,rows)=>`<table class="lesson-table"><thead><tr>${heads.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;

add('overview','Paper walkthrough · arXiv:2610.38898v1','Learning Latent Fields in Multiobject Tracking','Shaoxiu Wei, Bhaskar Rao and Florian Meyer · 28 October 2026',[
 text('hero',72,189,619,63,'Can a tracker learn',{fontFamily:serif,fontSize:46,fontWeight:700,lineHeight:1.15}),
 text('hero-answer',72,244,619,65,'where signals are strong?',{fontFamily:serif,fontSize:46,fontWeight:700,lineHeight:1.15,color:C.teal}),
 text('idea-body',74,345,586,117,'Geometry sets the relative phases at the sensors. The tracker learns how signal power varies with location, then uses that knowledge on the next scan.',{fontSize:21,color:C.muted}),
 ...[['01','Array signals','signal-model'],['02','Power distributions','latent-field'],['03','Online learning','online-loop']].flatMap(([n,t,target],i)=>{
    const x=72+[0,193,426][i],w=[177,218,191][i];
    return [box('nav-box-'+i,x,475,w,87,i===1?C.paper:C.soft),text('nav-'+i,x+16,489,w-25,66,n+'<br><b>'+t+'</b>',{fontSize:17,link:target,lineHeight:1.7})];
 }),
 box('route',709,184,499,451),
 text('route-label',735,205,442,22,'FROM MEASUREMENTS TO A POWER PRIOR',{fontSize:11,fontFamily:mono,color:C.teal,fontWeight:800,letterSpacing:.8}),
 ...[['01','What does the array measure?','measurement-representation'],['02','What does the field learn?','latent-field'],['03','How does the tracker update it?','online-loop'],['04','How strong is the evidence?','radar-setting']].flatMap(([n,t,target],i)=>[
   text('route-n-'+i,735,256+i*70,38,33,n,{fontFamily:mono,fontSize:15,color:C.rust,link:target}),
   text('route-t-'+i,784,253+i*70,405,37,t,{fontSize:20,fontWeight:600,link:target})
 ]),
 text('browse',735,562,420,39,'Browse the two labs and all sections →',{fontSize:19,link:'contents',color:C.teal})
],'This independent guide follows the first version of the paper. BP-TkBD-NF combines belief propagation, tracking before detection and a normalizing flow. The two synthetic labs isolate calculations from that approach. The benchmark results come from the paper.',[cite('Wei, Rao and Meyer · 2026'),link('PDF','https://arxiv.org/pdf/2610.38898v1')]);

add('contents','Reading route','Follow the signal from the array to the next scan','Choose a topic. Each lab starts with its assumptions and a prediction to test.',[
],'The first lab isolates direction information in cross-channel correlations. The second fits a conditional power prior while tracking one object. Tables II and III report results on real measurements. Section V-C5 varies the prior in a controlled acoustic simulation.',[cite('Paper organization · Sections III–V')]);

pair('measurement-representation','01 · Measurements','What can a detector discard?','An invertible complex Fourier transform preserves the samples. What happens after the transform matters.',
 'DETECT, THEN TRACK',P('A detector selects peaks and passes their estimated positions to a tracker.')+P('Taking magnitudes drops phase. Thresholding can remove a weak return. Two nearby objects may produce one peak.')+P('The tracker can use only the evidence it receives.'),
 'TRACK BEFORE DETECTION',P('Fit the full complex observation using a model of how the objects’ signals add.')+P('Motion and past measurements help interpret weak or overlapping returns.')+P('On the UWCR radar data, coarse Fourier peaks still suggest where new tracks might start.'),
 'A complete complex Fourier transform is invertible. Discarding phase or retaining only selected peaks changes what a tracker can infer. On UWCR, the authors use peaks to propose new objects and the full complex measurements to refine them. Comparisons across complete systems change more than just the input representation.',[cite('Introduction, Section II and Section V-B')]);

add('state-variables','01 · probabilistic state','Object count is uncertain too','Potential objects carry both a kinematic state and a binary existence variable.',[
 ...panel('variables',72,193,1136,330,'AT A SINGLE SCAN',table(['Variable','Meaning','Role'],[[I('x_{k,n}'),'Position, velocity or another kinematic state','Sets the response '+I('a(x_{k,n})')],[I(R`r_{k,n}\in\{0,1\}`),'Existence of a potential object','Gates its contribution'],[I(R`\gamma_{k,n}>0`),'Conditional complex-amplitude power','Drawn from the latent-field density'],[I(R`\eta_k>0`),'Effective background-noise variance','Inferred with the object states']]),{size:23,fill:C.paper}),
 ...panel('count',72,542,1136,99,'UNKNOWN NUMBER OF OBJECTS',I(R`L_k=\sum_{n=1}^{N_k}r_{k,n}`)+' &nbsp; Count the active objects among the candidates.',{size:23})
],'The tracker maintains a known list of candidates. Summing their binary existence indicators gives the unknown number of active objects. Existing tracks survive probabilistically, and new candidates have birth priors. An absent candidate contributes no signal.',[cite('Section III-A and Section IV-A')]);

add('signal-model','02 · raw complex measurement','The sensors receive a sum of complex signals','Each object has a random amplitude shared across sensors. The relative phases encode geometry.',
 [
 ...panel('left',72,193,550,448,'SUPERPOSITION · EQ. (1)',M(R`z_k=\sum_{n=1}^{N_k}r_{k,n}\rho_{k,n}a(x_{k,n})+w_k`)+
 P('The vector '+I('a(x)')+' gives the relative response across sensors. The amplitude '+I(R`\rho`)+' scales that response.')+
 M(R`\rho_{k,n}\mid\gamma_{k,n}\sim\mathcal{CN}(0,\gamma_{k,n})`)+M(R`w_k\sim\mathcal{CN}(0,\eta_k I_C)`)+
 P('Amplitudes and noise are conditionally independent. The expected squared magnitude of each amplitude equals its power.'),{size:22}),
 {id:'array-visual',type:'image',x:646,y:193,w:562,h:448,src:'./figures/array-model.svg',alt:'Two sources contribute coherently to the same array receivers.',rotation:0,opacity:1}
 ],
 'The amplitudes are zero-mean proper complex Gaussians. The power depends on how the array response is normalized. Doubling a steering vector and dividing the corresponding power by four produces the same signal covariance. Absolute source calibration would require extra information.',[cite('Section III-B · Eqs. (1)–(2), (7)','S3.SS2')]);

pair('covariance-likelihood','02 · Integrate out the amplitudes','Geometry remains in the covariance','A zero mean still allows relative phase to reveal direction.',
 'JOINT LIKELIHOOD · EQS. (3)–(4)',M(R`f(z_k\mid r_k,x_k,\gamma_k,\eta_k)=\mathcal{CN}(z_k;0,\Sigma_k)`)+M(R`\Sigma_k=\eta_k I_C+\sum_n r_{k,n}\gamma_{k,n}a_n a_n^{\mathrm H}`)+P('Here '+I('a_n=a(x_{k,n})')+'. Each present object adds one rank-one term. Positive noise variance makes the covariance invertible.'),
 'WHERE THE DIRECTION APPEARS',P('Entry '+I('(i,j)')+' of '+I(R`a_na_n^{\mathrm H}`)+' multiplies the response at sensor '+I('i')+' by the conjugate response at sensor '+I('j')+'. Its phase is their difference.')+M(R`\log f(z\mid\Sigma)=-\log\det\Sigma-z^{\mathrm H}\Sigma^{-1}z-C\log\pi`)+P('Compare candidate bearings using both the determinant and the quadratic term.'),
 'Averaging over random amplitudes gives zero mean but preserves second moments. The signal covariance rank cannot exceed either the number of active objects or the number of measurement entries. The log-density uses the proper complex Gaussian convention, with no factor of one half.',[cite('Section III-B · Eqs. (3)–(4)','S3.SS2')],[21,21]);

pair('covariance-setup','03 · Lab 1 setup','Where is the second source?','Two sources illuminate six sensors. Their relative phases depend on bearing.',
 'ONE DATA SET · THREE CALCULATIONS',P('<b>Green.</b> Vary the second bearing. The full likelihood knows the first bearing, both powers and the noise variance.')+
 P('<b>Orange.</b> Steer a beam through the same samples. Count power peaks above the cutoff.')+
 P('<b>Gray.</b> Treat sensors as independent and keep only their modeled variances.'),
 'WHY THE GRAY CURVE IS FLAT',P('Each steering entry has magnitude '+I(R`1/\sqrt{6}`)+'. For two unit-power sources, every diagonal entry is')+
 M(R`\Sigma_{ii}=\eta+\tfrac16+\tfrac16.`)+
 P('Bearing drops out of this diagonal model. Cross-sensor terms still depend on direction.')+
 P('<b>Predict.</b> At 14° separation, will the beam show two distinct peaks?'),
 'This synthetic uniform linear array has half-wavelength spacing. A uniform half-degree grid prior gives the posterior mode and spread. The diagonal Gaussian model removes cross-channel dependence. This restriction matters because the full joint distribution of squared sensor magnitudes can itself depend on bearing. Beam power retains cross-products, and the full likelihood uses extra scene knowledge. This comparison illustrates mechanisms, without ranking complete trackers.',[cite('Section III-B · Eqs. (1)–(4)','S3.SS2')],[21,21]);
live('covariance-live','covariance-setup','covariance','Switch from Close (14°) to Apart (30°). Count the orange peaks. Move the threshold and check whether the green estimate changes.',
 'At seed 7 two sources at −7° and 7° give one beam peak near −0.5°. The second-bearing posterior peaks at 8°.',
 'At the default seed and 32 snapshots the beam has one peak at −0.5°. Apart gives two peaks near −15° and 15°. The full-model posterior modes are 8° and 15.5° respectively. Moving the beam threshold leaves the posterior unchanged. Reset restores the default data. The example uses simulated measurements.',[cite('Section III-B · Eqs. (1)–(4)','S3.SS2')]);

pair('latent-field','04 · The latent field','One context, a distribution of possible powers','Objects can have different powers at the same location. The model learns how those powers vary.',
 'SHARED ACROSS OBJECTS AND TIME',M(R`\gamma_{k,n}\mid r_{k,n}=1\sim f_\theta(\cdot\,;c_{k,n})`)+P('Context '+I('c')+' can include an estimated position, sensor settings and signal features.')+P('One parameter set '+I(R`\theta`)+' describes every context. For an absent object, power drops out of the likelihood.'),
 'WHAT A MEAN MAP HIDES',P('The density can be skewed, heavy-tailed or multimodal. Its mean alone hides these differences.')+M(R`m_\theta(c)=\int_0^\infty\gamma f_\theta(\gamma;c)\,d\gamma`)+P('With the parameters and contexts fixed, different objects and times use independent draws.'),
 'With parameters fixed, the paper assumes independent field copies across objects and time and independent values at distinct contexts. Similar locations can still have similar distributions because their parameters come from the same encoder. The model specifies no spatial covariance kernel.',[cite('Section III-C · Eqs. (5)–(11)','S3.SS3')]);

pair('context','04 · What conditions the density','The context stays fixed during each update','The previous position estimate helps choose a prior for the current observation.',
 'WHAT GOES IN',P('For radar, use estimated range and angle from the previous scan.')+P('For underwater sound, use estimated range, depth and tone frequency.')+P('Some variants also use statistics of the preceding power posterior.'),
 'HOW TO READ THE MAP',P('A position error can select the wrong prior. Unvisited locations require extrapolation.')+P('For Figure 7 the authors impose symmetry about zero azimuth in the encoding. The resulting symmetry is a modeling choice.'),
 'The authors fix the context during each update. For the map in Figure 7 they omit object-specific features and deliberately encode azimuth symmetrically. Outside the observed region the fitted model extrapolates from its inputs.',[cite('Section III-C and Section V-B · Eq. (28)')]);

add('flow-map','05 · conditional normalizing flow','A conditional flow generates positive power','Context selects the transform. Shared parameters determine how context acts.',[
 ...[
  ['BASE DRAW',R`\epsilon\sim f_0`,'Draw from a simple reference density.',R`\epsilon\sim\mathcal N(0,1)`],
  ['CONDITIONAL FLOW',R`\mu=T_\theta(\epsilon;c)`,'Apply an invertible map chosen by the context.',R`\mu=\mu_\theta(c)+\sigma\epsilon`],
  ['POSITIVE POWER',R`\gamma=G(\mu)`,'Map the result to positive power.',R`\gamma=\exp(\mu)`]
 ].flatMap(([label,formula,caption,example],i)=>{
    const x=72+i*384;
    return [...panel('flow-'+i,x,193,368,317,label,M(formula)+P(caption),{size:22,fill:i===1?C.soft:C.paper}),
      text('flow-example-label-'+i,x+22,394,324,20,'LAB 2 · LOGNORMAL EXAMPLE',{fontFamily:mono,fontSize:11,fontWeight:800,color:C.rust}),
      text('flow-example-'+i,x+22,433,324,58,M(example),{fontSize:22})];
 }),
 ...panel('uses',72,533,1136,108,'TWO DIRECTIONS','Run forward to sample the prior. Run backward to score an inferred power value.',{size:24})
],'A context encoder supplies the coefficients of strictly monotone, invertible scalar transformations. The final map sends the real line to positive powers. The lower row shows the simpler lognormal construction used in the lab. Its scale must be positive.',[cite('Section III-D · Eqs. (12)–(14)','S3.SS4')]);

pair('flow-density','05 · Change of variables','How does the flow assign a density?','Stretching a small interval lowers its density by the same factor. The Jacobian accounts for this change.',
 'LOG-DENSITY · EQ. (13)',M(R`\begin{aligned}
 \log f_\theta(\gamma;c) &= \log f_0(\epsilon)\\
 &\quad-\sum_{\ell=1}^{Q}\log\left|\frac{\partial F_{\theta_\ell}}{\partial y_{\ell-1}}\right|\\
 &\quad-\log\left|\frac{dG}{d\mu}\right|.
 \end{aligned}`)+P('The first sum covers the flow layers. The final term covers the map to positive power.'),
 'SCORE ONE POSTERIOR SAMPLE',P('Start with an inferred power '+I(R`\gamma>0`)+'. Invert the positive map and the flow to find the corresponding base value.')+M(R`\epsilon=T_\theta^{-1}(G^{-1}(\gamma);c)`)+P('Hold the sample and context fixed. The inverse coordinates still depend on the parameters during differentiation.'),
 'The derivative of the complete map is the product of the layer derivatives and the final derivative. The logarithm turns that product into a sum. For an exponential output, the last derivative equals the output power itself. The base value and intermediate coordinates must be recomputed as parameters change.',[cite('Section III-D · Eq. (13)','S3.SS4')],[23,22]);

add('online-loop','06 · the sequential loop','Each scan supplies training evidence','Particle belief propagation (BP) estimates existence and power. The fitted density supplies priors for later scans.',[
 {id:'learning-loop-visual',type:'image',x:72,y:193,w:1136,h:448,src:'./figures/inference-learning.svg',alt:'Measurements and priors enter Bayesian inference. Frozen posterior power and existence beliefs update the latent field, which supplies later priors.',rotation:0,opacity:1}
],'Trace Figure 3 clockwise. Particle inference supplies approximate posterior beliefs. A few optimization steps improve the fitted prior for later scans. Past posterior evidence stays fixed, and the algorithm avoids differentiating through tracking history.',[cite('Section IV and Figure 3')]);

pair('bp-approximation','06 · Bayesian inference','Particle BP approximates the posterior marginals','The hidden state includes object motion, existence, power and noise. The prior summarizes past scans.',
 'BAYES’ RULE · CURRENT SCAN',M(R`f_\theta(h_k\mid z_k)\propto f(z_k\mid h_k)f_\theta(h_k)`)+P('Belief propagation (BP) uses weighted particles to represent three kinds of marginal beliefs.')+M(R`q(x_{k,n}),\quad q(r_{k,n},\gamma_{k,n}),\quad q(\eta_k)`)+P('Existence thresholds decide which tracks to declare or prune.'),
 'APPROXIMATIONS',P('A Gaussian approximation uses moments of other objects’ contributions.')+M(R`\mathbb E[aa^{\mathrm H}]\approx\mathbb E[a]\mathbb E[a]^{\mathrm H}`)+P('This rank-one approximation drops the covariance of the steering vector.')+P('For Kronecker arrays the authors also replace the mean response by a product of mean factors.'),
 'The opposite-sign example shows algebraically what the approximation drops. BP computes marginal beliefs represented by weighted particles. The algorithm declares high-existence tracks, prunes low-existence candidates, and estimates declared states by posterior means.',[cite('Section IV-A · Eqs. (15)–(19)','S4.SS1')],[22,22]);

pair('elbo','07 · Learning from beliefs','Only the power prior changes in the learning step','The evidence lower bound (ELBO) separates the fitting objective from the posterior approximation error.',
 'EVIDENCE IDENTITY · EQ. (20)',M(R`\begin{aligned}\log f_\theta(z_k)&=\mathcal L_k(\theta)\\&+\mathrm{KL}\!\left(q(h_k)\,\|\,f_\theta(h_k\mid z_k)\right).\end{aligned}`)+P('The divergence is nonnegative, so the ELBO cannot exceed the log evidence.')+P('The required expectations use approximate BP marginals.'),
 'WHAT STAYS FIXED',M(R`\mathcal L_k(\theta)=\mathbb E_q\!\left[\log\frac{f(z_k\mid h_k)f_\theta(h_k)}{q(h_k)}\right]`)+P('Freeze '+I('q')+', the contexts, and predictions of motion, survival and noise.')+P('Only the conditional power priors inside '+I(R`f_\theta(h_k)`)+' contribute to the parameter update.'),
 'The identity holds for a fixed auxiliary density with the required support. The practical algorithm uses approximate BP marginals to evaluate the terms that depend on the flow. Improving this particle objective does not guarantee an increase in the exact data likelihood.',[cite('Section IV-B · Eqs. (19)–(20)')],[22,22]);

pair('learning-objective','07 · Existence-weighted learning','How much should a tentative track count?','An object contributes in proportion to its inferred probability of being present.',
 'EXPECTED LOG DENSITY · EQ. (21)',M(R`e_n=q(r_{k,n}=1)`)+M(R`J_k(\theta)=\sum_n e_n\,\mathbb E_n[\log f_\theta(\gamma_{k,n};c_{k,n})]`)+P('Take each expectation over the conditional power belief')+M(R`q(\gamma_{k,n}\mid r_{k,n}=1).`),
 'PARTICLE IMPLEMENTATION',M(R`J_k(\theta)\approx\sum_n e_n\sum_j w_{n,j}\log f_\theta(\gamma_{n,j};c_n)`)+P('Conditional particle weights sum to one within each object.')+P('With the same conditional belief and context, a track at 20% existence contributes one quarter as much as one at 80%.'),
 'First average log density over power particles conditional on presence. Then multiply by the probability of presence. An absent candidate contributes zero gradient. A confident but incorrect track can still mislead the fit.',[cite('Section IV-B · Eq. (21)','S4.SS2')],[21,21]);

pair('learning-setup','08 · Lab 2 setup','Can a filter learn a power prior as it tracks?','Two filters see the same synthetic snapshots. Only one updates its power model.',
 'A CONTROLLED COMPARISON',P('One object is always present. Track the sine of its bearing as it moves back and forth.')+
 P('<b>Fixed.</b> Use the same lognormal prior at every position.')+
 P('<b>Adaptive.</b> At the previous position estimate '+I('c')+', fit a shared model to the posterior mean of log power.'),
 'WHAT THE FIELD PLOT SHOWS',M(R`\log\gamma=\mu_\theta(c)+\sigma\epsilon,\quad \epsilon\sim\mathcal N(0,1)`)+
 P('The curve shows median power '+I(R`\exp\mu_\theta(c)`)+'. Each fit updates the prior for <b>future</b> frames.')+
 P('Both filters use '+I(R`\sigma=1.1`)+'. The generator uses '+I('0.45')+', so matching the median still leaves a wider density.')+
 P('<b>Predict.</b> When can the estimates first differ?'),
 'Four sensors provide three independent snapshots per frame. Finite grids approximate the position and log-power posterior. The preceding position estimate stays fixed during each fit. Regularized regression uses accumulated posterior expectations of log power and known existence. This deliberately restricted example omits multiobject BP and the flexible neural flow. The gray curves and error metrics use synthetic truth only for evaluation.',[cite('Teaching model · Eqs. (13), (21)–(22)')],[21,21]);
live('learning-live','learning-setup','learning','Press Step to compare medians before and after the fit. Reset, run two traversals, then turn off Learn power prior and repeat.',
 'The adaptive and fixed priors start together at median power 2. A dashed curve shows the hidden synthetic field.',
 'The first position estimates agree because the first fit affects only later frames. At seed 7 and 6 dB, two uninterrupted traversals from reset give position RMSE 0.0393 with adaptation and 0.0396 without it. Clearing Learn power prior resets both filters. They then produce identical estimates on the same data. The learned prior can help or hurt on other runs.',[cite('Section IV-B · Eqs. (21)–(22)','S4.SS2')]);

pair('history','09 · Online parameter updates','Each past fit keeps its original evidence','Return to the paper’s full model. Each new update uses the current and earlier posterior summaries.',
 'ACCUMULATED OBJECTIVE · EQ. (22)',M(R`J_{1:k}(\theta)=\sum_{t=1}^{k}J_t(\theta)`)+P('Keep each scan’s contexts, existence probabilities and power particles fixed.')+P('Start from the last parameter values and take a few gradient steps on the accumulated objective.'),
 'WHY THIS IS APPROXIMATE',P('Particle inference provides an approximate E-step. The flow update is a generalized variational M-step.')+P('Earlier posteriors stay frozen. A past mistake can therefore influence later fits.')+P('There is no gradient through the filtering history.'),
 'A few gradient steps update the accumulated score. Earlier contexts and posterior particles stay fixed, so the algorithm avoids filtering every past scan again. The cache grows with history, and old evidence may become less relevant if the environment changes.',[cite('Section IV-B2 · Eq. (22)')]);

pair('efficient-likelihood','10 · Computational structure','Solve a smaller covariance system','Use one column per active object in a fixed scene. The smaller matrix acts on objects instead of measurement entries.',
 'LOW-RANK IDENTITIES',M(R`\Sigma=\eta I+UU^{\mathrm H}`)+M(R`K=I+\eta^{-1}U^{\mathrm H}U`)+M(R`\log\det\Sigma=C\log\eta+\log\det K`)+M(R`\Sigma^{-1}=\eta^{-1}I-\eta^{-2}UK^{-1}U^{\mathrm H}`)+P('Each column of '+I('U')+' is '+I(R`\sqrt{\gamma_n}\,a_n`)+'.'),
 'WHEN THIS HELPS',P('With many sensors and few active objects, '+I('K')+' is much smaller than '+I(R`\Sigma`)+'. Solve with '+I('K')+' to evaluate the quadratic term.')+P('Kronecker factors further reduce storage.')+P('At fixed object and particle counts, the paper’s likelihood evaluation scales linearly in the measurement dimension '+I('C')+'.'),
 'With positive noise variance, the matrix determinant lemma and Woodbury identity give the displayed equations. The paper also uses Gaussian moment matching and Kronecker approximations. The linear scaling applies to measurement dimension with object and particle counts fixed.',[cite('Section III-B, Table I and supplementary likelihood derivation')],[22,22]);

add('memory','10 · memory accounting','One dense covariance would take 2 TiB','The example combines 128 fast-time samples, 256 chirps and 16 antennas. Each complex entry occupies eight bytes.',[
 ...panel('memory-table',72,193,1136,290,'TABLE I · REPORTED STORAGE',table(['Item','Representation','Memory'],[['Input measurement','524,288 complex entries','≈ 4 MiB'],['Dense likelihood covariance','524,288 rows and columns','≈ 2.0 TiB'],['One array response','400 complex factor entries','≈ 3.1 KiB']]),{size:26,fill:C.paper}),
 ...panel('scope',72,505,1136,136,'THE COMPARISON’S SCOPE','The 3.1 KiB covers one response. Particles, measurements, network weights and training history require additional memory.',{size:24})
],'With eight bytes per complex number, the 524,288 measurements occupy 4 MiB. A full covariance would occupy 2 TiB. The three factors of a single response need only 400 complex entries, or 3,200 bytes. Supplement Section III-E discusses how storage grows with objects and particles.',[cite('Table I')]);

pair('radar-setting','11 · Radar experiments','What can simulation and real radar each test?','Simulation supplies a reference power map. Real data test end-to-end tracking error.',
 'SIMULATION · TWO RADARS',P('Five objects enter and leave over 80 scans. Each sensor contributes 2,000 complex samples per scan.')+P('The generator uses radar-equation magnitudes and random phases.')+P('For sensor 1, the normalized learned and reference maps differ by about 2 dB or less in Figure 5.'),
 'REAL DATA · UWCR',P('Each radar frame contains 261,120 complex samples. Coarse Fourier peaks initialize new candidates.')+P('The tracker updates beliefs using the original complex tensor. The flow starts anew for each sequence.')+P('The authors average tracking results over 50 Monte Carlo runs.'),
 'In the simulation, two radars share a field using context relative to each sensor. The generator fixes amplitude magnitudes from the radar equation, with random phases. The real UWCR data have no such calibrated power reference. The tracker there processes a different radar configuration.',[cite('Section V-A, Figure 5 and Section V-B')]);

add('radar-results','11 · reported radar accuracy','The learned prior reduced UWCR error by 4.3%','GOSPA combines localization error with penalties for missed and false objects. Lower is better. The cutoff here is 5 m.',[
 ...panel('results',72,193,1136,317,'GOSPA AND ITS COMPONENTS · METRES',table(['Method','GOSPA','Localization','Missed','False'],[['MVDR + BP','0.871','0.759','0.048','0.065'],['RAMP-CNN + BP','0.765','0.690','0.040','0.035'],['BP-TkBD-RW','0.577','0.542','0.017','0.018'],['BP-TkBD-NF','<b>0.552</b>','<b>0.526</b>','<b>0.013</b>','<b>0.013</b>']]),{size:24,fill:C.paper}),
 ...panel('comparison',72,531,1136,110,'THE CLOSEST COMPARISON','Holding the likelihood fixed, the flow (NF) scored 0.552 m versus 0.577 m for the random walk (RW).',{size:24})
],'Table II averages 50 runs. Replacing the random walk with a learned prior lowers generalized optimal sub-pattern assignment (GOSPA) error by 0.025 m, about 4.33% of 0.577 m. The authors use order 1, cardinality parameter 2 and a 5 m cutoff. Components are rounded independently.',[cite('Section V-B3 · Table II','S5.SS2')]);

add('radar-runtime','11 · reported runtime','The flow update took 45.06 ms per frame','The authors timed UWCR on a Threadripper PRO 5955WX with an RTX 4090. Other systems may differ.',[
 ...panel('runtime-table',72,193,670,448,'SELECTED TABLE II TIMINGS · MS/FRAME',table(['Method','Runtime'],[['MVDR + BP','4.57 + 8.86'],['RAMP-CNN + BP','414.25 + 9.18'],['BP-TkBD-RW','29.09'],['BP-TkBD-NF','69.86']])+P('Detector and tracker times are separate where shown.'),{size:25,fill:C.paper}),
 ...panel('runtime-detail',766,193,442,448,'NF RUNTIME BREAKDOWN',P('<b>21.45 ms</b><br>Bayesian inference')+P('<b>45.06 ms</b><br>Flow update')+P('<b>3.34 ms</b><br>Prior generation and initialization')+P('Components are rounded independently.'),{size:23})
],'Flow fitting accounts for 45.06 of 69.86 ms per frame, about 64.5%. The workstation used a 16-core CPU, 128 GB RAM and a 24 GB GPU. The neural detector timings exclude offline training and separately executed preprocessing. The timings are specific to those implementations.',[cite('Section V-B3 · Table II','S5.SS2')]);

add('acoustic-results','12 · underwater acoustics','Underwater tracking uses acoustic replica vectors','SWellEx-96 uses 21 hydrophones, seven tones and three snapshots per step.',[
 ...panel('acoustics',72,193,1136,300,'TABLE III · GOSPA IN METRES',table(['Method','GOSPA','Localization','Missed','False'],[['MP','35.973','30.322','2.825','2.825'],['SBL','36.312','30.148','3.253','2.911'],['MP-BP','32.377','29.123','3.082','0.172'],['SBL-BP','32.624','29.285','3.082','0.257'],['BP-TkBD-NF','<b>30.832 ± 0.09</b>','<b>27.835</b>','2.997','<b>0.000</b>']]),{size:22,fill:C.paper}),
 ...panel('acoustic-scope',72,515,1136,126,'CONTEXT AND METRIC','The flow uses estimated position and tone frequency. GOSPA uses a 100 m cutoff here and 5 m for radar.',{size:20})
],'A common short-time Fourier front end extracts seven tones from 21 hydrophones across three snapshots. The tracker follows one underwater source and uses modeled pressure responses to help suppress an interfering ship. The published uncertainty term is reproduced as reported. The acoustic and radar scores use different cutoffs and spatial scales.',[cite('Section V-C · Table III','S5.SS3')]);

add('ablation','12 · controlled prior ablation','How should the flow use earlier observations?','The KRAKEN simulation holds inference and trajectories fixed. GOSPA uses a 100 m cutoff over 100 Monte Carlo runs.',[
 ...panel('ablation-table',72,193,1136,330,'SECTION V-C5 · GOSPA IN METRES',table(['Signal-power prior','GOSPA'],[['Flow-T · spatial context plus earlier posterior statistics','<b>21.44</b>'],['Flow-G · spatial context only','22.13'],['Flow-B · temporal shift of the base density','23.57'],['Context-conditioned Gamma prior','27.16'],['Gamma random walk','31.92']]),{size:23,fill:C.paper}),
 ...panel('ablation-reading',72,544,1136,97,'READING THE ABLATION','Adding history to the context helped. Shifting the base density instead raised the error.',{size:22})
],'Supplementary Table VII.1 averages 100 runs on KRAKEN-generated data. Adding earlier power-posterior statistics to the context lowered GOSPA from 22.13 to 21.44 m. Shifting the base distribution instead raised it to 23.57 m. Table III reports a separate real-data experiment.',[cite('Section V-C5 and supplementary Section VII','as1_S7')]);

pair('limits','13 · Takeaways','What did the tracker actually learn?','The field describes power statistics relative to the chosen array response and measurement scale.',
 'WHAT THE RESULTS SHOW',P('A shared conditional density lets past observations inform the next power prior.')+P('Against the random-walk baseline, the learned prior reduced UWCR tracking error at higher runtime.')+P('In the acoustic simulation, the way temporal information entered the flow mattered.'),
 'WHAT TO CHECK NEXT',P('How well do the steering and noise models match the sensors?')+P('Which regions have actual observations, and where does the model extrapolate?')+P('KRAKEN supplies a physics-based reference. Agreement in normalized trends does not establish absolute source power.'),
 'Figure 9 compares normalized power trends with KRAKEN, a propagation model that can differ from the actual environment. High-frequency interference is harder to predict. The learned density combines source and propagation effects, so a change in its mean cannot by itself identify the cause.',[cite('Sections III–V, Figure 7 and Figure 9')],[22,22]);

add('references','13 · continue reading','Paper, interactive labs and related lessons','Every paper equation and table reference in this deck refers to version 1.',[
 ...panel('paper-ref',72,193,1136,183,'PRIMARY SOURCE',P('<b>Shaoxiu Wei, Bhaskar Rao and Florian Meyer</b><br>Learning Latent Fields in Multiobject Tracking.<br>arXiv:2610.38898v1, 28 October 2026.'),{size:20,fill:C.paper}),
 text('paper-html',94,337,380,30,'Read the full HTML paper',{fontSize:22,color:C.teal,link:PAPER}),
 text('paper-pdf',500,337,300,30,'Open the PDF',{fontSize:22,color:C.teal,link:'https://arxiv.org/pdf/2610.38898v1'}),
 ...panel('related',72,398,550,243,'RELATED RANDOM THOUGHTS','',{size:23}),
 text('related-bp',94,455,506,38,'Message Passing for Multitarget Tracking',{fontSize:22,color:C.teal,link:'https://bailiping.com/message-passing-tracking/'}),
 text('related-vi',94,509,506,38,'Variational Inference & EM',{fontSize:23,color:C.teal,link:'https://bailiping.com/variational-inference-em/'}),
 text('related-notes',94,563,506,38,'Read the expanded notes',{fontSize:23,color:C.teal,link:'https://bailiping.com/latent-field-tracking/study.html'}),
 ...panel('labs',646,398,562,243,'INTERACTIVE EQUATIONS','',{size:23,fill:C.paper}),
 ...[['covariance','Lab 1 · Locate a second source'],['learning','Lab 2 · Track and learn']].map(([lab,title],i)=>text('lab-link-'+lab,668,466+i*64,518,44,title,{fontSize:23,color:C.teal,link:lab+'-setup'}))
],'The equations, figure numbers and selected benchmark values refer to the first preprint version. The two interactive examples use synthetic data to isolate covariance and learning. They neither train the full neural tracker nor reproduce the reported benchmark runs.',[cite('Primary paper'),link('Abstract and version history','https://arxiv.org/abs/2610.38898')]);

// Derive page links after both intro/live pairs have their final indices.
const page=n=>String(n).padStart(2,'0');
const index=slides.find(s=>s.id==='contents').elements;
const chapters=[
 ['measurement-representation','Choose a representation','What a detector can discard'],
 ['signal-model','Build an array model','Geometry, amplitudes and noise'],
 ['covariance-setup','Locate a source','Compare the three bearing scans'],
 ['latent-field','Define the field','Context and conditional power'],
 ['flow-map','Transform a density','Sampling and the Jacobian'],
 ['online-loop','Alternate two updates','From particle beliefs to a prior'],
 ['learning-objective','Weight the evidence','How existence enters the objective'],
 ['learning-setup','Track and learn','Compare fixed and adaptive filters'],
 ['efficient-likelihood','Reduce the matrix size','Low rank and storage cost'],
 ['radar-setting','Read the radar results','Simulation, UWCR and runtime'],
 ['acoustic-results','Check the acoustic results','SWellEx-96 and a controlled simulation'],
 ['references','Read the paper','Figures, tables and related lessons']
];
chapters.forEach(([target,name,detail],i)=>{
 const x=i<6?72:651,y=182+(i%6)*76;
 const number=slides.findIndex(s=>s.id===target)+1;
 const demo=labs.findIndex(l=>l.introSlide===target);
 index.push({...box('sep-'+i,x,y,557,1,C.line),radius:0,strokeWidth:0},
   text('page-'+i,x+3,y+17,53,28,page(number),{link:target,fontFamily:mono,fontSize:15,fontWeight:700,color:C.rust}),
   text('route-'+i+'-label',x+60,y+10,383,33,name,{fontSize:21,fontWeight:650,link:target}),
   text('route-'+i+'-body',x+60,y+41,458,28,detail,{fontSize:16,color:C.muted,link:target}));
 if(demo!==-1)index.push(text('demo-'+i,x+437,y+19,114,23,`LAB ${page(demo+1)} →`,{fontSize:11,fontWeight:800,fontFamily:mono,align:'right',color:C.teal,link:target}));
});
slides[0].elements.push(text('count',74,596,625,23,`${slides.length} SLIDES · ${labs.length} LIVE LABS · ARROW KEYS TO ADVANCE`,{fontFamily:mono,fontWeight:800,fontSize:11,color:C.teal,letterSpacing:.8}));
slides.forEach((s,i)=>{
 s.elements.push(text('number',940,684,82,20,`${page(i+1)} / ${slides.length}`,{fontSize:10,fontFamily:mono,color:C.muted,align:'center'}));
 if(s.id!=='references')s.elements.push(text('extension',1032,7,176,21,'EXTENSIONS →',{fontFamily:mono,fontSize:11,color:C.teal,align:'right',link:'references'}));
});
for(const l of labs)l.slideIndex=slides.findIndex(s=>s.id===l.slide);
export const deck={format:'bento/slides',version:1,docId:'latent-field-tracking',title:'Learning Latent Fields in Multiobject Tracking',readonly:true,meta:{author:'Bai Liping',subject:'Raw complex measurements, Bayesian multiobject tracking and online conditional power-density learning',company:'bailiping.com',source:'https://bailiping.com/latent-field-tracking/'},size:{width:1280,height:720},theme:{background:C.bg,color:C.ink,accent:C.teal,fontFamily:serif},slides};
export const inlineLiveMap=labs;
