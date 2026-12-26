/** Original teaching content; same 1280×720 Bento schema as the other Random Thoughts decks. */
const C={paper:'#F7F5EF',panel:'#FFFEFB',ink:'#203129',muted:'#66756E',rule:'#D8DED7',green:'#2F6B4F',soft:'#E7F0EA',rust:'#A94F2A'};
const sans="Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif",serif="Georgia, 'Times New Roman', serif",mono="Consolas, monospace",r=String.raw;
// Bento parses element HTML, so a bare < in LaTeX would be read as a tag and swallow the formula.
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const I=s=>`<span class="math-tex math-inline">\\(${esc(s)}\\)</span>`,D=s=>`<span class="math-tex math-display">\\[${esc(s)}\\]</span>`;
const T=(id,x,y,w,h,html,size=20,o={})=>({id,type:'text',x,y,w,h,html,fontSize:size,fontFamily:sans,fontWeight:400,color:C.ink,lineHeight:1.35,align:'left',valign:'top',rotation:0,opacity:1,...o});
const R=(id,x,y,w,h,fill=C.panel)=>({id,type:'shape',shape:'rect',x,y,w,h,fill,stroke:C.rule,strokeWidth:1,radius:13,rotation:0,opacity:1});
const E=(id,x,y,w,h,tex,size=26)=>T(id,x,y,w,h,D(tex),size,{align:'center',valign:'middle'});
const box=(id,x,y,w,h,label,body,size=20,fill=C.panel)=>[R(id+'-bg',x,y,w,h,fill),T(id+'-label',x+22,y+17,w-44,26,label,12,{fontFamily:mono,fontWeight:800,color:C.green}),T(id+'-body',x+22,y+59,w-44,h-76,body,size)];
// Lay out a small table as positioned cells, because Bento strips <table> markup from text elements.
// Takes an id prefix, the table box, the header labels, the body rows (strings) and the index of the highlighted column;
// returns the Bento elements: the column highlight, a rule above each body row, and one text cell per entry.
const grid=(id,x,y,w,h,head,rows,mark)=>{const cw=w/head.length,hh=56,rh=(h-hh)/rows.length;
 const cell=(key,c,top,height,html,o)=>T(id+'-'+key,x+c*cw,top,cw,height,html,23,{align:'center',valign:'middle',...o});
 return [{...R(id+'-mark',x+mark*cw,y,cw,h,C.soft),stroke:'none',strokeWidth:0,radius:0},
  ...rows.map((_,r)=>({...R(id+'-rule'+r,x,y+hh+r*rh,w,1,C.rule),stroke:'none',strokeWidth:0,radius:0})),
  ...head.map((label,c)=>cell('h'+c,c,y,hh,label,{fontWeight:700})),
  ...rows.flatMap((row,r)=>row.map((value,c)=>cell('r'+r+'c'+c,c,y+hh+r*rh,rh,value)))];};
const call=s=>[R('take-bg',72,585,1136,53,C.soft),T('take',92,599,1096,29,s,16,{color:C.green,fontWeight:600})];
export const refs={
 density:{label:'Piech · continuous distributions',url:'https://chrispiech.github.io/probabilityForComputerScientists/en/part2/continuous/',title:'Chris Piech, Stanford University. Probability for Computer Scientists: Continuous Distribution.'},
 mle:{label:'Piech · maximum likelihood',url:'https://chrispiech.github.io/probabilityForComputerScientists/en/part5/mle/',title:'Chris Piech, Stanford University. Probability for Computer Scientists: Maximum Likelihood Estimation.'},
 bayes:{label:'Piech · MAP and priors',url:'https://chrispiech.github.io/probabilityForComputerScientists/en/part5/map/',title:'Chris Piech, Stanford University. Probability for Computer Scientists: Maximum A Posteriori.'},
 transform:{label:'Stan · change of variables',url:'https://mc-stan.org/docs/stan-users-guide/reparameterization.html',title:'Stan Development Team. Stan User’s Guide: Reparameterization and Change of Variables.'},
 fusion:{label:'Wu et al. · shared priors',url:'https://arxiv.org/abs/2212.07311',title:'Peng Wu, Tales Imbiriba, Víctor Elvira & Pau Closas. Bayesian Data Fusion With Shared Priors. IEEE Transactions on Signal Processing 72, 275–288 (2024); arXiv:2212.07311.'}
};
const slides=[],live=[];
function add(id,section,title,sub,content,sources=[],notes=''){
 slides.push({id,background:C.paper,transition:slides.length?'morph':'none',notes:[notes||sub,sources.map(k=>refs[k].title+' '+refs[k].url).join('\n')].filter(Boolean).join('\n\n'),elements:[
 T('eyebrow',72,35,1136,23,'RANDOM THOUGHTS / '+section.toUpperCase(),11,{fontFamily:mono,color:C.rust,fontWeight:800,letterSpacing:1.3}),
 T('heading',72,69,1136,59,title,38,{fontFamily:serif,fontWeight:700,lineHeight:1.1}),
 T('subtitle',74,133,1132,42,sub,17,{color:C.muted}),...content,
 ...sources.map((k,i)=>T('ref-'+k,74+365*i,650,350,20,refs[k].label+' ↗',10,{color:C.muted,link:refs[k].url})),
 R('footer-rule',72,672,1136,1,C.rule),T('footer-brand',74,689,500,18,'BAI LIPING · RANDOM THOUGHTS',10,{color:C.muted,fontFamily:mono,link:'https://bailiping.com/random-thoughts/'}),
 T('footer-map',1017,688,191,20,'CONTENTS ↗',11,{fontFamily:mono,align:'right',color:C.green,link:'map'})]});
}
function two(id,section,title,sub,lTitle,lBody,rTitle,rBody,take,sources=[],notes=''){
 add(id,section,title,sub,[...box('a',72,187,552,373,lTitle,lBody),...box('b',646,187,562,373,rTitle,rBody),...call(take)],sources,notes);
}
function eq(id,section,title,sub,tex,lTitle,lBody,rTitle,rBody,sources=[],notes=''){
 add(id,section,title,sub,[R('eq-bg',72,188,1136,137,C.soft),E('eq',94,203,1092,107,tex,25),...box('a',72,346,552,288,lTitle,lBody,19),...box('b',646,346,562,288,rTitle,rBody,19)],sources,notes);
}
function lab(id,sub,demo,notes){
 const intro=slides.at(-1),title=intro.elements.find(e=>e.id==='heading').html;
 add(id,'live experiment',title,sub,[R('lab-bg',72,185,1136,450)],demo==='prior'?['bayes']:['mle'],notes);
 slides.at(-1).elements.push({id:'fallback',type:'image',x:74,y:186,w:1132,h:448,src:'./fallback/'+demo+'.png',alt:sub,fit:'contain'},{id:'live-demo-mount',type:'shape',shape:'rect',x:74,y:186,w:1132,h:448,fill:'transparent',stroke:'transparent',strokeWidth:0,opacity:0});
 live.push({slide:id,introSlide:slides.at(-2).id,slideIndex:slides.length-1,inline:true,layout:'region',bounds:{x:74,y:186,width:1132,height:448},sandbox:'allow-scripts',src:'./live/?demo='+demo+'&embed=region',source:'./live/?demo='+demo,title,hideSource:true,readyMessage:true,unloadWhenHidden:true});
}
add('overview','a probability primer','Likelihood & Density','Seven heads in ten flips. How much does that tell us about the coin?',[
 T('hero',75,204,700,140,'Which quantity<br>are we varying?',54,{fontFamily:serif,fontWeight:700,lineHeight:1.05}),
 T('hero-eq',78,370,645,86,'Read '+I(r`f(y\mid\theta)`)+ ' as a model for future data or as a way to compare possible causes of the data we saw.',23,{color:C.muted}),
 ...[['01','Possible data','density'],['02','Candidate parameters','likelihood'],['03','Posterior beliefs','bayes']].flatMap(([n,s,link],i)=>[R('cover-'+i,72+i*231,493,219,90,i===1?C.soft:C.panel),T('covertext-'+i,87+i*231,509,196,61,n+'<br><b>'+s+' ↗</b>',16,{link})]),
 R('route',787,202,421,381),
 T('route-label',815,229,348,30,'EXPERIMENTS',13,{fontFamily:mono,color:C.rust,fontWeight:700}),
 ...[['Count heads','coin'],['Change sensor gain','gaussian'],['Compare two priors','beta']].map(([label,link],i)=>T('route-'+i,815,282+69*i,360,46,label+' ↗',22,{fontWeight:600,link})),
 T('route-summary',815,514,350,42,'Check your understanding ↗',18,{color:C.green,link:'check'}),
 T('guide',78,606,1080,26,'',13,{fontFamily:mono,color:C.green,fontWeight:700})
],['density','mle','bayes'],'Y denotes a random observation and y its realized value. The unknown θ is the chance of heads. Ask which quantity varies in each plot before interpreting the height.');
add('map','contents','Three ways to read the coin experiment','Choose a question to follow the data from a prediction to a posterior.',[
 ...[['01 · DENSITY','Which counts are likely?','Fix the coin bias and consider every possible head count.','density'],['02 · LIKELIHOOD','Which bias fits seven heads?','Fix the observed count and compare candidate biases.','likelihood'],['03 · POSTERIOR','How does a prior affect the answer?','Combine the evidence with two different beliefs about the coin.','bayes'],['04 · SENSOR FUSION','Can we multiply two posteriors?','Count a shared prior once when combining independent evidence.','fusion']].flatMap(([a,b,c,link],i)=>box('map-'+i,72+(i%2)*576,187+Math.floor(i/2)*205,560,188,a,'<b>'+b+' ↗</b><br><br>'+c,18).map(e=>e.type==='text'?{...e,link}:e)),
 T('appendix-link',80,612,1110,27,'Further examples · Coordinate changes and normalization ↗',16,{color:C.green,link:'transform'})
],['density','mle','bayes'],'The coin example returns in each section. The Gaussian sensor shows why a likelihood may have any positive area.');
eq('density','01 · probability density','Area under a density gives probability.','Fix the parameter and choose an interval of possible measurements.',
 r`\Pr_\theta(a\le Y\le b)=\int_a^b f(y\mid\theta)\,dy,\qquad \int_{\mathbb R} f(y\mid\theta)\,dy=1`,
 'INTERVAL PROBABILITY',`An exact value has probability zero for a continuous density.<br><br>Where the density is nearly constant, multiply its height by the interval width to approximate the probability.`,
 'HEIGHTS CAN EXCEED ONE',`${I(r`Y\sim\mathrm{Uniform}(0,0.2)`)} has density 5 inside its support.<br><br>${I(r`\Pr(0.05\le Y\le0.10)=5(0.05)=0.25`)}.<br><br>A width of 0.05 captures a quarter of the mass.`,['density'],
 'A nonnegative Lebesgue density integrates to one. Under an absolutely continuous model P(Y=y)=0 for each exact y. The small-bin approximation assumes local regularity; finite-resolution observations can instead be modeled by their bin probabilities.');
two('discrete','01 · discrete versus continuous','Counts and continuous measurements','Sum probability masses for counts. Integrate a density for measurements.',
 'COIN FLIPS · DISCRETE MASS',`${I(r`K\sim\mathrm{Binomial}(n,\theta)`)}<br><br>${I(r`\Pr(K=k\mid\theta)=\binom nk\theta^k(1-\theta)^{n-k}`)}<br><br>${I(r`\sum_{k=0}^{n}\Pr(K=k\mid\theta)=1`)}.<br><br>An exact count can have positive probability.`,
 'SENSOR · CONTINUOUS DENSITY',`${I(r`Y\mid\theta\sim\mathcal N(\theta,\sigma^2)`)}<br><br>${I(r`\int f(y\mid\theta)\,dy=1`)}.<br><br>For a sensor reading in meters, the density has units of inverse meters.<br><br>Integrating over meters gives a unitless probability.`,
 'Hold the observation fixed. Either expression now compares candidate parameters.',['density','mle']);
eq('likelihood','02 · the central distinction','The likelihood holds the data fixed.','The same function answers two questions. The horizontal axis tells you which one.',
 r`\underbrace{y\mapsto f(y\mid\theta_0)}_{\text{density in data}}\qquad\qquad\underbrace{\theta\mapsto L(\theta;y_{\rm obs})=f(y_{\rm obs}\mid\theta)}_{\text{likelihood in parameter}}`,
 'DENSITY QUESTION','Which readings could this sensor produce at a known temperature?<br><br>Integrate over all possible readings and the area is one.',
 'LIKELIHOOD QUESTION','Which temperatures best explain the reading we observed?<br><br>Compare the heights at candidate temperatures. Their area can differ from one.',['mle'],
 'L(theta;y) is not p(theta|y). The semicolon emphasizes that y is fixed. In a frequentist model f_theta(y) is also valid notation; writing a conditional does not by itself give theta a prior distribution. A likelihood can accidentally have unit integral in a particular coordinate without automatically becoming a posterior.');
add('coin-table','02 · a finite view','Two flips give three possible counts.',`Flip a coin twice independently. Each flip has probability ${I(r`\theta`)} of heads. The count ${I('K')} can be 0, 1 or 2.`,[
 R('table-bg',72,187,686,374),
 ...grid('table',100,207,630,329,['θ','K = 0','K = 1','K = 2'],[[.2,.64,.32,.04],[.5,.25,.50,.25],[.8,.04,.32,.64]].map(row=>row.map(x=>x.toFixed(2))),3),
 ...box('table-explain',784,187,424,374,'NOW OBSERVE K = 2','Read across a row for the three count probabilities. They sum to 1.<br><br>Read down the shaded column for the likelihoods of two heads.<br><br>They sum to 0.93. The coin with an 80% chance of heads fits best among these three.',20),
 ...call('With equal prior mass on these three candidates, divide each shaded entry by 0.93 to get its posterior probability.')
],['mle','bayes'],'The table lists only three possible parameter values, not a prior distribution. If the parameter space is restricted to these three candidates with equal prior mass, the posterior is (4,25,64)/93. A continuous uniform prior on [0,1] is a different model.');
eq('coin','02 · coin example','Which coin best fits seven heads?','In ten independent flips, 120 different sequences give exactly seven heads.',
 r`L(\theta;7)=120\theta^7(1-\theta)^3,\quad \widehat\theta_{\rm ML}=0.7,\quad \int_0^1 L(\theta;7)\,d\theta=\frac1{11}`,
 'WHERE THE PEAK COMES FROM',`${I(r`\ell(\theta)=\log120+7\log\theta+3\log(1-\theta)`)}.<br><br>Set ${I(r`\ell'(\theta)=7/\theta-3/(1-\theta)=0`)}.<br><br>The derivative changes from positive to negative at 0.7.`,
 'AT THE PEAK','A fair coin gives exactly seven heads about <b>11.7%</b> of the time.<br><br>A coin with a 70% chance of heads gives that count about <b>26.7%</b> of the time. This is the highest probability any coin assigns to this count.',['mle'],
 'Integral: binom(10,7) B(8,4)=120·7!·3!/11!=1/11. The likelihood for one particular ordered 7-head, 3-tail sequence omits 120; it has the same shape but a different scale.');
lab('coin-lab',`Set ${I(r`\theta=0.7`)}. Both dots rise from 0.117 to 0.267. Then change the observed count and find the new peak.`,'coin',
 'The two dots evaluate the same binomial mass. Moving the candidate changes the entire count distribution and the point on the fixed likelihood curve. Changing the count selects a new likelihood. Its maximum occurs at k/n, including 0 or 1.');
eq('gaussian','02 · a Gaussian sensor','Sensor gain changes the likelihood width.',`The sensor reports ${I(r`Y=b\theta+\varepsilon`)} with known gain ${I('b>0')} and Gaussian noise ${I(r`\varepsilon\sim\mathcal N(0,\sigma^2)`)}, ${I(r`\sigma>0`)}.`,
 r`f(y\mid\theta)=\frac{1}{\sqrt{2\pi}\sigma}e^{-\frac{(y-b\theta)^2}{2\sigma^2}},\qquad \int f(y\mid\theta)dy=1,\quad\int L(\theta;y)d\theta=\frac1b`,
 'VARY THE MEASUREMENT',`Hold the state fixed. The predicted reading has mean ${I(r`b\theta`)} and standard deviation ${I(r`\sigma`)}.<br><br>Doubling the gain doubles the mean. The noise level stays fixed.`,
 'VARY THE STATE',`Hold the reading fixed. The likelihood peaks at ${I('y/b')} and has Gaussian width ${I(r`\sigma/b`)}.<br><br>Doubling the gain halves both the width and the area under the likelihood.`,['density','mle'],
 'Substitute u=(y−bθ)/σ and use dθ=−(σ/b)du and reverse the integration limits. For b<0 the integral is 1/|b|; for b=0 the likelihood is constant in theta and has infinite integral over R. A flat prior in theta yields a normalized Gaussian posterior for b nonzero, but the prior choice must be stated.');
lab('gaussian-lab','Set gain to 1, then back to 2. Compare the widths and check which area still equals one.','gaussian',
 'The sampling density has width 0.7 at either gain. At gain 2 the likelihood width is 0.35 and its area is 0.5. Both dots evaluate the same data density. The numerical areas cover the full real line.');
eq('ratios','02 · relative evidence','A likelihood ratio updates prior odds.','Suppose the coin has either a 70% or a 50% chance of heads. Give both hypotheses positive prior mass.',
 r`\underbrace{\frac{\Pr(H_a\mid y)}{\Pr(H_b\mid y)}}_{\text{posterior odds}}=\underbrace{\frac{L(0.7;y)}{L(0.5;y)}}_{\text{likelihood ratio}}\times\underbrace{\frac{\Pr(H_a)}{\Pr(H_b)}}_{\text{prior odds}}`,
 'SEVEN HEADS IN TEN FLIPS',`Let ${I(r`H_a`)} denote the 70% coin and ${I(r`H_b`)} the fair coin.<br><br>Seven heads are about ${I(r`0.267/0.117\approx2.28`)} times as likely under the 70% coin.`,
 'TWO STARTING POINTS','With equal prior odds, the posterior chance of the 70% coin is about <b>69.5%</b>.<br><br>With prior odds of 1 to 9, that chance rises from 10% to only <b>20.2%</b>.',['mle','bayes'],
 'Posterior-odds formula here is for discrete candidate hypotheses of positive prior mass. For continuous theta, compare posterior densities at points, not probabilities of singleton points. The numerical likelihood ratio is (0.7/0.5)^7(0.3/0.5)^3=2.2769316864.');
eq('constants','02 · scale and log likelihood','Which factors can we drop?','For a fixed dataset, a positive factor cancels in a likelihood ratio if it is the same for every candidate.',
 r`\widetilde L(\theta;y)=c(y)L(\theta;y),\ c(y)>0\quad\Longrightarrow\quad \frac{\widetilde L(\theta_a;y)}{\widetilde L(\theta_b;y)}=\frac{L(\theta_a;y)}{L(\theta_b;y)}`,
 'THE COIN COEFFICIENT','Counting seven heads gives a factor of 120. It cancels when comparing coins.<br><br>Dropping it preserves the maximum and the normalized posterior under a fixed prior.',
 'THE GAUSSIAN SCALE',`When we fit the noise level ${I(r`\sigma`)}, the factor ${I(r`1/\sigma`)} varies with the candidate. Keep it.<br><br>For absolute probabilities or model evidence, restore all required constants.`,['mle'],
 'Do not discard parameter-dependent support indicators either. Example: Uniform(0,theta) likelihood is theta^(−n) times 1{theta>=max y_i} for nonnegative data; that indicator changes the feasible parameter values. A density need not integrate to one after arbitrary rescaling, although the rescaled likelihood is equivalent for within-model parameter inference.');
eq('bayes','03 · posterior density','Bayes’ rule combines a prior with the likelihood.','Weight each candidate by how well it predicts the observation, then normalize over the parameter.',
 r`\pi(\theta\mid y)=\frac{L(\theta;y)\pi(\theta)}{m(y)},\qquad m(y)=\int L(u;y)\pi(u)\,du`,
 'WEIGHT',`The prior ${I(r`\pi(\theta)`)} describes uncertainty before seeing these data.<br><br>Multiply it by the likelihood ${I(r`L(\theta;y)`)} to give more weight to candidates that fit well.`,
 'NORMALIZE',`The evidence ${I('m(y)')} is the prior predictive mass or density of the observed data.<br><br>If ${I(r`0<m(y)<\infty`)}, dividing by it gives ${I(r`\int\pi(\theta\mid y)\,d\theta=1`)}.`,['bayes'],
 'For continuous observations, m(y) is a density value, not P(Y=y). For a discrete parameter space replace the parameter integral by a sum. Assume compatible dominating measures and a proper prior unless an improper-prior calculation is explicitly justified.');
eq('beta','03 · conjugate example','How much does the prior pull the estimate?','Both priors have mean 0.5. Add seven heads to the first shape parameter and three tails to the second.',
 r`\theta\sim\mathrm{Beta}(\alpha,\beta),\quad K\mid\theta\sim\mathrm{Binomial}(n,\theta) \quad\Longrightarrow\quad \theta\mid K=k\sim\mathrm{Beta}(\alpha+k,\beta+n-k)`,
 'UNIFORM PRIOR · BETA(1, 1)',`After ten flips, the posterior is ${I(r`\mathrm{Beta}(8,4)`)}.<br><br>Its peak is at ${I('0.7')}.<br><br>Its mean is ${I(r`8/12\approx0.667`)}.`,
 'MORE CONCENTRATED PRIOR · BETA(10, 10)',`The same data give ${I(r`\mathrm{Beta}(17,13)`)}.<br><br>Its peak moves to ${I(r`16/28\approx0.571`)}.<br><br>Its mean is ${I(r`17/30\approx0.567`)}.`,['bayes'],
 'Beta(a,b) density is theta^(a−1)(1−theta)^(b−1)/B(a,b), for theta in (0,1). Parameters alpha,beta>0. Mean=a/(a+b); unique interior mode=(a−1)/(a+b−2) requires a,b>1. All posterior examples here have an interior mode.');
lab('prior-lab','Choose Beta(10, 10). The posterior mean moves toward 0.5. Check that the middle curve stays fixed.','prior',
 'The prior mean stays at 0.5. A more concentrated prior moves the posterior mean from 0.667 to 0.567. The evidence changes because it averages the same likelihood under a new prior.');
eq('estimates','03 · density versus point estimate','Two peaks and a posterior mean','Maximum likelihood (MLE) and maximum a posteriori (MAP) select peaks. A posterior mean averages all candidates.',
 r`\widehat\theta_{\rm ML}\in\arg\max_\theta L(\theta;y),\qquad \widehat\theta_{\rm MAP}\in\arg\max_\theta \pi(\theta\mid y),\qquad \widehat\theta_{\rm mean}=\int\theta\pi(\theta\mid y)d\theta`,
 'SEVEN HEADS · BETA(10, 10) PRIOR','The likelihood peaks at <b>0.700</b> (MLE).<br><br>The posterior peaks at <b>0.571</b> (MAP).<br><br>The posterior mean is <b>0.567</b>.',
 'CHOOSING UNDER SQUARED ERROR',`For a proposed estimate ${I('a')},<br><br>${I(r`\mathbb E[(\Theta-a)^2\mid y]=\operatorname{Var}(\Theta\mid y)+(a-\mathbb E[\Theta\mid y])^2`)}.<br><br>With a finite second moment, the posterior mean minimizes this expected loss.`,['mle','bayes'],
 'This is a loss-specific Bayes action, not a universal best estimate. A continuous MAP is not generally invariant under smooth reparameterization, whereas MLE maximizers map equivariantly under a bijection when no parameter Jacobian is introduced. An estimator’s sampling properties require separate analysis.');
eq('independence','04 · repeated evidence','When can we multiply likelihoods?','The product below assumes the observations are jointly independent given the parameter.',
 r`L(\theta;y_{1:n})=f(y_{1:n}\mid\theta)=\prod_{i=1}^{n}f_i(y_i\mid\theta)`,
 'GAUSSIAN REPEATS · KNOWN VARIANCE',`${I(r`Y_i\mid\theta\sim\mathcal N(\theta,\sigma^2)`)} independently.<br><br>${I(r`\sum_i(y_i-\theta)^2=\sum_i(y_i-\bar y)^2+n(\theta-\bar y)^2`)}.<br><br>The likelihood peaks at ${I(r`\bar y`)} and its Gaussian-kernel width is ${I(r`\sigma/\sqrt n`)}.`,
 'A DUPLICATE READING','Four independent readings halve the likelihood width.<br><br>Copying one reading four times leaves its information unchanged. For dependent readings use their joint model.',['mle','fusion'],
 'Joint conditional independence, not merely pairwise independence, is needed for a full product over n>2. The general chain rule is f(y1:n|theta)=product_i f(yi|y1:i−1,theta). The Gaussian kernel width is not automatically a posterior standard deviation for arbitrary priors.');
eq('fusion','04 · density fusion','Count a shared prior once.','Each sensor has already used the prior in its own update. Multiplying the posteriors repeats that prior.',
 r`p_i(\theta)\propto\pi_0(\theta)L_i(\theta)\quad\Longrightarrow\quad p_F(\theta)\propto\pi_0(\theta)\prod_i L_i(\theta)\propto\frac{\prod_i p_i(\theta)}{\pi_0(\theta)^{M-1}}`,
 'ASSUMPTIONS',`All ${I('M')} sensors use the same prior. Their private data are jointly independent given ${I(r`\theta`)}.<br><br>Apply the correction where the prior is positive, then normalize.`,
 'TWO SENSORS · UNIT VARIANCES','Start with a Gaussian prior of variance 1. Each sensor measures the state with independent Gaussian noise of variance 1.<br><br>Correct posterior variance is <b>1/3</b>. Multiplying the two local posteriors gives <b>1/4</b>.',['fusion'],
 'More shared information than the initial prior, such as shared measurements or recirculated messages, requires accounting for the actual common information. The displayed power of pi0 is not valid for arbitrary overlapping data histories. Related deck: ../multidensity-fusion/.');
eq('tracking','04 · state estimation','What can one sensor leave unknown?',`A tracker predicts the state ${I('x')} and receives a reading ${I('z')}. The measurement model is normalized over readings.`,
 r`g(z\mid x)=\mathcal N(z;Hx,R),\qquad p(x\mid z)\propto g(z\mid x)p^-(x)`,
 'A LIKELIHOOD MAY HAVE AN INFINITE AREA',`Let ${I(r`x=(x_1,x_2)`)} and ${I(r`z=x_1+v`)}.<br><br>${I(r`g(z\mid x)=\mathcal N(z;x_1,R)`)} is constant in ${I(r`x_2`)}.<br><br>${I(r`\int_{\mathbb R^2}g(z\mid x)\,dx=\infty`)}.<br>The sensor alone leaves one direction unconstrained.`,
 'THE PRIOR PROVIDES MISSING STRUCTURE','A proper prior on both components gives a proper posterior here.<br><br>With positive definite Gaussian prior and noise covariances, the precision becomes<br><br>'+I(r`P_+^{-1}=P_-^{-1}+H^{\mathsf T}R^{-1}H`),['mle','bayes'],
 'Assume R is positive definite and known, and Pminus is positive definite for the inverse form. g is normalized over measurement space z for each fixed x. Under a fixed finite-variance Gaussian sensor, the likelihood is positive and bounded, so a proper prior gives finite positive evidence.');
eq('transform','deeper check · coordinates','Changing the parameter scale',`Keep the data fixed. Use a smooth, invertible change of coordinates ${I(r`\phi=g(\theta)`)} with a smooth inverse.`,
 r`L_\phi(\phi;y)=L_\theta(g^{-1}(\phi);y),\qquad \pi_\phi(\phi\mid y)=\pi_\theta(g^{-1}(\phi)\mid y)\left|\frac{d\theta}{d\phi}\right|`,
 'LIKELIHOOD · MATCH THE SAME COIN',`Express the chance of heads as a percentage, ${I(r`\phi=100\theta`)}.<br><br>The coins labeled 0.7 and 70% are identical. Their likelihood values agree.`,
 'POSTERIOR · PRESERVE MASS',`An interval 0.01 wide becomes one percentage point wide.<br><br>Its probability stays the same. The density per percentage point is ${I('1/100')} of the original density.`,['transform','mle'],
 'For a parameter-independent invertible DATA transformation z=h(y), the sampling density does acquire |dy/dz|. At fixed observed data this is independent of theta, so likelihood ratios are unchanged. For vector parameters use the absolute determinant of the Jacobian. Distinguish this from reparameterizing theta.');
two('normalization','deeper check · priors','Why not just normalize the likelihood?','The integral depends on the parameter scale. In some coordinates it can even diverge.',
 'WHEN THE INTEGRAL IS FINITE',`${I(r`q(\theta)=L(\theta;y)/\int L(u;y)du`)}<br><br>This defines a density relative to dθ.<br><br>It agrees with a formal flat-prior posterior in <b>that coordinate</b>, when the posterior is proper.<br><br>A flat prior in θ is not generally flat in g(θ).`,
 'WHEN THE INTEGRAL DIVERGES',`For one exponential observation ${I("y>0")} with unknown scale ${I("s>0")},<br><br>${I(r`L(s;y)=s^{-1}e^{-y/s}`)}.<br><br>As s grows, ${I(r`L(s;y)\sim1/s`)}. Its integral over s diverges.<br><br>There is no normalized likelihood in ds here.`,
 'A flat prior on the scale and a flat prior on its reciprocal describe different beliefs.',['transform','bayes'],
 'For the exponential example the MLE s=y still exists. With rate lambda=1/s, L(lambda;y)=lambda exp(−lambda y) has integral 1/y², which is finite. Normalizing in ds and in dlambda is not a parameterization-invariant prescription. A constant prior over R or R+ is improper, and evidence-based model comparison is not defined by its unspecified scaling.');
add('summary','takeaway','Which quantity varies?','Check the horizontal axis before you interpret a curve or integrate it.',[
 ...[['SAMPLING DENSITY',r`y\mapsto f(y\mid\theta)`,'Fix the model. Areas give probabilities of future observations.'],['LIKELIHOOD',r`\theta\mapsto f(y_{\rm obs}\mid\theta)`,'Fix the observation. Compare how well candidates fit it.'],['POSTERIOR DENSITY',r`\theta\mapsto\pi(\theta\mid y)`,'Update a prior. Areas give probabilities of parameter ranges.']].flatMap(([a,b,c],i)=>[R('row-'+i,72,187+i*123,1136,106,i===1?C.soft:C.panel),T('rowlabel-'+i,94,205+i*123,280,64,a,14,{fontFamily:mono,color:C.green,fontWeight:800}),E('roweq-'+i,370,204+i*123,320,69,b,24),T('rowbody-'+i,737,206+i*123,443,64,c,19)]),
 ...call('For seven heads in ten flips, the best fit is 0.7. The posterior mean also depends on the prior.')
],['density','mle','bayes']);
two('check','test your understanding','Four checks on the model','Cover the answers and explain which quantity is being normalized in each case.',
 'QUESTIONS','1. Can a Gaussian density value exceed 1?<br><br>2. If L(θ; y) integrates to 1, is it automatically the posterior?<br><br>3. Should an unknown Gaussian σ keep its 1/σ factor?<br><br>4. May two local posteriors always be multiplied?',
 'ANSWERS','1. Yes. A density height is not a probability.<br><br>2. No. A posterior also requires a prior model and a parameter measure.<br><br>3. Yes. The factor varies with the parameter being fitted.<br><br>4. No. Shared prior and shared evidence must be accounted for.',
 'A shared prior counts once even when several independent sensors update it.',['density','mle','fusion'],
 'Example for question 1: Normal(0,0.1²) has density about 3.989 at zero. For question 2 the function might coincide with a posterior under a stated flat prior, but unit integral alone does not identify that model.');
eq('variance','appendix · a useful warning','Why the Gaussian normalizer matters',`Assume independent Gaussian observations with known mean ${I(r`\mu`)} and unknown variance ${I(r`v=\sigma^2>0`)}.`,
 r`\ell(v)=-\frac n2\log(2\pi v)-\frac{S}{2v},\quad S=\sum_i(y_i-\mu)^2>0,\quad \widehat v=\frac Sn`,
 'WITH THE NORMALIZER',`${I(r`\ell'(v)=-n/(2v)+S/(2v^2)`)}.<br><br>It is positive below S/n and negative above S/n.<br><br>The likelihood trades residual size against the spread of the predictive distribution.`,
 'WITHOUT THE NORMALIZER',`Keeping only ${I(r`-S/(2v)`)} makes the objective increase as v grows.<br><br>The resulting supremum is approached at ${I(r`v\to\infty`)}—a different, incorrect fitting problem.<br><br>“Constant” always means independent of <b>every fitted parameter</b>.`,['mle'],
 'If S=0, the Gaussian likelihood is unbounded as v approaches zero, so no finite positive-variance maximum exists. That boundary case is deliberately excluded from the displayed derivation. If the mean is estimated too, replace it by the sample mean before solving for v.');
add('references','sources and reproducibility','References and worked examples','The first three readings cover probability and estimation. The last two cover transformations and sensor fusion.',[
 ...Object.entries(refs).map(([k,v],i)=>[R('refbox-'+k,72,187+i*85,1136,73),T('refnum-'+k,93,207+i*85,40,30,String(i+1).padStart(2,'0'),15,{fontFamily:mono,color:C.green}),T('reftext-'+k,150,201+i*85,1028,53,v.title+' ↗',16,{link:v.url})]).flat()
],[],
 'For shared priors, compare the paper’s conditionally independent likelihood construction with the two-sensor calculation. For coordinate changes, check which variable carries probability mass.');
slides[0].elements.find(e=>e.id==='guide').html=`${slides.length} SLIDES · ${live.length} LIVE EXPERIMENTS · USE THE ARROW KEYS TO ADVANCE`;
for(const [i,s] of slides.entries()){
 s.elements.unshift({...R('progress-bg',0,0,1280,4,C.rule),strokeWidth:0,radius:0},{...R('progress',0,0,1280*(i+1)/slides.length,4,C.green),strokeWidth:0,radius:0});
 s.elements.push(T('footer-page',930,688,86,20,`${String(i+1).padStart(2,'0')} / ${slides.length}`,11,{fontFamily:mono,color:C.muted,align:'right'}));
}
export const deck={format:'bento/slides',version:1,docId:'likelihood-vs-density-bento',title:'Likelihood & Density',readonly:true,meta:{author:'Bai Liping',subject:'Likelihood versus density: definitions, inference, and sensor fusion',company:'bailiping.com'},size:{width:1280,height:720},theme:{background:C.paper,color:C.ink,accent:C.green,fontFamily:sans},slides};
export const inlineLiveMap=live;
