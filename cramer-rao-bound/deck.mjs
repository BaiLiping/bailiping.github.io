// Native Bento authoring. The guide supplies the shared headings, prompts and notes.
import fs from 'node:fs';
const root=new URL('./',import.meta.url);
const original=JSON.parse(fs.readFileSync(new URL('src/deck.json',root)));
const formulas=JSON.parse(fs.readFileSync(new URL('src/formula-svg.json',root)));
const tex=JSON.parse(fs.readFileSync(new URL('src/formulas.json',root)));
const C={paper:'#f7f5ef',ink:'#203129',muted:'#617067',rule:'#d8ded7',wash:'#e7f0ea',green:'#2f6b4f',blue:'#496e87',orange:'#a94f2a',purple:'#7854a3'};
const FONT="Inter, system-ui, -apple-system, 'Segoe UI', sans-serif";
const serif="Georgia, 'Times New Roman', serif", mono="Consolas, monospace";
const T=(id,x,y,w,h,html,size=22,color=C.ink,weight=400)=>({id,type:'text',x,y,w,h,html,fontSize:size,fontFamily:FONT,fontWeight:weight,color,align:'left',valign:'top',lineHeight:1.25,rotation:0,opacity:1});
const R=(id,x,y,w,h,fill=C.wash,radius=14)=>({id,type:'shape',shape:'rect',x,y,w,h,fill,stroke:'none',strokeWidth:0,radius,rotation:0,opacity:1});
const image=(id,svg,x,y,w,h,alt)=>({id,type:'image',src:'data:image/svg+xml;base64,'+Buffer.from(svg).toString('base64'),x,y,w,h,alt,fit:'contain',rotation:0,opacity:1});
const F=(name,x,y,w,h)=>image(name,formulas[name].replace(/style="[^"]*"/,'style="color:#203129"'),x,y,w,h,tex[name]);
const G=(name,x,y,w,h,alt)=>image(name,fs.readFileSync(new URL(`assets/${name}.svg`,root),'utf8'),x,y,w,h,alt);
const link=(label,href)=>`<a class="deck-link" href="${href}"><span>${label}</span><span aria-hidden="true"> →</span></a>`;
const L=(id,x,y,w,label,href)=>T(id,x,y,w,44,link(label,href),20,C.green,600);
const interactiveNote=()=>T('interactive-note',804,588,380,44,'Interactive controls in the HTML slides.',18,C.green,600);
const H=(id,x,y,w,text,color=C.green)=>T(id,x,y,w,34,text,24,color,700);
const B=(id,x,y,w,text,size=22)=>T(id,x,y,w,Math.min(111,680-y),text,size,C.muted);
const SOURCES={S1:'https://web.stanford.edu/class/archive/stats/stats200/stats200.1172/Lecture15.pdf',S2:'https://arxiv.org/abs/1705.01064',S3:'https://arxiv.org/abs/1006.0888',S4:'https://web.stanford.edu/class/archive/stats/stats200/stats200.1172/Lecture14.pdf'};
function slide(id,body){
 const source=original.find(s=>s.id===id);
 const marker=id.endsWith('-lab')?[{...R('live-demo-mount',72,200,1136,446,'transparent',0),opacity:0}]:[];
 const kicker={...T('kicker',72,35,1136,23,source.section.toUpperCase(),11,C.orange,800),fontFamily:mono,letterSpacing:1.3};
 const title={...T('title',72,70,1136,58,source.title,38,C.ink,700),fontFamily:serif};
 return {id:'s-'+id,background:C.paper,transition:'none',notes:source.notes,elements:[
  kicker,title,T('subtitle',72,129,1136,44,source.subtitle,17,C.muted),
  ...body.map(e=>({...e,y:e.y-28})),...marker,
  R('rule',72,669,1136,1,C.rule,0),
  {...T('footer',72,684,445,20,'BAI LIPING · RANDOM THOUGHTS',10,C.muted,700),fontFamily:mono,link:'https://bailiping.com/random-thoughts/'},
  ...source.sources.map((key,i)=>T('source-'+key,573+55*i,683,48,22,link(key,SOURCES[key]),12,C.muted)),
  {...T('page',940,684,90,20,'{{page:2}} / {{pages:2}}',11,C.muted),fontFamily:mono},
  {...T('resources-link',1040,684,168,22,'RESOURCES ↗',11,C.green,700),align:'right',fontFamily:mono,link:'s-references'}
 ]};
}
export function build(){
 const s=[];
 s.push(slide('overview',[
  {...T('headline',76,225,560,152,'How small can<br>variance get?',58,C.green,700),fontFamily:serif,lineHeight:1.04},
  B('intro',78,385,555,'Each dot is an average of noisy readings. More readings give a tighter spread around the same true mean.',23),
  {...T('path',78,503,547,32,'23 SLIDES · 3 EXPERIMENTS',13,C.orange,700),fontFamily:mono},
  ...[['Averaging','experiment-intro'],['Bias','bias'],['Geometry','geometry-intro']].map(([label,id],i)=>({...T('intro-'+id,78+173*i,550,166,43,label+' ↗',19,C.green,700),link:'s-'+id})),
  L('guide',80,611,510,'Open the interactive guide','./guide/index.html'),
  G('hero',683,225,509,418,'Repeated sample means at n = 4, 16, and 64. Their spread decreases around the same true mean.')
 ]));
 s.push(slide('repeat',[
  ...[['01','One true value','The unknown θ stays fixed across trials.'],['02','New measurements','Each trial produces a fresh random dataset X.'],['03','A new estimate','Each trial gives one estimate. Their variance measures spread.']].flatMap(([n,h,b],i)=>[R('card'+i,72+386*i,244,364,207),T('n'+i,96+386*i,266,300,28,n,17,C.green,700),H('head'+i,96+386*i,310,315,h),B('body'+i,96+386*i,360,315,b,22)]),
  F('m1',92,494,540,62),H('question',706,492,480,'How narrow can the cloud be?'),
  B('unbiased',104,581,508,'Unbiased means correct on average across repeated datasets.',21),
  B('question-copy',706,543,478,'One close estimate tells us little about the spread across trials.',22)
 ]));
 s.push(slide('distinguish',[
  H('plot-title',92,248,530,'Same separation · different noise'),G('overlap',84,294,553,299,'Densities under θ and θ + δ overlap more for noisy observations.'),
  T('density-note',100,612,525,30,'Each curve is a density over possible readings.',17,C.muted),
  H('mechanism',718,251,480,'Less noise gives more information.'),B('mechanism-copy',718,309,468,'With less noise, a one-unit change in the mean is easier to detect. The two densities overlap less.',23),
  F('m2',708,443,478,88),B('more',720,570,458,'For a Gaussian mean, halving noise SD quadruples information.',23)
 ]));
 s.push(slide('score',[
  R('likelihood-card',72,243,540,395),H('likelihood-title',100,268,485,'1 · Log likelihood'),F('m3',108,322,469,59),G('likelihood',102,396,478,187,'Two likelihood curves: the narrower curve has greater curvature.'),T('likelihood-note',104,586,475,53,'The curves show likelihood relative to its peak.',18,C.muted),
  H('score-title',683,253,500,'2 · Score'),F('m4',690,296,478,59),T('score-note',688,366,486,52,'Under regularity, the score has mean zero.',19,C.muted),
  H('information-title',683,429,500,'3 · Fisher information'),F('m5',670,480,530,81),B('information-note',688,581,490,'Under regularity, information equals the expected negative second derivative.',19)
 ]));
 s.push(slide('bound',[
  R('bound-card',72,247,572,387),H('bound-title',103,273,500,'The variance floor'),F('m6',107,340,498,106),F('m7',135,488,443,78),
  T('units',100,591,510,37,'Standard deviation (SD) has the units of the parameter.',17,C.muted),
  H('scope',704,251,490,'When the bound applies'),
  ...[['Local unbiasedness','At the true value, the mean equals θ and its slope is 1.'],['Regularity','Differentiation passes through the integral. The score has mean zero.'],['Finite information','Information is positive and finite. The estimator has finite variance.'],['Known model','The likelihood describes the experiment.']].flatMap(([h,b],i)=>[T('scope-head'+i,708,307+82*i,478,28,h,21,C.ink,700),T('scope-body'+i,708,335+82*i,478,52,b,18,C.muted)])
 ]));
 s.push(slide('proof',[
  H('identity',92,245,490,'The score identity'),
  ...[['Differentiate unbiasedness','m8'],['Move the derivative inside','m9'],['Use the zero-mean score','m10']].flatMap(([label,f],i)=>[T('step'+i,98,300+i*108,485,30,`${i+1}   ${label}`,21,C.muted),F(f,121,339+i*108,440,47)]),
  R('proof-card',656,242,552,403),H('cs',684,265,495,'Cauchy–Schwarz'),F('m11',678,325,507,66),F('m12',721,423,420,53),F('m13',717,518,429,67),T('proof-note',689,603,492,29,'The score variance equals the information.',17,C.muted)
 ]));
 s.push(slide('gaussian',[
  H('compute',92,247,520,'Compute the information'),F('m14',88,305,523,80),F('m15',99,426,511,66),F('m16',186,551,319,57),
  R('mean-card',656,244,552,399),H('compare',685,270,488,'Compare with the sample mean'),F('m17',680,340,504,72),F('m18',675,475,511,73),T('exact',689,589,490,39,'Exact equality for every n ≥ 1.',24,C.green,700)
 ]));
 s.push(slide('experiment-intro',[
  H('predict',93,248,524,'Three changes to test'),
  ...[['16 → 64 samples','What happens to variance and SD?'],['Double the noise σ','What happens to the variance of the mean?'],['Use only the first observation','Can extra readings help if we ignore them?']].flatMap(([h,b],i)=>[T('change'+i,96,309+i*108,523,33,h,24,C.ink,700),T('explain'+i,96,352+i*108,520,51,b,21,C.muted)]),
  R('baseline',670,243,538,397),H('baseline-title',701,272,471,'Reference experiment'),
  ...[['16','samples / trial'],['2','noise σ'],['1','true μ']].flatMap(([n,t],i)=>[T('value'+i,710+i*153,344,140,61,n,42,C.green,700),T('label'+i,710+i*153,405,145,43,t,16,C.muted)]),
  F('m19',700,487,472,52),T('baseline-note',706,565,465,62,'Truth stays fixed. Each trial uses fresh observations.',20,C.muted)
 ]));
 s.push(slide('gaussian-lab',[
  G('mc-chart',77,258,688,276,'Seeded histogram of 2,000 sample means, with exact sampling-density reference curves.'),
  ...[['0.2570','empirical variance'],['0.2500','exact variance'],['0.2500','unbiased CRB']].flatMap(([v,l],i)=>[R('metric-bg'+i,88+223*i,554,207,82),T('metric'+i,106+223*i,565,180,37,v,29,C.green,700),T('metric-label'+i,106+223*i,607,180,22,l,14,C.muted)]),
  H('experiment',805,255,380,'Change the experiment'),
  B('sampling',807,309,376,'Independent Gaussian datasets.<br>n = 16 · σ = 2 · μ = 1<br>2,000 trials · seed 42',21),
  B('sampling-prompt',807,433,376,'With 64 readings, averaging gives variance 0.0625. Using just the first gives variance 4.',21),
  interactiveNote(),T('sampling-note',89,646,1095,22,'A finite simulation can fall below the bound through sampling variation.',16,C.muted)
 ]));
 s.push(slide('scaling',[
  G('scaling',79,251,557,360,'Log-scale curves: variance bound 4/n and standard-deviation bound 2/sqrt(n).'),
  F('m20',675,246,512,79),
  ...[['n','Variance bound','SD bound'],['4','1.0000','1.00'],['16','0.2500','0.50'],['64','0.0625','0.25']].flatMap((row,i)=>row.map((v,j)=>T('cell'+i+j,684+j*173,370+i*49,165,33,v,i?23:15,i?C.ink:C.muted,i===0?700:400))),
  T('joint-note',686,578,496,83,'For independent readings, add their information. For correlated data, use the joint likelihood.',20,C.muted)
 ]));
 s.push(slide('bias',[
  H('decomposition',92,244,520,'Bias–variance decomposition'),F('m21',113,294,483,48),F('m22',95,367,524,53),G('bias-cloud',90,460,537,198,'An unbiased density centered at truth and a narrower biased density displaced from truth.'),
  R('biased-bound-card',664,243,544,398),H('extension',692,271,483,'Bounds with bias'),F('m23',708,328,457,86),F('m24',678,468,512,87),T('bias-note',695,579,480,56,'The slope of the bias changes both bounds.',20,C.green,700)
 ]));
 s.push(slide('bias-lab',[
  G('bias-chart',79,258,685,247,'Exact distributions of the unbiased sample mean and shrinkage estimator, at alpha = 0.55 and true mean = 0.35.'),G('bias-bars',96,536,648,95,'Exact variance, squared bias, total MSE, and the unbiased CRB for the default shrinkage example.'),
  H('shrink-title',806,254,378,'Shrink toward zero'),T('shrink-model',808,307,374,43,'Tα = α X̄',31,C.green,700),
  T('shrink-baseline',808,369,374,110,'α = 0.55 · μ = 0.35<br>Variance = 0.0756<br>Squared bias = 0.0248<br>MSE = 0.1004',21,C.muted),
  B('shrink-prompt',808,494,374,'At μ = 2, MSE rises to 0.8856. The sample mean still has MSE 0.25.',20),interactiveNote(),
  T('shrink-note',92,646,1096,22,'The same shrinkage rule helps near zero and hurts farther away.',16,C.muted)
 ]));
 s.push(slide('efficiency',[
  R('equality-card',72,245,558,394),H('equality',102,274,494,'Equality in Cauchy–Schwarz'),F('m25',96,351,512,75),F('m26',105,486,487,64),T('equality-note',107,574,488,58,'Uniform efficiency requires the same rule at every parameter value.',19,C.muted),
  H('claims',692,251,498,'Three properties to distinguish'),
  ...[['Unbiased','Expectation equals the target.'],['Efficient','Here, an unbiased estimator reaches the CRB.'],['Maximum likelihood','Maximizes likelihood; finite-sample bias is possible.']].flatMap(([h,b],i)=>[T('claim'+i,697,313+i*92,485,31,h,24,C.green,700),T('claim-copy'+i,697,347+i*92,485,58,b,21,C.muted)]),
  T('asymptotic',697,604,485,56,'Regular MLEs may attain the bound asymptotically.',19,C.muted)
 ]));
 s.push(slide('matrix',[
  H('matrix-title',92,247,510,'The matrix CRB for score vector u'),F('m27',115,297,475,63),F('m28',101,395,512,75),F('m29',90,514,535,57),T('matrix-note',98,590,530,55,'Assume a regular model, invertible J and local unbiasedness.',18,C.muted),
  G('ellipse',690,261,509,328,'Covariance-bound ellipse with a long axis in the weak-information direction.'),T('direction-note',710,597,460,58,'The long axis marks the least informative direction.',21,C.muted)
 ]));
 s.push(slide('range-model',[
  H('model',92,246,524,'Independent Gaussian range errors'),F('m30',87,301,552,60),F('m31',152,415,409,70),F('m32',137,540,449,83),
  G('range-direction',688,253,512,311,'One anchor constrains motion along the radial line of sight; tangential motion has zero first-order range sensitivity.'),
  T('range-note',699,577,493,85,'Each known anchor adds one rank-one term. Assume known, position-independent noise variance.',20,C.muted)
 ]));
 s.push(slide('geometry-intro',[
  H('configurations',92,248,530,'Predict the weak direction'),
  ...[['Surround','The four directions balance at the center.'],['Cluster','Anchors share almost the same line of sight.'],['Collinear','Anchors and target lie on the same straight line.']].flatMap(([h,b],i)=>[T('configuration'+i,96,307+i*111,521,30,h,24,C.green,700),T('configuration-copy'+i,96,345+i*111,517,60,b,21,C.muted)]),
  R('peb-card',666,245,542,397),H('peb',697,273,483,'Position error bound'),F('m33',719,344,445,77),T('rmse',703,440,477,105,'For an unbiased estimator, the root mean squared distance error is at least the PEB.',21),T('local-note',703,562,477,70,'Finite local information does not rule out distant mirror solutions.',21,C.muted)
 ]));
 s.push(slide('geometry-lab',[
  G('geometry-chart',76,252,690,350,'Four surrounding anchors and a true target, with the unit-Mahalanobis covariance-bound ellipse.'),
  T('geometry-baseline',96,616,660,43,'Surround · σ = 0.60 m · PEB = 0.625 m',23,C.green,700),
  H('geometry-try',804,254,386,'Known or unknown offset'),B('geometry-copy',807,311,376,'Surround gives 0.625 m in both cases. The anchor directions cancel in pairs.',23),
  B('geometry-offset',807,429,376,'Cluster gives 1.320 m with a known offset. Estimating the offset raises the bound to 13.614 m.',21),interactiveNote(),
  T('ellipse-note',806,641,380,25,'The ellipse is not a confidence region.',16,C.muted)
 ]));
 s.push(slide('nuisance',[
  R('schur-card',72,243,570,397),H('partition',104,270,504,'Partition the information'),F('m34',103,327,506,99),F('m35',105,487,503,79),T('inverse-note',104,568,506,66,'For invertible J, its position block after inversion is the inverse of the Schur complement.',17,C.green,700),
  H('coupling',705,253,483,'When is information lost?'),B('coupling-copy',709,309,477,'The coupling vector b is proportional to the sum of the range directions when all sensors have equal noise.',23),F('m36',815,429,258,54),
  T('coupling-note',708,498,478,80,'If b vanishes, there is no loss. Clustered directions can give a large loss.',20,C.muted),L('geometry-lab-link',706,589,468,'Explore the geometry lab','#/16')
 ]));
 s.push(slide('regularity',[
  H('uniform-title',92,245,518,'Independent uniform draws on (0, θ)'),F('m37',90,302,539,69),F('m38',110,408,494,55),F('m39',158,500,399,60),T('support-note',102,599,518,49,'The score has a nonzero mean here.',21,C.orange,600),
  R('maximum-card',665,245,543,397),H('maximum-title',695,273,480,'Use the sample maximum'),F('m40',695,336,480,65),F('m41',733,455,407,92),T('maximum-note',699,572,476,75,'At four draws the variance is θ²/24, below the invalid shortcut θ²/16.',21,C.muted)
 ]));
 s.push(slide('design',[
  R('linear-card',72,244,553,398),H('linear-title',100,272,495,'Linear Gaussian measurements'),F('m42',96,333,504,62),F('m43',125,451,449,75),T('linear-note',102,556,495,87,'H gives the sensitivities. The noise covariance R is known, positive definite and fixed.',22,C.muted),
  H('criteria',685,253,511,'Choose a design objective'),
  ...[['Total variance','Minimize tr(J⁻¹)'],['Ellipsoid volume','Maximize log det J'],['Weakest direction','Maximize λmin(J)']].flatMap(([a,b],i)=>[T('criterion'+i,690,322+86*i,490,30,a,22,C.ink,700),T('objective'+i,690,358+86*i,490,32,b,23,C.green)]),
  T('design-note',690,594,492,59,'Use full rank and fixed units when comparing designs.',20,C.muted)
 ]));
 s.push(slide('reviewer',[
  ...[['01 · Estimator class','Is the comparison valid?','Check bias before comparing a regularized estimator with the unbiased bound.'],['02 · Parameter vector','What was treated as known?','Include unknown offsets, calibration, orientation, and other nuisance parameters before inverting.'],['03 · Metric and model','Are the assumptions aligned?','Match variance, MSE, and RMSE with the correct bound. Model measurement correlations.'],['04 · Local versus global','What can the bound miss?','Inspect rank, conditioning, competing solutions, and low-information regimes.']].flatMap(([k,h,b],i)=>{const x=72+(i%2)*580,y=244+Math.floor(i/2)*208;return [R('review-bg'+i,x,y,556,188),T('review-kicker'+i,x+24,y+18,507,23,k,13,C.green,700),T('review-head'+i,x+24,y+53,507,33,h,24,C.ink,700),T('review-copy'+i,x+24,y+99,507,80,b,19,C.muted)];})
 ]));
 s.push(slide('takeaways',[
  ...[['01 · Sensitivity','Noise sets the information.','m44','Noise and sensing design change the limits before any estimator runs.'],['02 · Precision','Bias changes the bound.','m45','Check local unbiasedness before using this variance bound.'],['03 · Direction','Find the weak direction.','m46','Look for the smallest eigenvalue of the information matrix.']].flatMap(([k,h,f,b],i)=>{const x=72+386*i;return [R('takeaway-bg'+i,x,250,364,392),T('takeaway-kicker'+i,x+25,275,315,25,k,14,C.green,700),T('takeaway-head'+i,x+25,324,315,98,h,28,C.ink,700),F(f,x+22,439,320,61),T('takeaway-copy'+i,x+25,523,315,110,b,21,C.muted)];})
 ]));
 s.push(slide('references',[
  H('primary',92,246,540,'Lectures and papers'),
  ...[['S1 · Stanford STATS 200, Lecture 15','Fisher information, scalar bound, and efficiency.','S1'],['S2 · Ly et al. (2017)','A Tutorial on Fisher Information.','S2'],['S3 · Shen & Win (2010)','Fundamental Limits of Wideband Localization, Part I.','S3'],['S4 · Stanford STATS 200, Lecture 14','Regular asymptotic normality of the MLE.','S4']].flatMap(([h,b,key],i)=>[T('reference'+i,96,304+i*84,560,35,link(h,SOURCES[key]),20,C.green,600),T('reference-copy'+i,96,343+i*84,561,40,b,17,C.muted)]),
  R('resources-card',694,244,514,397),H('resources',722,269,459,'Guide and downloads'),
  L('guide',725,323,450,'Interactive guide & experiments','./guide/index.html'),L('pdf',725,381,450,'Download PDF','./Cramer-Rao-Bound.pdf'),L('pptx',725,439,450,'Download PowerPoint','./Cramer-Rao-Bound.pptx'),L('source-package',725,497,450,'Download source package','./Cramer-Rao-Bound-site-package.zip'),
  T('registration',726,563,451,29,link('Frame registration','/frame-registration-slides/'),18,C.green,600),T('radar',726,602,451,29,link('Radar SLAM','/radar-slam/'),18,C.green,600)
 ]));
 if(s.length!==original.length)throw new Error('Slide count changed');
 return s;
}
export default {build,title:'Cramér–Rao Bound: Precision Has a Floor',description:'A 23-slide Bento presentation on Fisher information, estimator bias, and localization geometry, with three interactive experiments and a complete companion guide.',docId:'cramer-rao-bound-bento-v1',...C,fontFamily:FONT};
