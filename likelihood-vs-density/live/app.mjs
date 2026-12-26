import {normal,binomial,betaPdf,coin,betaBinomial,sensorComparison} from '../math.mjs';

const params=new URLSearchParams(location.search);
const mode=['coin','gaussian','prior'].includes(params.get('demo'))?params.get('demo'):'coin';
document.documentElement.classList.toggle('embed',params.has('embed'));
const $=id=>document.getElementById(id);
const fmt=x=>Math.abs(x)<.001&&x!==0?x.toExponential(2):Number(x.toFixed(3)).toString();
$('demo').value=mode;
$('demo').onchange=e=>{location.search='?demo='+e.target.value};
const counts=[['n','Flips',1,30,1,10],['k','Heads observed',0,10,1,7]];
const defs={
  coin:[['theta','Candidate θ',0,1,.01,.5],...counts],
  gaussian:[['theta','Candidate θ',-3,3,.1,1],['y','Observed y',-3,3,.1,1.5],['gain','Gain b',.5,3,.1,2],['sigma','Noise σ',.3,2,.1,.7]],
  prior:[...counts,['alpha','Prior α',1,12,1,1],['beta','Prior β',1,12,1,1]]
}[mode];
$('controls').innerHTML=defs.map(([id,label,min,max,step,value])=>
  `<div class="control"><label for="${id}">${label}<output id="${id}-value" for="${id}">${value}</output></label><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"></div>`
).join('')+'<div class="actions"><button id="compare" type="button"></button><button id="reset" type="button">Reset</button></div>';
const read=()=>Object.fromEntries(defs.map(([id])=>[id,Number($(id).value)]));
const metric=(label,value)=>`<div class="metric">${label}<b>${value}</b></div>`;
const green='#2f6b4f',rust='#a94f2a',blue='#496e87';

// Actual heights throughout. The Gaussian panels share both scales. In the
// count chart, the first and last bars occupy complete, integer-centered bins.
function chart(title,xlabel,ylabel,lo,hi,fn,{bars=false,mark=null,chosen=null,peak=null,color=green}={}){
  const W=mode==='prior'?375:500,H=255,L=54,R=27,T=25,B=44,w=W-L-R,h=H-T-B;
  const pts=bars?Array.from({length:hi-lo+1},(_,i)=>[lo+i,fn(lo+i)]):
    Array.from({length:401},(_,i)=>{const x=lo+(hi-lo)*i/400;return [x,fn(x)]});
  const ymax=(peak??Math.max(...pts.map(p=>p[1])))*1.14;
  const pad=bars ? .5 : 0,x=v=>L+w*(v-lo+pad)/(hi-lo+2*pad),y=v=>T+h*(1-v/ymax);
  const info=mark!==null?` Marked value ${fmt(mark)}, height ${fmt(fn(mark))}.`:
    chosen!==null?` Selected count ${chosen}, probability ${fmt(fn(chosen))}.`:'';
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}. Horizontal axis ${xlabel}. Vertical axis ${ylabel}.${info}"><text x="${L}" y="14" font-size="14" fill="#51645b">${ylabel}</text>`;
  for(let i=0;i<=2;i++){const v=ymax*i/2;s+=`<path d="M${L},${y(v)}H${W-R}" stroke="#d8ded7"/><text x="${L-7}" y="${y(v)+4}" text-anchor="end" font-size="13" fill="#51645b">${fmt(v)}</text>`;}
  s+=`<path d="M${L},${T}V${T+h}H${W-R}" fill="none" stroke="#66756e"/>`;
  if(bars){
    const bw=Math.min(w/(hi-lo+1)*.72,44);
    for(const [v,p]of pts)s+=`<rect x="${x(v)-bw/2}" y="${y(p)}" width="${bw}" height="${T+h-y(p)}" fill="${v===chosen?rust:color}" opacity=".87"/>`;
    s+=`<circle cx="${x(chosen)}" cy="${y(fn(chosen))}" r="4" fill="${rust}"/>`;
  }else{
    const line=pts.map(([a,b],i)=>(i?'L':'M')+x(a).toFixed(2)+','+y(b).toFixed(2)).join(' ');
    s+=`<path d="${line}V${T+h}H${L}Z" fill="${color}" opacity=".09"/><path d="${line}" fill="none" stroke="${color}" stroke-width="3"/>`;
  }
  if(mark!==null){
    const v=fn(mark);
    s+=`<path d="M${x(mark)},${T+h}V${y(v)}" stroke="${rust}" stroke-width="2" stroke-dasharray="4 4"/><circle cx="${x(mark)}" cy="${y(v)}" r="5" fill="${rust}" stroke="white"/>`;
  }
  const ticks=bars?Array.from({length:hi+1},(_,k)=>k).filter(k=>hi<=12||k%5===0&&Math.abs(k-chosen)>1&&hi-k>1||k===chosen||k===hi):[lo,(hi+lo)/2,hi];
  for(const v of ticks)s+=`<text x="${x(v)}" y="${T+h+18}" text-anchor="middle" font-size="13" fill="${v===chosen?rust:'#51645b'}">${fmt(v)}</text>`;
  s+=`<text x="${L+w/2}" y="${H-4}" text-anchor="middle" font-size="15" fill="#203129">${xlabel}</text></svg>`;
  return `<section class="plot"><h2>${title}</h2>${s}</section>`;
}
function render(){
  if($('n'))$('k').max=$('n').value;
  const v=read();
  for(const [id]of defs)$(id+'-value').textContent=fmt(v[id]);
  $('plots').classList.toggle('three',mode==='prior');
  if(mode==='coin'){
    const {n,k,theta}=v,c=coin(n,k),pmf=j=>binomial(n,j,theta),like=t=>binomial(n,k,t);
    const sum=Array.from({length:n+1},(_,i)=>pmf(i)).reduce((a,b)=>a+b,0);
    const peak=Math.max(like(c.mle),...Array.from({length:n+1},(_,i)=>pmf(i)));
    $('compare').textContent=theta===.7?'Set θ = 0.5':'Set θ = 0.7';
    $('plots').innerHTML=chart(`Head counts at θ = ${fmt(theta)}`,'Possible heads K','Probability mass',0,n,pmf,{bars:true,chosen:k,peak})+
      chart(`Likelihood for ${k} heads in ${n} flips`,'Candidate θ','Likelihood',0,1,like,{mark:theta,peak});
    $('metrics').innerHTML=metric('Sum over K',fmt(sum))+metric('Area over θ',fmt(c.area))+metric('Best fit θ',fmt(c.mle))+metric('Selected probability',fmt(like(theta)));
    $('caption').textContent=`Both dots show P(K = ${k}) at θ = ${fmt(theta)}. Move θ to change the bars. Change the observed count to shift the likelihood peak.`;
  }else if(mode==='gaussian'){
    const {theta,y:obs,gain:b,sigma:s}=v;
    const {mean,mle,width,span,peak,height,area}=sensorComparison(theta,obs,b,s);
    $('compare').textContent=b===1?'Set gain to 2':'Set gain to 1';
    $('plots').innerHTML=chart(`Sampling density at θ = ${fmt(theta)}`,'Possible measurement y','Density in y',mean-span,mean+span,y=>normal(y,mean,s),{mark:obs,peak})+
      chart(`Likelihood for y = ${fmt(obs)}`,'Candidate θ','Likelihood',mle-span,mle+span,t=>normal(obs,b*t,s),{mark:theta,peak});
    $('metrics').innerHTML=metric('Full area in y','1')+metric('Full area in θ',fmt(area))+metric('Width σ / b',fmt(width))+metric('Best fit y / b',fmt(mle));
    $('caption').textContent=`Both dots have height ${height<1e-300?'< 1e-300':fmt(height)}. Each plot shows the same horizontal span. Doubling the gain halves the likelihood width.`;
  }else{
    const {n,k,alpha:a,beta:b}=v,c=coin(n,k,a,b);
    $('compare').textContent=a===10&&b===10?'Use Beta(1, 1)':'Use Beta(10, 10)';
    $('plots').innerHTML=chart(`Prior · Beta(${a}, ${b})`,'Parameter θ','Density',0,1,t=>betaPdf(t,a,b),{color:blue})+
      chart(`Likelihood · ${k} heads in ${n} flips`,'Parameter θ','Likelihood',0,1,t=>binomial(n,k,t))+
      chart(`Posterior · Beta(${c.alpha}, ${c.beta})`,'Parameter θ','Density',0,1,t=>betaPdf(t,c.alpha,c.beta),{mark:c.mean});
    $('metrics').innerHTML=metric('Prior mean',fmt(a/(a+b)))+metric('Best fit k / n',fmt(c.mle))+metric('Posterior mean',fmt(c.mean))+metric('Evidence P(K = k)',fmt(betaBinomial(n,k,a,b)));
    $('caption').textContent=`The dot marks the posterior mean. Change only the prior and the middle curve stays fixed. Each plot uses its own vertical scale.`;
  }
}
for(const [id]of defs)$(id).addEventListener('input',render);
$('compare').onclick=()=>{
  const v=read();
  if(mode==='coin')$('theta').value=v.theta===.7 ? .5 : .7;
  else if(mode==='gaussian')$('gain').value=v.gain===1?2:1;
  else $('alpha').value=$('beta').value=v.alpha===10&&v.beta===10?1:10;
  render();
};
$('reset').onclick=()=>{for(const[id,,min,max,,value]of defs){$(id).max=max;$(id).min=min;$(id).value=value;}render();};
render();
