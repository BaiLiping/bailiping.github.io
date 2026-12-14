// Small static teaching diagrams generated from the same functions as the labs.
import {probe,PEAK,normal,balance,belief} from './live/experiments.mjs';
import {DEFAULTS,referenceDensity} from './live/model.mjs';
import {writeFileSync} from 'node:fs';

const green='#2f6b4f',blue='#496e87',rust='#a94f2a',ink='#203129',line='#ccd8ce';
const label=(x,y,t,c=ink,anchor='middle',size=18)=>`<text x="${x}" y="${y}" fill="${c}" text-anchor="${anchor}" font-family="Arial,sans-serif" font-weight="600" font-size="${size}">${t}</text>`;
const dot=(x,y,c)=>`<circle cx="${x}" cy="${y}" r="6" fill="${c}" stroke="white" stroke-width="2"/>`;
const segment=(x,y,u,v,c=line,dash='',width=1.5)=>`<path d="M${x} ${y}L${u} ${v}" fill="none" stroke="${c}" stroke-width="${width}" stroke-dasharray="${dash}"/>`;
function save(name,art) {
  const path=new URL(`./figures/${name}.svg`,import.meta.url);
  writeFileSync(path,`<svg xmlns="http://www.w3.org/2000/svg" width="600" height="300" viewBox="0 0 600 300">${art}</svg>\n`);
}
function graph(name,curves,domain,limits,ticks,annotate){
  const [a,b]=domain,[l,h]=limits;
  const X=x=>36+532*(x-a)/(b-a),Y=y=>254-204*(y-l)/(h-l);
  let art=segment(36,Y(0),568,Y(0),'#92a59a');
  for(const x of ticks) art+=segment(X(x),254,X(x),260)+label(X(x),281,String(x).replace('-','−'),'#556b60','middle',15);
  curves.forEach(([fn,c,title,dash],j)=>{
    const offset=35+j*540/curves.length;
    art+=segment(offset,20,offset+23,20,c,dash,3)+label(offset+30,26,title,c,'start',16);
    if (!fn) return;
    const path=Array.from({length:241},(_,i)=>{
      const x=a+(b-a)*i/240;
      return `${i?'L':'M'}${X(x).toFixed(2)},${Y(fn(x)).toFixed(2)}`;
    }).join(' ');
    if(!j&&l===0) art+=`<path d="${path} L568 254 L36 254 Z" fill="${c}" fill-opacity=".09"/>`;
    art+=`<path d="${path}" stroke="${c}" stroke-width="3.5" stroke-dasharray="${dash||''}" fill="none"/>`;
  });
  save(name,art+annotate(X,Y));
}

const {density,gaussian,posterior}=belief({...DEFAULTS,c:0,z:1.1,R:.7});
const domain=[-2.6,2.6],ticks=[-2,-1,0,1,2];
graph('doors',[[density,green,'Two possible doors'],[gaussian,blue,'Matched Gaussian','8 5']],domain,[0,.51],ticks,
  (X,Y)=>[-PEAK,PEAK].map((x,i)=>label(X(x),Y(density(x))-16,i?'Right door':'Left door',green)).join('')+
    segment(X(0),Y(.20),X(0),254,rust,'4 4')+label(X(0),Y(.22),'Mean',rust)+dot(X(0),Y(density(0)),rust));
graph('slope',[[density,green,'Density'],[null,rust,'Tangent']],domain,[0,.51],ticks,
  (X,Y)=>{
    const {density:y,derivative:d}=probe(.7);
    return segment(X(.7),Y(y),X(.7),254,rust,'4 4')+
       segment(X(.23),Y(y-.47*d),X(1.17),Y(y+.47*d),rust,'',3.3)+dot(X(.7),Y(y),rust)+
       label(X(.7)-23,Y(y)-11,'Uphill',rust,'end')+label(X(-PEAK),Y(.444),'Peak',green)+label(X(-.07),Y(.04),'Valley',green);
  });
const b=balance(1.2,.5);
graph('balance',[[b.prior,green,'Prior'],[b.observation,rust,'Reading','7 4'],[b.posterior,blue,'Sum']],[-1,3],[-5,5.4],[-1,0,1,2,3],
 (X,Y)=>segment(X(b.mean),54,X(b.mean),254,blue,'4 4')+dot(X(b.mean),Y(0),blue)+label(X(b.mean)+12,87,'Balance at 1.06',blue,'start'));
graph('doors-update',[[density,green,'Prior'],[x=>referenceDensity(posterior,x),blue,'Posterior']],domain,[0,.95],ticks,
 (X,Y)=>segment(X(1.1),54,X(1.1),254,rust,'4 4')+label(X(1.1)-12,75,'Reading 1.10',rust,'end'));
graph('recover',[[normal(.5,.5),blue,'Exact posterior']],[-2,3],[0,.69],[-2,-1,0,1,2,3],(X,Y)=>
  [[-.2,rust,'Truncated'],[.5,green,'Exact']].map(([x,c,title],i)=>
    segment(X(x),60,X(x),254,c,'4 4')+dot(X(x),Y(normal(.5,.5)(x)),c)+
    label(X(x)+(i?12:-12),75,title,c,i?'start':'end')).join(''));
