import {solveLinear} from './model.mjs';

// A scalar SKF example. Moment slots contain [mass, mean, variance, third,
// fourth]. The fitted energy is expressed relative to that mean.
export const readings=[-.67,-.39,-.25,.43,.06,.55,.69,.63];
const drift = x => .45-.18*x-.2*x*x;
const dt=.35, sigma=.22, R=.09;
const centered=([, ,p,c,q])=>[1,0,p,c,q];

export function fitCubic(state) {
  const [, ,p,c,q]=state;
  return solveLinear([[1,0,3*p],[0,4*p,6*c],[3*p,6*c,9*q]],[0,2,0]);
}
function predict(initial) {
  const [a,b,c]=fitCubic(initial);
  function rates(state) {
    const [,u,p]=state;
    const m=centered(state);
    // The two available rows for m5 are the third and fourth Stein tests.
    m[5]=(3*c*(3*p-a*m[3]-2*b*m[4])+2*b*(4*m[3]-a*m[4]))/((3*c)**2+(2*b)**2);
    const derivative=[0,drift(u)-.2*p];
    for(let k=2;k<=4;k++) {
      derivative[k]=k*((-.18-.4*u)*m[k]-.2*(m[k+1]-p*m[k-1]))+
        .5*k*(k-1)*sigma*sigma*m[k-2];
    }
    return derivative;
  }
  // RK4 integrates the mean and three nontrivial central moments together.
  const h=dt/24;
  let m=initial;
  const advance=(k,t)=>m.map((v,i)=>v+t*k[i]);
  for(let step=0;step<24;step++) {
    const a=rates(m), b=rates(advance(a,h/2)), c=rates(advance(b,h/2)), d=rates(advance(c,h));
    m=m.map((v,i)=>v+h*(a[i]+2*b[i]+2*c[i]+d[i])/6);
  }
  return m;
}
function recover(center,[a,b,c]) {
  // Truncate only the product above degree four. Include the constant test.
  const [u,v,w,t]=solveLinear([[2*b,3*c,0,0],[a,2*b,3*c,0],[-2,a,2*b,3*c],[0,-3,a,2*b]],[-a,1,0,0]);
  return [1,center+u,v-u*u,w-3*u*v+2*u**3,t-4*u*w+6*u*u*v-3*u**4];
}
export function track(skip=false) {
  let state=[1,-.8,.09,0,3*.09**2];
  return readings.map((reading,i)=>{
    const start=state;
    const pred=predict(start);
    const z=skip&&i===3 ? null:reading;
    const prior=fitCubic(pred);
    const updated=prior.slice();
    if(z!==null) {
      updated[0]-=(z-pred[1])/R;
      updated[1]+=1/(2*R);
    }
    state=z===null?pred:recover(pred[1],updated);
    const field=([a,b,c])=>x=>{
      const y=x-pred[1];
      return -a-2*b*y-3*c*y*y;
    };
    return {start,pred,z,prior,updated,forecast:field(prior),posterior:field(updated),state};
  });
}
