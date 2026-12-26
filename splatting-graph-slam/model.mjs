// Orthographic translation of eight soft layers. Cache the reference scanlines
// with a margin so subpixel resampling never wraps at the viewport boundary.
export const WIDTH = 260, HEIGHT = 136;
const PAD = 32, STRIDE = WIDTH + 2 * PAD;
const layers = [
  [50,74,25,10,-.2,28,167,148], [73,54,11,27,.5,232,169,49],
  [127,91,35,11,.1,238,110,85], [157,71,15,31,-.6,118,88,223],
  [194,90,28,9,-.3,28,167,148], [220,58,11,25,.25,232,169,49],
  [102,116,32,10,.15,118,88,223], [207,117,37,11,-.18,238,110,85]
];

function rasterize() {
  const rgb = new Float32Array(STRIDE * HEIGHT * 3);
  const bg = [23,39,36];
  for (let i=0; i<rgb.length; i++) rgb[i] = bg[i%3]/255;
  for (const [cx,cy,sx,sy,theta,...color] of layers.slice().reverse()) {
    const c = Math.cos(theta), s = Math.sin(theta);
    for (let y=0; y<HEIGHT; y++) for (let x=0; x<STRIDE; x++) {
      const dx=x-PAD-cx, dy=y-cy, u=(dx*c+dy*s)/sx, v=(dy*c-dx*s)/sy;
      const a=.87*Math.exp(-.5*(u*u+v*v)), k=3*(y*STRIDE+x);
      for (let j=0; j<3; j++) rgb[k+j] += a*(color[j]/255-rgb[k+j]);
    }
  }
  return rgb;
}
const scene = rasterize();

// The optimizer sees RGB values only. Optional RGBA buffers let the display
// use exactly the residuals and samples evaluated in the objective.
export function compare(shift, buffers) {
  if (Math.abs(shift)>30 || !Number.isFinite(shift)) throw new RangeError('Shift outside image margin');
  const dx=Math.floor(-shift), t=-shift-dx;
  let squared=0, Jtr=0, JtJ=0;
  for (let y=0; y<HEIGHT; y++) for (let x=0; x<WIDTH; x++) {
    const k=3*(y*STRIDE+PAD+x), out=4*(y*WIDTH+x);
    let absolute=0;
    for (let j=0; j<3; j++) {
      const i=k+j+dx*3;
      const J=scene[i]-scene[i+3];
      const reference=scene[k+j], prediction=scene[i]-t*J, residual=prediction-reference;
      Jtr+=J*residual;
      JtJ+=J*J;
      squared+=residual*residual;
      absolute+=Math.abs(residual);
      if (buffers) {
        buffers.observed[out+j]=255*reference;
        buffers.rendered[out+j]=255*prediction;
      }
    }
    if (buffers) {
      // Heat scale from 0 to a mean absolute RGB error of 0.25.
      const level=Math.min(1,4*absolute/3);
      buffers.error[out]=16+239*Math.sqrt(level);
      buffers.error[out+1]=33+188*level;
      buffers.error[out+2]=31+42*level;
      buffers.observed[out+3]=buffers.rendered[out+3]=buffers.error[out+3]=255;
    }
  }
  return {mse:squared/(3*WIDTH*HEIGHT), Jtr, JtJ};
}

export function lmStep(shift) {
  const {mse,Jtr,JtJ}=compare(shift);
  if (!JtJ || !Jtr) return shift;
  for (let damping=.05; damping<=500; damping*=10) {
    const trial=Math.max(-30,Math.min(30,shift-Jtr/((1+damping)*JtJ)));
    if (compare(trial).mse < mse) return trial;
  }
  return shift;
}

// One scalar coordinate per node, independent Gaussian errors in cm. Unary
// rows are absolute observations and binary rows measure signed differences.
export function inspectGraph({odom,splat,imu,loop}) {
  const factors=[[0,null,1]];
  if (odom) for (let i=1;i<6;i++) factors.push([i-1,i,4]);
  if (splat) for (const i of [1,3,5]) factors.push([i,null,3]);
  if (imu) factors.push([0,2,6],[2,5,6]);
  if (loop) factors.push([0,5,2]);
  const H=Array.from({length:6},()=>Array(6).fill(0));
  const anchored=new Set();
  for (const [i,j,sigma] of factors) {
    const weight=1/(sigma*sigma);
    H[i][i]+=weight;
    if (j===null) { anchored.add(i); continue; }
    H[j][j]+=weight;
    H[i][j]-=weight;
    H[j][i]-=weight;
  }
  for (const i of anchored) H[i].forEach((value,j)=>{if (value<0) anchored.add(j);});
  const result={count:factors.length, anchored:[...anchored], sigma:null};
  // Eliminate only the anchored block. Isolated poses have no finite
  // variance, but need not prevent a marginal query on another component.
  if (!anchored.has(5)) return result;
  for (const k of anchored) {
    if (k===5) continue;
    for (const i of anchored) if (i!==k) {
      const ratio=H[i][k]/H[k][k];
      for (const j of anchored) if (j!==k) H[i][j]-=ratio*H[k][j];
    }
    for (const i of anchored) H[k][i]=H[i][k]=0;
    H[k][k]=1;
  }
  result.sigma=Math.sqrt(1/H[5][5]);
  return result;
}
