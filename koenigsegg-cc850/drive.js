// Illustrative double-stage LST. Figure 4 of EP 4 191 093 B1 supplies the
// teeth. Use the actual mesh counts instead of the patent's rounded table.
export const teeth = {
  '1A': [30,48], '1B': [34,42], '1C': [39,38], '1D': [26,39],
  '2A': [20,59], '2B': [32,45], '2C': [46,31]
};
export function gearing(gear) {
  const reverse = gear === 'R';
  const i = reverse ? 0 : Number(gear) - 1;
  if (!Number.isInteger(i) || i < 0 || i > 8) throw new RangeError('Choose gears 1–9 or R');
  const first = reverse ? '1D' : ['1A','1B','1C'][i%3];
  const second = ['2A','2B','2C'][Math.floor(i/3)];
  const [a,b] = teeth[first], [c,d] = teeth[second];
  const middle = (reverse ? 1 : -1) * a/b;
  const output = -middle*c/d;
  const rates = {
    Input:1, Intermediate:middle, Output:output, Final:output, Differential:-output*20/69,
    '1D_Drive':1, '1D_Idler':-26/21, '1D_Driven':26/39
  };
  // An unselected free wheel still meshes with its partner. Its clutch hub
  // follows the shaft, while the basket follows the free wheel.
  for (const k of ['1A','1B','1C','2A','2B','2C']) {
    const [n,m] = teeth[k];
    if (k.startsWith('1') || k === '2C') {
      const fixed = k==='2C' ? output : middle;
      rates[k+'_Drive'] = -fixed*m/n;
      rates[k+'_Driven'] = fixed;
    } else {
      rates[k+'_Drive'] = middle;
      rates[k+'_Driven'] = -middle*n/m;
    }
  }
  return {first,second,ratio:Math.abs(1/output),rates};
}

export function driveGroup(name) {
  const gear = /^LST_(1[ABCD]|2[ABC])_(Drive|Driven|Idler)_/.exec(name);
  if (gear) return gear[1]+'_'+gear[2];
  return /^LST_(Input|Intermediate|Output|Final|Differential)_/.exec(name)?.[1];
}

export function description(name) {
  const pair = /^LST_(?:Input_|Intermediate_|Output_)?(1[ABCD]|2[ABC])_(.*)/.exec(name);
  if (pair) {
    const k=pair[1], part=pair[2], [a,b]=teeth[k];
    const title = part.match(/Helical_(\d+)T/)?.[1];
    const id = title ? title+'-tooth '+(part.includes('Idler')?'idler':'gear') :
      part.replace(/^(Drive|Driven|Idler)_/,'').replaceAll('_',' ').replace(/\d{3}$/,'');
    const stage = k==='1D' ? 'Reverse' : k[0]==='1' ? 'Input stage' : 'Output stage';
    return [k+' · '+id, stage+' · '+a+(k==='1D'?' → 21':'')+' → '+b+' teeth'];
  }
  if (/^LST_Case_(Valve_Lead|Valve_Harness|Wiring_Clip|Plug_Boot)/.test(name)) return ['Valve harness', 'Connects the two banks of valve cartridges'];
  if (/^LST_Case/.test(name)) return [name.slice(9).replace(/^_/,'').replaceAll('_',' ').replace(/\d{3}$/,'' ) || 'Gearbox casing', 'Light Speed Transmission · housing'];
  if (/^LST_Differential_|^LST_Final_/.test(name)) return ['Final drive · '+name.replace(/^LST_(Differential_|Final_)/,'').replaceAll('_',' '),'20-tooth pinion · 69-tooth crown wheel'];
  if (/^LST_/.test(name)) return [name.slice(4).replaceAll('_',' '),'Koenigsegg patent example'];
}

// Highlight the conductors and hoses, leaving the shape of the hardware,
// retaining clips, colour-coded locks and heat-shrink labels legible.
const wires = {
  ignition:/^(LST_Case_(?:Valve_Lead|Valve_Harness|Wiring_Clip|Plug_|Valve_lock|Loom_Tape|Bulkhead_Socket)|Ignition_(?:Loom|Branch_Boot|Drop|Conductor|Earth_Braid|Junction_Lead|Feed|Thermocouple|Power_Tail|Accessory_Loom)|Valley_Harness|Injector_(?:Conductor|Lead|Loom|Boot)|Fuel_Pressure_Wire|Cam_Signal|Chassis_Sensor_Loom|Harness_Bulkhead|Boost_Sensor_Loom|Sensor_Lead|Bay_(?:Sensor|Lamp_Lead)|Damper_Wire)/,
  injection:/^(Injector_(?:Loom|Conductor|Boot|Lead|Plug|Gland|Branch)|Valley_Harness|Fuel_Pressure_Wire)/,
  fuel:/^(V8_Fuel_|Fuel_(?:Rail_|Hardline|Pressure_Body)|Injector_Sleeve)/,
  fluids:/^(Turbo_(?:Oil|Union|Actuator_Hose)|Oil_|Coolant_|V8_(?:Oil|Water|Turbo_lines)|Return_Hose|Service_Hose|Cooler_Line|Bay_Catch_Tank)/
};
export function inspector({parts, clearHover, wake, selectView}) {
  const controls = document.getElementById('mechanical-tools');
  const view = document.getElementById('engine-view');
  const engineViews = new Set(Array.from(view.options,o=>o.value));
  const gear = document.getElementById('ratio');
  const leads = document.getElementById('valve-leads');
  const selector = document.getElementById('circuits');
  const button = document.getElementById('turn-gears');
  const explanation = document.getElementById('gear-info');
  const tintCache = new Map(), changed = new Map();
  const rotors = [];
  let active, spinning=false, train=gearing('1');

  function restore() {
    clearHover();
    for (const [part,base] of changed) part.material=part.userData.baseMat=base;
    changed.clear();
  }
  function tint(part, hex) {
    const base=part.userData.baseMat;
    const k=base.uuid+'-'+hex;
    let mat=tintCache.get(k);
    if (!mat) {
      mat=base.clone();
      mat.onBeforeCompile=base.onBeforeCompile;
      mat.customProgramCacheKey=base.customProgramCacheKey;
      mat.color.lerp(new (mat.color.constructor)(hex), .72);
      mat.metalness=.45;
      mat.emissive.setHex(hex);
      mat.emissiveIntensity=.085;
      tintCache.set(k,mat);
    }
    changed.set(part,base);
    part.material=part.userData.baseMat=mat;
  }
  function update() {
    restore();
    train=gearing(gear.value);
    const path=wires[selector.value];
    const {first,second,ratio}=train;
    if (active==='gears') {
      for (const part of parts) {
        const label = /^LST_(?:Input_|Intermediate_|Output_)?(1[ABCD]|2[ABC])_/.exec(part.name)?.[1];
        if (label===first) tint(part,0xdb780e);
        if (label===second) tint(part,0x148299);
      }
      const label = k => k+'  '+teeth[k].join(k==='1D'?' → 21 → ':' → ');
      explanation.textContent='';
      for (const [kind,k] of [['first',first],['second',second]]) {
        const span=document.createElement('span');
        span.className=kind;
        span.textContent=label(k);
        explanation.append(span);
      }
      const ratioText=document.createElement('strong');
      ratioText.textContent=ratio.toFixed(3)+' : 1';
      explanation.append(ratioText);
      explanation.setAttribute('aria-label', 'Stage one '+label(first)+', stage two '+label(second)+', gear ratio '+ratio.toFixed(3)+' to one');
    } else if (active==='gearbox' && leads.getAttribute('aria-pressed')==='true') {
      for (const part of parts) if (part.visible && wires.ignition.test(part.name)) tint(part,0xd36812);
    } else if (path && engineViews.has(active)) {
      for (const part of parts) if (part.visible && path.test(part.name)) {
        tint(part,{ignition:0xff7814,injection:0xf4b51d,fuel:0x008995,fluids:0x2d72df}[selector.value]);
      }
    }
    wake(false);
  }
  function play(value) {
    spinning=value;
    button.textContent=spinning?'Pause':'Rotate';
    button.setAttribute('aria-pressed',String(value));
    wake(false);
  }
  function close() {
    restore();
    play(false);
    for(const {part,axis,rest} of rotors) part.rotation[axis]=rest;
    rotors.length=0;
    controls.hidden=true;
    active=null;
  }
  function open(key) {
    active=key;
    const cutaway=key==='gears';
    const transmission=cutaway || key==='gearbox';
    const wiring=engineViews.has(key);
    view.hidden=!wiring;
    if (wiring) view.value=key;
    controls.hidden=!(wiring || transmission);
    controls.querySelector('#gear-mode').hidden=!transmission;
    controls.querySelector('#gear-animation').hidden=!cutaway;
    explanation.hidden=!cutaway;
    selector.hidden=!wiring;
    leads.hidden=key!=='gearbox';
    leads.setAttribute('aria-pressed','false');
    const button=controls.querySelector('#gear-mode');
    button.textContent=cutaway?'Show case':'See gears';
    const peer=controls.querySelector('#assembly-mode');
    peer.hidden=!wiring;
    peer.textContent=({engine:'Remove intake',intake:'Remove intake',bay:'Isolate engine',triplex:'Engine bay',powertrain:'See gearbox'})[key] || 'Fit intake';
    if (cutaway) for (const part of parts) {
      const group=driveGroup(part.name);
      if (!group) continue;
      const axis=group==='Differential'?'z':'x';
      rotors.push({part, group, axis, rest:part.rotation[axis]});
    }
    selector.value='original';
    update();
  }
  view.addEventListener('change',()=>{
    const circuit=selector.value;
    selectView(view.value);
    selector.value=circuit;
    update();
  });
  selector.addEventListener('change',update);
  gear.addEventListener('change',update);
  leads.addEventListener('click',()=>{
    leads.setAttribute('aria-pressed',String(leads.getAttribute('aria-pressed')!=='true'));
    update();
  });
  button.addEventListener('click',()=>play(!spinning));
  controls.querySelector('#gear-mode').addEventListener('click',()=>selectView(active==='gears'?'gearbox':'gears'));
  controls.querySelector('#assembly-mode').addEventListener('click',()=>{
    const circuit=selector.value;
    selectView(({engine:'wiring',intake:'wiring',powertrain:'gearbox',triplex:'bay'})[active] || 'engine');
    if (engineViews.has(active)) {
      selector.value=circuit;
      update();
    }
  });
  return {open,close,get spinning(){return spinning;},tick(dt) {
    if (!spinning) return;
    for (const {part,group,axis} of rotors) part.rotation[axis]+=dt*1.35*train.rates[group];
  }};
}
