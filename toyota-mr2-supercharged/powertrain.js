// Both installations share the rig, engine internals and exterior. Only
// conversion hardware and the SC12-only hardware change with the view.
const drive = /^MR2_(?:Exh_(?:Header_FourToTwo_|Turbo_Header)|Eng_(?!4AGZE_OilCooler|Battery|Coolant|Harness_(?!Starter)|Intercooler|Intake_AirMeter|Accessory_(?:ACGrommets|Leads|ACLines)|Ignition_Coil|ThrottleCable_(?:Actuator|Sheaths)|Supercharger_Discharge|Twin_(?:Intercooler|HotPipe|ColdPipe|Crossover|Inlet|MeterWire)))/;
const assembled = /^MR2_(?:Exh_Turbo_Header|Eng_(?!4AGZE_OilCooler|Battery|Coolant|Harness_(?!Starter)|Accessory_(?:ACGrommets|Leads|ACLines)|Ignition_Coil|ThrottleCable_(?:Actuator|Sheaths)|Twin_(?:MeterWire|IntercoolerMount|InletSupport)))/;
const induction = /^MR2_(?:Exh_Turbo_Header|Eng_(?:Turbo_|Twin_(?!MeterWire|Oil|IntercoolerMount|InletSupport)|Supercharger|Intake_Throttle|IntakePlenum_CastRunners))/;
const airways = /^MR2_Eng_(?:Supercharger|Intercooler|Intake_|IntakePlenum_CastRunners|ThrottleCable_Linkage|Vacuum_(?:Bypass|IdleUp)|Turbo_|Twin_(?!MeterWire|Oil|IntercoolerMount|InletSupport))/;
const turbo = /^MR2_Eng_Turbo_/;
const bench = 0xe9ecee;

export function engineViews(THREE) {
  function frame(label, theta, phi, radius, fitAspect, fov, center, isolate, options) {
    return { label, theta, phi, radius, fitAspect, fov, center: new THREE.Vector3(...center),
      isolate, group:'Engine details', ...(isolate && { background:bench }), ...options };
  }
  const twin = { twin:true };
  const raised = { panels:{ engineLid:1 } };
  const pipes = frame('Twincharger system',-2.47,1.816,119,1.14,32,[-57.1,33.6,0],induction,twin);
  const trace = { ...pipes, theta:-2.455, phi:1.54, radius:107, fitAspect:1.14,
    center:new THREE.Vector3(-57.1,32.9,0) };
  return [
    ['engine', frame('Engine bay',3.08,.43,82,1.47,32,[-60.9,40.1,0],null,
      { ...raised, reference:'photo-4a-gze-supercharged-engine' })],
    ['powertrain', frame('Twincharged 4A-GZE',-.774,1.241,106,1.21,32,[-56.61,29.3,-.6],assembled,twin)],
    ['twincharger', pipes],
    ['airflow', { ...trace, label:'Two stages', flow:'compound' }],
    ['bypass', { ...trace, label:'SC12 bypass', flow:'bypass' }],
    ['turbo', frame('Turbocharger',-2.05346,1.3495,35.8,.93,29,[-44.1,21.75,3.2],turbo,twin)],
    ['rotor', frame('Turbo internals',-2.78,1.27,16.,1.38,29,[-44.33,22.78,3.8],
      /^MR2_Eng_Turbo_(?:Cartridge|Impeller|TurbineWheel)/,twin)],
    ['impeller', frame('Compressor wheel',-2.20787,1.3115,9.96,.944,29,[-44.69,22.98,.212],
      /^MR2_Eng_Turbo_Impeller/,twin)],
    ['exhaust', frame('Turbo and manifold',-.59,1.26,57,.83,34,[-45.7,26.4,6.8],
      /^MR2_(?:Eng_Turbo_|Exh_Turbo_Header)/,twin)],
    ['filter', frame('Filter and air meter',-2.61,1.1,54,1.41,30,[-44.78,23.28,-7.44],
      /^MR2_Eng_(?:Turbo_|Twin_Inlet|Twin_MeterWire)/,twin)],
    ['connector', frame('Air meter connector',2.4,.95,9.7,1.58,30,[-48.111,25.278,-12.833],
      /^MR2_Eng_Twin_(?:Inlet|MeterWire)/,twin)],
    ['elbow', frame('Bypass valve',-2.749,.807,36.4,1.5,26,[-61.222,42.056,-1.944],null,{ ...raised, ...twin })],
    ['wiring', frame('Ignition leads',2.69,.78,40,1.47,31,[-56.50,40.8,10.1],null,
      { ...raised, reference:'photo-ignition-leads-and-plug-boots' })],
    ['loom', frame('Engine harness',2.95,.65,114,1.21,30,[-57.1,34,1.6],
      /^MR2_Eng_(?:Harness|Ignition|Battery|Accessory_Leads|Twin_MeterWire)/,{drawingPage:1063})],
    ['longblock', frame('Accessory drive',2.18,1.05,104,.963,34,[-57.4,28.5,8.5],drive,
      {reference:'photo-4a-gze-accessory-drive'})],
    ['clutch', frame('Flywheel and clutch',-1.947,1.219,89,1.0,31,[-57.25,28.5,6.5],drive)],
    ['blower', frame('SC12 supercharger',2.56,1.2,38,1.16,34,[-67.33,28.7,15.4],
      /^MR2_Eng_Supercharger_(?:SC12|Clutch)/,
      {hide:/^MR2_Eng_Supercharger_SC12_Outlet/,reference:'photo-4a-gze-accessory-drive'})],
    ['intake', frame('Intake plumbing',2.52,1.09,106,1.12,31,[-58.7,31.3,-.5],airways,
      {reference:'photo-intercooler-and-clamped-charge-hoses'})],
  ];
}

// Reparent spare batches at their original local transform. All common
// components stay in a single scene, including the animated engine lid.
export function mountVariants(gltf) {
  for (const group of gltf.scenes[1]?.children || []) {
    const mount = group.userData.mount;
    if (!mount) continue;
    const pivot = gltf.scene.getObjectByName(mount);
    if (pivot) pivot.add(...group.children.slice());
  }
}

const components = [
  [/Exh_Turbo_Header_Deflector/, 'Manifold heat shield', 'Stamped shield above the cast runners'],
  [/Exh_Turbo_Header/, 'Turbo exhaust manifold', 'Four exhaust runners converge at the turbine inlet'],
  [/Exh_Turbo_Downpipe_OxygenLead/, 'Oxygen sensor lead', 'Heat sleeve and four conductors to the bulkhead loom'],
  [/Exh_Turbo_Downpipe_OxygenSensor/, 'Oxygen sensor', 'Flanged probe just downstream of the turbine'],
  [/Exh_Turbo_Downpipe_QuickClamp/, 'V-band clamp', 'Closes the turbine outlet joint'],
  [/Exh_Turbo_Downpipe/, 'Turbo downpipe', 'From the turbine outlet to the catalytic converter'],
  [/Eng_Turbo_Impeller/, 'Compressor wheel', 'The turbine drives these blades through a shared shaft'],
  [/Eng_Turbo_TurbineWheel/, 'Turbine wheel', 'Exhaust gas turns the wheel on the hot end of the shaft'],
  [/Eng_Turbo_Cartridge/, 'Turbo bearing housing', 'An oil feed above the shaft and a drain below it'],
  [/Eng_Turbo_Wastegate/, 'Wastegate actuator', 'The diaphragm moves a linkage on the turbine housing'],
  [/Eng_Turbo_Turbine/, 'Turbine housing', 'Routes exhaust from the four runners through the turbine'],
  [/Eng_Turbo_/, 'Turbo compressor', 'Stage 1 sends pressurized air through the throttle to the SC12'],
  [/Eng_Twin_.*Clamp/, 'Hose clamp', 'Slotted stainless band and worm screw'],
  [/Eng_Twin_IntercoolerMount/, 'Intercooler bracket', 'Rubber isolator on a folded mounting shelf'],
  [/Eng_Twin_IntercoolerBeads/, 'Intercooler weld', 'Aluminum seam along the tapered end tank'],
  [/Eng_Twin_IntercoolerCore/, 'Intercooler core', 'Removes heat after compression so denser air reaches the engine'],
  [/Eng_Twin_Intercooler/, 'Intercooler end tanks', 'The SC12 and bypass share the inlet tank. The opposite tank feeds the plenum.'],
  [/Eng_Twin_HotPipe/, 'Turbo discharge', 'Connects the compressor outlet directly to the red coupler at the throttle'],
  [/Eng_Twin_ColdPipe/, 'Intercooler outlet', 'Cooled air flows through the blue coupler to the plenum elbow'],
  [/Eng_Twin_Crossover/, 'Supercharger discharge', 'Carries the twice-compressed air up into the intercooler'],
  [/Eng_Twin_PlenumBend/, 'HKS-style cast elbow', 'Delivers cooled air from the intercooler to the intake plenum'],
  [/Eng_Twin_BypassReturn/, 'Bypass pipe', 'Connects the throttle outlet to the bypass valve beside the intercooler'],
  [/Eng_Twin_Bypass_abvSignal/, 'Pressure signal hose', 'Connects the diaphragm to the plenum neck'],
  [/Eng_Twin_Bypass/, 'Supercharger bypass valve', 'Routes air around the SC12 and into the same intercooler'],
  [/Eng_Twin_InletPod/, 'Air filter', 'Domed foam element beneath a formed metal screen'],
  [/Eng_Twin_InletSupport/, 'Air meter support', 'Isolated bracket over the transaxle'],
  [/Eng_Twin_InletVaneMeter/, 'Vane air flow meter', 'Measures incoming air before the turbo compressor'],
  [/Eng_Twin_Inlet/, 'Turbo inlet', 'Clamped intake duct between the meter and compressor'],
  [/Eng_Twin_MeterWire/, 'Air meter wiring', 'Seven conductors from the keyed connector to the engine loom'],
  [/Eng_Twin_OilFeed/, 'Turbo oil feed', 'Braided line from the filter adapter to the bearing housing'],
  [/Eng_Twin_OilReturn/, 'Turbo oil return', 'A separate gravity drain leads down to the sump'],
  [/Eng_Harness_Starter/, 'Reduction starter', 'Solenoid, offset motor and pinion beside the E51'],
  [/Eng_Clutch_Flywheel_RingGear/, 'Starter ring gear', 'The starter pinion engages this toothed rim'],
  [/Eng_Clutch_Flywheel/, 'Flywheel', 'Fastened to the end of the crankshaft'],
  [/Eng_Clutch_Disc/, 'Clutch disc', 'Splined hub, torsion springs and friction linings'],
  [/Eng_Clutch_Cover_Diaphragm|Eng_Clutch_Cover_Fingers/, 'Diaphragm spring', 'The release bearing pushes against the inner fingers'],
];

export function describeEngine(name, mode, view) {
  if (!/^MR2_(?:Eng_|Exh_Turbo_)/.test(name)) return;
  if (mode === 'twin') {
    if (view === 'bypass') {
      if (name.includes('Eng_Turbo_Compressor')) {
        return { title:'Turbo compressor', spec:'The turbo supplies the boost while the bypass valve is open' };
      }
      if (name.includes('Supercharger_SC12')) {
        return { title:'SC12 supercharger', spec:'The open valve routes air around the SC12 and into the intercooler' };
      }
      if (name.includes('Twin_Crossover') && !name.includes('Clamp')) {
        return { title:'Supercharger discharge', spec:'In bypass mode, air enters the cooler through a separate port' };
      }
    }
    if (name.includes('Supercharger_SC12_Outlet')) {
      return { title:'SC12 outlet', spec:'The discharge pipe rises from this port to the intercooler inlet' };
    }
    if (name.includes('Supercharger_SC12')) {
      return { title:'SC12 supercharger', spec:'Stage 2 raises the pressure of the air supplied by the turbo' };
    }
    if (name.includes('Intake_Throttle')) {
      return { title:name.includes('Elbow') ? 'Throttle inlet' : 'Throttle body',
        spec:'The throttle meters air from the turbo compressor into the SC12 or its bypass' };
    }
    if (name.includes('IntakePlenum_CastRunners')) {
      return { title:'Intake plenum', spec:'Distributes cooled air to the four cylinders' };
    }
    if (name.includes('Harness_AirMeter')) {
      return { title:'Air meter loom', spec:'The branch runs down to the meter ahead of the turbo' };
    }
  }
  for (const [pattern,title,spec] of components) if (pattern.test(name)) return { title, spec };
}

// The exported meshes use full-car coordinates relative to the engine pivot.
// Move the origins of the two wheels onto their common shaft once. This
// preserves parent, pick targets, material batches and drag offsets.
export function turboRotor(THREE, wake) {
  const button = document.getElementById('spin-turbo');
  const wheels = [];
  let active = false, angle = 0;
  function attach(car) {
    const center = new THREE.Vector3(-798 / 18, 410 / 18, 0);
    car.traverse(o => {
      if (!o.isMesh || !/^MR2_Eng_Turbo_(?:Impeller|TurbineWheel)_/.test(o.name)) return;
      o.geometry.translate(-center.x, -center.y, 0);
      o.position.add(center);
      wheels.push(o);
    });
  }
  function spin(value) {
    active = value;
    button.setAttribute('aria-pressed',String(active));
    button.textContent = active ? 'Pause' : 'Spin shaft';
    wake(true);
  }
  function select(detail) {
    button.hidden = !wheels.length || !['rotor','turbo','impeller'].includes(detail);
    if (button.hidden && (active || angle)) {
      angle = 0;
      for (const mesh of wheels) mesh.rotation.z = 0;
      spin(false);
    }
  }
  function tick(dt) {
    // Slow enough to inspect individual blades, independent of engine rpm.
    if (!active) return;
    angle = (angle + Math.min(.05,dt) * 1.1) % (2 * Math.PI);
    for (const mesh of wheels) mesh.rotation.z = angle;
  }
  button.addEventListener('click', () => spin(!active));
  return { attach, select, tick, get spinning() { return active; } };
}

// The CAD centre lines travel in the GLB with the pipes. Project them only
// when the camera or model moves. SVG animates the dashes while WebGL sleeps.
// Keep the physical path names with the matching colours. Both routes
// join at the intercooler inlet and share the entire cooled return.
const flowColors = {
  filter:'#415669', charge:'#b85407', throttle:'#b85407', supercharger:'#b85407',
  discharge:'#b02128', bypass:'#743bb0', intercooler:'#007586', manifold:'#0069a6',
};
const flowLabels = [
  ['Filter',[-798,380,410],'filter'],
  ['Turbo',[-798,-33,410],'charge'],
  ['Throttle',[-1244,-165,622],'throttle'],
  ['SC12',[-1222,-275,516],'discharge'],
  ['Intercooler',[-1150,265,771],'intercooler'],
  ['Plenum',[-1190,-78,634],'manifold'],
];
const bypassLabel = ['Bypass',[-1110,64,753],'bypass'];
const steps = {
  Turbo: {
    paths:['filter','charge','throttle'],
    text:'Exhaust drives the turbo. Its compressor sends pressurized air straight to the throttle.',
  },
  SC12: {
    paths:['supercharger','discharge'],
    text:'The belt-driven SC12 responds at low rpm. As the turbo builds boost, the SC12 raises the pressure again.',
  },
  Bypass: {
    paths:['bypass'],
    text:'The open valve sends air from the throttle directly to the intercooler inlet, around the SC12.',
  },
  Intercooler: {
    paths:['intercooler'],
    text:'Air loses heat as it crosses the core. At the same pressure, cooler air carries more oxygen per litre.',
  },
  Plenum: {
    paths:['manifold'],
    text:'The plenum feeds all four cylinders. More oxygen lets the engine burn more fuel and make more torque.',
  },
};

export function airGuide(THREE) {
  const panel = document.getElementById('air-guide');
  const svg = document.getElementById('air-graphic');
  const note = document.getElementById('air-note');
  const controls = document.getElementById('air-steps');
  const explanation = document.getElementById('air-explanation');
  const tools = document.getElementById('photo-tools-3d');
  const v = new THREE.Vector3();
  const modelPoint = ([x,y,z]) => new THREE.Vector3(x/18,z/18,-y/18);
  let frame, active = '', selected = '';
  const badges = [], lines = [];
  function element(tag, attributes, owner = svg) {
    const node = document.createElementNS(svg.namespaceURI,tag);
    for (const [k,v] of Object.entries(attributes)) node.setAttribute(k,v);
    owner.append(node);
    return node;
  }
  function attach(car) {
    const waypoints = car.userData.airflow;
    if (!waypoints || !Object.keys(flowColors).every(name => waypoints[name]?.length)) return;
    car.traverse(o => {
      if (!frame && o.isMesh && o.name.startsWith('MR2_Eng_Turbo_Compressor_')) frame = o;
    });
    for (const [name,color] of Object.entries(flowColors)) {
      const layer = element('g', { 'data-path':name });
      const base = element('path',{class:'air-rim'},layer);
      const route = element('path',{class:'air-track',stroke:color},layer);
      const dash = element('path',{class:'air-dash'},layer);
      const arrow = element('path',{stroke:'white','stroke-width':1.4},layer);
      arrow.style.fill=color;
      lines.push({name,layer,base,route,dash,arrow,points:waypoints[name].map(modelPoint)});
    }
    for (let i=0;i<flowLabels.length;i++) {
      const line = element('path',{class:'air-leader'});
      const dot = element('circle',{r:3.6,stroke:'#fff','stroke-width':1.4});
      const group = element('g',{});
      const box = element('rect',{x:0,y:-13,height:26,rx:5},group);
      const index = element('circle',{cx:13,cy:0,r:9},group);
      const number = element('text',{x:13,y:4,class:'air-index'},group);
      number.textContent = i+1;
      const title = element('text',{x:28,y:4,class:'air-name'},group);
      badges.push({line,dot,group,box,index,title});
    }
    for (const name of Object.keys(steps)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = name;
      button.dataset.step = name;
      button.setAttribute('aria-controls','air-graphic air-note');
      button.style.setProperty('--step-color',flowColors[steps[name].paths.at(-1)]);
      button.addEventListener('click', () => highlight(selected === name ? '' : name));
      controls.append(button);
    }
  }
  function highlight(name) {
    selected = name;
    const step = steps[name];
    for (const button of controls.children) {
      button.setAttribute('aria-pressed',String(button.dataset.step === name));
    }
    for (const line of lines) {
      line.layer.classList.toggle('air-muted',!!step && !step.paths.includes(line.name));
    }
    for (const b of badges) {
      b.group.classList.toggle('air-selected',!!step && step.paths.includes(b.path));
    }
    note.textContent = step?.text ?? (active === 'compound'
      ? 'The turbo compresses the air first. The SC12 supercharger compresses it again. The intercooler comes after both stages.'
      : 'The bypass skips the SC12. Air from the turbo still passes through the intercooler before reaching the plenum.');
  }
  function select(kind) {
    if (!frame || active === kind) return;
    active = kind;
    panel.hidden = !kind;
    panel.style.visibility = '';
    if (!kind) return;
    const through = kind === 'compound';
    const skip = through ? 'Bypass' : 'SC12';
    for (const button of controls.children) button.hidden = button.dataset.step === skip;
    for (const {name,layer} of lines) {
      layer.setAttribute('display',steps[skip].paths.includes(name) ? 'none' : 'inline');
    }
    const names = [];
    for (const [i,b] of badges.entries()) {
      const [text,xyz,n] = !through && flowLabels[i][0] === 'SC12' ? bypassLabel : flowLabels[i];
      names.push(text);
      b.path = n;
      b.target = modelPoint(xyz);
      b.index.setAttribute('fill',flowColors[n]);
      b.dot.setAttribute('fill',flowColors[n]);
      b.title.textContent = text;
      b.width = Math.ceil(b.title.getComputedTextLength())+38;
      b.box.setAttribute('width',b.width);
    }
    svg.setAttribute('aria-label',names.join(' → '));
    highlight('');
  }
  // Fit the isolated assembly between the toolbar and the explanation. Keep
  // room for the label rows on phones and for two columns on wider screens.
  function fit() {
    if (!active || !frame) return null;
    const w=innerWidth, h=innerHeight;
    const top=tools.getBoundingClientRect().bottom+6;
    const bottom=explanation.getBoundingClientRect().top-6;
    if (bottom<=top) return null;
    const rows=w<880 && h>w;
    const width=Math.max(150,w-(rows ? 32 : 254));
    const height=Math.max(82,bottom-top-(rows ? 88 : 0));
    const scale=Math.max(.92,1.05*h/width,.55*h/height);
    return { top, bottom, rows, scale, offsetY:(top+bottom)/h-1 };
  }
  function project(camera, displaced, layout) {
    if (!active || !frame) return;
    // Keep an independently moved pipe from being mistaken for a connection.
    panel.style.visibility = displaced ? 'hidden' : '';
    if (displaced || !layout) return;
    const w=innerWidth, h=innerHeight;
    const header = layout.top + 13;
    const foot = layout.bottom - 13;
    const short = h<540;
    const bounds = [header, Math.max(foot,header+26)];
    function point(p) {
      v.copy(p).applyMatrix4(frame.matrixWorld).project(camera);
      return [(v.x+1)*w*.5,(1-v.y)*h*.5,v.z];
    }
    for (const {layer,base,route,dash,arrow,points} of lines) {
      if (layer.getAttribute('display')==='none') continue;
      let d='',pen='M',length=0;
      const drawn=[];
      for (const p of points) {
        const [x,y,z] = point(p);
        if (z>1 || z< -1 || Math.abs(x)>w*4 || Math.abs(y)>h*4) { pen='M'; continue; }
        d+=pen+x.toFixed(1)+' '+y.toFixed(1);
        if (pen==='L') {
          const [px,py]=drawn[drawn.length-1];
          length+=Math.hypot(x-px,y-py);
        }
        drawn.push([x,y,length]);
        pen='L';
      }
      for (const el of [base,route,dash]) el.setAttribute('d',d);
      let head='';
      if (length>46) {
        const spacing=w<680 ? 88 : 144;
        const count=Math.max(1,Math.floor(length/spacing));
        for (let k=0;k<count;k++) {
          const j=drawn.findIndex(p=>p[2]>=length*(k+.5)/count);
          if (j<1) continue;
          const [x,y]=drawn[j], [prevX,prevY]=drawn[j-1];
          const scale=(w<680 ? .82 : 1)/Math.max(.02,Math.hypot(x-prevX,y-prevY));
          const u=(x-prevX)*scale, v=(y-prevY)*scale;
          head+='M'+(x+6.6*u)+' '+(y+6.6*v)+'L'+(x-5.8*u+5.8*v)+' '+(y-5.8*v-5.8*u)+
            'L'+(x-5.8*u-5.8*v)+' '+(y-5.8*v+5.8*u)+'Z';
        }
      }
      arrow.setAttribute('d',head);
    }
    // Place labels on the perimeter with short leaders. Keep the two columns
    // disjoint and sort each by screen Y so leaders do not exchange places.
    const all=badges.map(b=>({b,p:point(b.target)}));
    const visible=all.filter(({p:[x,y,z]})=>x>=0 && x<w && y>0 && y<h && Math.abs(z)<1);
    for (const item of all) for (const el of [item.b.group,item.b.line,item.b.dot]) {
      el.setAttribute('display',visible.includes(item)?'inline':'none');
    }
    function place({b,p},x,y,edgeX,edgeY) {
      b.dot.setAttribute('cx',p[0]);
      b.dot.setAttribute('cy',p[1]);
      b.line.setAttribute('d','M'+p[0]+' '+p[1]+'L'+edgeX+' '+edgeY);
      b.group.setAttribute('transform','translate('+x+' '+y+')');
    }
    // On phones, use two rows outside the parts instead of covering the
    // filter or a charger with a label. Leaders move with the actual parts.
    if (layout.rows) {
      visible.sort((a,b)=>a.p[1]-b.p[1]);
      const split=Math.ceil(visible.length/2);
      for (const [i,row] of [visible.slice(0,split),visible.slice(split)].entries()) {
        if (!row.length) continue;
        row.sort((a,b)=>a.p[0]-b.p[0]);
        const edge=i ? Math.max(...row.map(t=>t.p[1])) : Math.min(...row.map(t=>t.p[1]));
        const y=i ? Math.min(bounds[1],edge+72) : Math.max(bounds[0],edge-72);
        const width=row.reduce((acc,t)=>acc+t.b.width,0);
        const gap=Math.min(34,Math.max(3,(w-10-width)/Math.max(row.length-1,1)));
        let x=(w-width-gap*(row.length-1))/2;
        for (const item of row) {
          const bw=item.b.width;
          place(item,x,y,x+bw*.5,y+(i?-13:13));
          x+=bw+gap;
        }
      }
      return;
    }
    visible.sort((a,b)=>a.p[0]-b.p[0]);
    const split=Math.ceil(visible.length/2);
    const gap=Math.min(short ? 32 : 46,(bounds[1]-bounds[0])/Math.max(1,split-1));
    for (const [i,list] of [visible.slice(0,split),visible.slice(split)].entries()) {
      if (!list.length) continue;
      const side=i ? 1 : -1;
      const edge=side>0 ? Math.max(...list.map(t=>t.p[0])) : Math.min(...list.map(t=>t.p[0]));
      const maxWidth=Math.max(...list.map(t=>t.b.width));
      const margin=w*.5+side*(.515*h/layout.scale+12);
      const aim=edge+side*(short ? 56 : 95);
      const x=side>0 ? Math.min(w-maxWidth-7,Math.max(aim,margin))
                     : Math.max(maxWidth+7,Math.min(aim,margin));
      list.sort((a,b)=>a.p[1]-b.p[1]);
      let prev=bounds[0]-gap;
      for (const [j,{b,p}] of list.entries()) {
        const spread=(j-(list.length-1)*.5)*(w<650 ? 98 : 45);
        const y=Math.min(bounds[1]-gap*(list.length-1-j),Math.max(prev+gap,p[1]+spread));
        prev=y;
        place({b,p},x-(side<0 ? b.width : 0),y,x,y);
      }
    }
  }
  return {attach,select,fit,project};
}
