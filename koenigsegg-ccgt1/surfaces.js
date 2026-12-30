// Supplement the original diffuse and specular maps with reflections of nearby
// light panels. Distances are in car lengths so parallax survives orbit and zoom.
export const paint = /^Body_paint/i;
const glazing = /^Glazing/i;

// Relax small changes in the normal field across shared triangles. The model's
// split vertices at shut lines and hard edges stay separate. Positions, UVs,
// crease boundaries and all panel clearances remain intact.
function fairNormals(geometry) {
  const {normal} = geometry.attributes;
  const index = geometry.index?.array;
  if (!index || !normal || normal.isInterleavedBufferAttribute || normal.normalized) return;
  const n = normal.array;
  const sum = new Float32Array(n.length);
  const weights = new Float32Array(normal.count);
  function edge(a, b) {
    const i = a * 3, j = b * 3;
    const dot = n[i]*n[j] + n[i+1]*n[j+1] + n[i+2]*n[j+2];
    if (dot < .973) return;
    const w = (dot - .973) / .027;
    weights[a] += w;
    weights[b] += w;
    for (let k=0; k<3; k++) {
      const delta = w * (n[j+k] - n[i+k]);
      sum[i+k] += delta;
      sum[j+k] -= delta;
    }
  }
  for (let i=0; i<index.length; i+=3) {
    edge(index[i],index[i+1]);
    edge(index[i+1],index[i+2]);
    edge(index[i+2],index[i]);
  }
  for (let v=0; v<weights.length; v++) {
    const blend = .43 / Math.max(6, weights[v]);
    const i = v * 3;
    const x = n[i] + sum[i]*blend, y = n[i+1] + sum[i+1]*blend, z = n[i+2] + sum[i+2]*blend;
    const s = 1 / (Math.sqrt(x*x+y*y+z*z) || 1);
    n[i]=x*s; n[i+1]=y*s; n[i+2]=z*s;
  }
  normal.needsUpdate = true;
}

const panels = `
  // Intersect a world-space reflection ray with the ceiling and side banks.
  // Feather the source edges with distance and the surface's specular spread.
  vec3 ray = inverseTransformDirection(reflect(-geometryViewDir, geometryNormal), viewMatrix);
  vec3 origin = (cameraPosition - (vec4(vViewPosition,0.0) * viewMatrix).xyz) * studioScale;
  float tCeiling = (0.98-origin.y)/max(ray.y,0.001);
  vec2 top = origin.xz + ray.xz*tCeiling;
  vec2 distances = (vec2(0.93)-origin.xz*sign(ray.xz))/max(abs(ray.xz),vec2(0.001));
  float tWall = min(distances.x,distances.y);
  vec3 wall = origin + ray*tWall;
  float edge = 0.038 + studioBlur * clamp(tWall,0.0,2.0);
  float span = 1.0-smoothstep(0.55,0.95,min(abs(wall.x),abs(wall.z)));
  float band = abs(wall.y - 0.51 + 0.075 * wall.x);
  float sideLight = (1.0-smoothstep(0.046,0.046+edge,band)) * span;
  float sideGlow = (1.0-smoothstep(0.0,0.43,band)) * span;
  float flag = (1.0-smoothstep(0.068,0.14,abs(wall.y-0.18))) * span;
  float ceilingEdge = 0.127 + studioBlur * clamp(tCeiling,0.0,2.0);
  float overhead = (1.0-smoothstep(0.081,0.081+ceilingEdge,abs(abs(top.y)-0.38))) *
                   (1.0-smoothstep(0.53,0.89,abs(top.x))) * step(0.01,ray.y);
  float fresnelGain = 0.04 + 0.96 * pow(1.0-saturate(dot(geometryViewDir,geometryNormal)),5.0);
  float radiance = (1.22*sideLight + 0.39*sideGlow + 1.18*overhead) *
                   studioGain * min(fresnelGain,0.51) * step(0.0,tWall);
  reflectedLight.indirectSpecular *= 1.0 - 0.58 * flag * min(1.0,studioGain);
  reflectedLight.indirectSpecular += vec3(0.94,0.977,1.0) * radiance;
`;

function reflectPanels(m, scale, gain, glass) {
  const compile = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  m.customProgramCacheKey = () => key + '|studio-panels';
  m.onBeforeCompile = function(shader, renderer) {
    compile.call(this, shader, renderer);
    shader.uniforms.studioScale = {value:scale};
    shader.uniforms.studioGain = {value:gain};
    shader.uniforms.studioBlur = {value:glass ? .032 : Math.max(.035,m.clearcoatRoughness || .08)};
    shader.fragmentShader = 'uniform float studioScale, studioGain, studioBlur;\n' +
      shader.fragmentShader.replace('#include <lights_fragment_end>',
        '#include <lights_fragment_end>\n{\n' + panels + '\n}');
  };
}

export function finishSurfaces(model, length, paintGain, windowGain) {
  const intake = {value:1};
  const geometries = new Set(), materials = new Set(), contact = new Set(), finishes = new Set();
  model.traverse(o => {
    if (!o.isMesh || !o.material?.isMeshStandardMaterial) return;
    const m = o.material;
    if (o.geometry.hasAttribute("_contact") && !contact.has(m)) {
      contact.add(m);
      contactLight(m);
    }
    if (!finishes.has(m)) {
      finishes.add(m);
      runningLights(m, length < 10 ? 1000 : 18);
      if (m.name === 'Glazing_skylight') intakeReflection(m,intake);
      finishGrain(m, length < 10 ? 1000 : 18);
      if (/^(Footwell carpet|Carbon_twill_inner_cell|Carbon_twill_inner_door|Carbon_twill_cockpit|Dash Alcantara|Graphite Alcantara|Satin vent trim|Speaker shadow)/i.test(m.name))
        cabinLight(m);
      if (paint.test(m.name) || /Carbon_twill|carbon inlet|braided cable|carbon . cockpit/i.test(m.name)) finishWeave(m, paint.test(m.name));
    }
    const glass = glazing.test(m.name);
    if (!glass && !paint.test(m.name)) return;
    // A null gain preserves authored normals and a model-specific reflection
    // shader. Contact light and upholstery grain still apply to the model.
    if ((glass ? windowGain : paintGain) === null) return;
    if (!geometries.has(o.geometry)) {
      geometries.add(o.geometry);
      fairNormals(o.geometry);
    }
    if (materials.has(m)) return;
    materials.add(m);
    reflectPanels(m, 1 / length, glass ? windowGain : paintGain, glass);
  });
  return intake;
}

// Short-range visibility is stored independently of the paint and vertex colors.
// Preserve every car's existing glazing, x-ray and enclosure shader callbacks.
function contactLight(material) {
  const compile = material.onBeforeCompile;
  const key = material.customProgramCacheKey();
  material.customProgramCacheKey = () => key + '|assembly-contact';
  material.onBeforeCompile = function(shader, renderer) {
    compile.call(this, shader, renderer);
    shader.vertexShader = 'attribute float _contact; varying float localContact;\n' +
      shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\nlocalContact = _contact;');
    shader.fragmentShader = 'varying float localContact;\n' +
      shader.fragmentShader.replace('#include <aomap_fragment>', `
        #include <aomap_fragment>
        reflectedLight.indirectDiffuse *= 1.0 - 0.78 * localContact;
        reflectedLight.indirectSpecular *= 1.0 - 0.75 * localContact;
        #ifdef USE_CLEARCOAT
          clearcoatSpecularIndirect *= 1.0 - 0.72 * localContact;
        #endif
      `);
  };
}

// Subtle grain on bare castings, rubber and upholstery. Use object coordinates
// so the pattern follows a part when detached. Fade before the grain becomes
// smaller than the pixel footprint. Keep existing color and normal maps intact.
function finishGrain(m, millimetres) {
  if (m.map || m.normalMap || m.roughnessMap || m.transparent) return;
  let pitch, strength;
  if (/cast[ _]?(alum|iron|steel|case|housing)|casting|powertrain cast|aluminum_cast|engine_turbo_cast/i.test(m.name)) {
    pitch = 1.25; strength = .135;
  } else if (/leather|vinyl|cabin_seat_insert/i.test(m.name) && !/seam|thread|welt/i.test(m.name)) {
    pitch = 1.65; strength = .105;
  } else if (/alcantara/i.test(m.name)) {
    pitch = 1.53; strength = .30;
  } else if (/carpet/i.test(m.name)) {
    pitch = 2.4; strength = .24;
  } else if (/Trofeo|EPDM|boot|rubber[ _]hose/i.test(m.name)) {
    pitch = 1.15; strength = .075;
  } else return;
  const compile = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  m.customProgramCacheKey = () => key + '|studio-grain';
  m.onBeforeCompile = function(shader, renderer) {
    compile.call(this, shader, renderer);
    shader.uniforms.grainRate = {value:millimetres / pitch};
    shader.uniforms.grainStrength = {value:strength};
    shader.vertexShader = 'uniform float grainRate; varying vec3 grainPoint;\n' +
      shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\ngrainPoint = position * grainRate;');
    shader.fragmentShader = `
      uniform float grainStrength;
      varying vec3 grainPoint;
      float grainHash(vec3 cell) {
        vec3 p = fract(cell * vec3(.1031,.11369,.13787));
        p += dot(p,p.yzx+19.19);
        return fract((p.x+p.y)*p.z);
      }
      float grainValue(vec3 p) {
        vec3 c = floor(p);
        vec3 w = smoothstep(vec3(0.), vec3(1.),fract(p));
        vec3 a = vec3(1.,0.,0.);
        return mix(
          mix(mix(grainHash(c),grainHash(c+a),w.x),
              mix(grainHash(c+a.zxy),grainHash(c+a+a.zxy),w.x),w.y),
          mix(mix(grainHash(c+a.yzx),grainHash(c+a+a.yzx),w.x),
              mix(grainHash(c+a.zxy+a.yzx),grainHash(c+1.),w.x),w.y),w.z) - .5;
      }
    ` + shader.fragmentShader.replace('#include <roughnessmap_fragment>', `
      #include <roughnessmap_fragment>
      {
        float weight = 1.-smoothstep(.38,1.42,length(fwidth(grainPoint)));
        if (weight > 0.) {
          float grain = weight * grainStrength * grainValue(grainPoint);
          roughnessFactor = clamp(roughnessFactor + grain, .05, 1.);
          diffuseColor.rgb *= 1. + grain;
          ${/alcantara/i.test(m.name) ? `
            float nap = .34*grainValue(grainPoint*.144)+.31*grainValue(grainPoint*.032);
            diffuseColor.rgb *= 1.+nap;
            roughnessFactor = clamp(roughnessFactor+.145*nap,.48,1.);
          ` : ''}
        }
      }`);
  };
}

// Subtle crossed tows, in object space so the weave stays attached as the
// panels separate. Fade both lobes when the strands are smaller than a pixel.
function finishWeave(m, light) {
  const compile = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  const inlet = /^Carbon inlet/i.test(m.name);
  const blade = /^Carbon_twill_(rocker|splitter)$/.test(m.name);
  if (blade) {
    m.metalness = .38;
    m.roughness = .31;
    m.clearcoat = .54;
    m.clearcoatRoughness = .15;
  }
  const rear = /^Carbon_twill_(valance|fence|wing)$/.test(m.name);
  m.customProgramCacheKey = () => key + (light ? '|paint' : blade ? '|blade-twill' : inlet ? '|chevron' : rear ? '|rear-carbon' : '|carbon');
  m.onBeforeCompile = function(shader, renderer) {
    compile.call(this, shader, renderer);
    shader.vertexShader = 'varying vec3 strand;\n' +
      shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nstrand = position * 4.0;');
    shader.fragmentShader = 'varying vec3 strand;\n' +
      shader.fragmentShader.replace('#include <roughnessmap_fragment>', `
        #include <roughnessmap_fragment>
        {
          vec2 uvTow = vec2(strand.x + strand.y * .67, strand.z - strand.y * .75);
          ${blade ? 'uvTow = vec2(strand.x*.83, strand.z*.76 - strand.y*.86);' : ''}
          ${inlet ? 'uvTow = vec2(strand.x*.83 + strand.y*.55, abs(strand.z)*.74 - strand.y*.43);' : ''}
          ${rear ? 'uvTow = vec2(strand.x*.64 + strand.y*.66, strand.z*.63);' : ''}
          float detail = 1. - smoothstep(.18, .90, length(fwidth(uvTow)));
          vec2 reps = 6.283185 * vec2(uvTow.x - uvTow.y, uvTow.x + uvTow.y);
          float thread = smoothstep(-.30,.30,sin(.5*reps.x)*cos(.5*reps.y));
          float tow = (mix(.6 * sin(reps.y), sin(reps.x), thread) + .34 * cos(.5*reps.x)) * detail;
          ${inlet ? 'tow = (.75*sin(reps.x) + .25*sin(reps.y)*cos(.5*reps.x))*detail;' : ''}
          diffuseColor.rgb *= 1. + tow * ${light ? '.079' : blade ? '.84' : inlet || rear ? '.71' : '.55'};
          roughnessFactor = clamp(roughnessFactor + tow * ${light ? '.026' : blade ? '.18' : rear ? '.20' : '.14'}, .05, 1.);
        }`);
  };
}
// The local rear panel picks up the six running lights. Keep the falloff in
// object space so the bumper and the wing can separate during disassembly.
// Distance to the projected light pipes at the protective cover. The
// geometry lives on the clamshell so spill must move in its local frame.
function headlampCover(m) {
  const prior = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  m.customProgramCacheKey = () => key + '|ccgt1-optics';
  m.onBeforeCompile = function(shader, renderer) {
    prior.call(this, shader, renderer);
    const varyings = 'varying vec3 coverPoint, eyeLocal;\n';
    shader.vertexShader = varyings + shader.vertexShader.replace('#include <project_vertex>', `
      #include <project_vertex>
      coverPoint = 18. * position;
      eyeLocal = inverseTransformDirection(-mvPosition.xyz, modelViewMatrix);
    `);
    shader.fragmentShader = varyings + `
      float pipeDistance(vec3 p, vec3 a, vec3 b, vec3 ray) {
        vec3 u = cross(ray, p-a), v = cross(ray, b-a);
        return length(u-v*clamp(dot(u,v)/max(dot(v,v),.001),0.,1.));
      }
    ` + shader.fragmentShader.replace('#include <opaque_fragment>', `
      vec3 pt = coverPoint, ray = normalize(eyeLocal);
      ray.z *= sign(pt.z);
      pt.z = abs(pt.z);
      float distanceMM = 300.;
      for (int i=0; i<3; i++){
        // Centres sampled from the 3D guide, in pivot-local millimetres.
        vec3 offset = float(i) * vec3(-48.1,14.4,103.);
        vec3 a = vec3(1019.7,-166.7,538.8) + offset;
        vec3 b = vec3(988.8,-156.,604.3) + offset;
        vec3 c = vec3(977.7,-152.1,615.3) + offset;
        vec3 d = vec3(932.4,-115.,623.6) + offset;
        distanceMM = min(distanceMM, min(pipeDistance(pt,a,b,ray),
          min(pipeDistance(pt,b,c,ray), pipeDistance(pt,c,d,ray))));
      }
      float facing = abs(dot(geometryViewDir,geometryNormal));
      float fresnel = pow(1.-facing,3.);
      float scatter = .51 * exp(-.0038 * distanceMM * distanceMM)
                    + .18 * exp(-.00065 * distanceMM * distanceMM);
      scatter *= smoothstep(.08,.38,facing);
      float highlight = min(.43, length(outgoingLight)*.42);
      float gain = clamp(diffuseColor.a / .11,0.,1.);
      diffuseColor.a = gain * min(.79,.115 + .43*fresnel + highlight + scatter*.43);
      outgoingLight = outgoingLight * 1.18 + vec3(.54,.75,1.) * (1.65*scatter + .18*fresnel);
      #include <opaque_fragment>
    `);
  };
}

function runningLights(m, millimetres) {
  if (m.name === 'Lamp_Lens') {
    headlampCover(m);
    return;
  }
  if (/^(Forged wheel face|Bright machining|Turned centre cap)$/.test(m.name)) {
    m.envMapIntensity = m.name === 'Forged wheel face' ? 1.25 : 1.4;
    return;
  }
  if (m.name === 'Daylight LED') {
    m.toneMapped = false;
    m.emissive.setRGB(.91,.97,1);
    m.emissiveIntensity = 1.3;
    return;
  }
  if (/^(Rear_Lightguide|Tail_LED_prism)$/.test(m.name)) {
    m.toneMapped = false;
    m.color.setRGB(.10,.003,.008);
    if (m.name === 'Rear_Lightguide') m.emissive.setRGB(1,.68,.59);
    else m.emissive.setRGB(.92,.001,.005);
    m.emissiveIntensity = 1;
    return;
  }
  if (m.name === 'Garnet_Optic') {
    m.emissive.setRGB(.42,.001,.004);
    m.emissiveIntensity = .46;
    return;
  }
  const wing = m.name === 'Carbon_twill_wing';
  if (!wing && m.name !== 'Body_paint_return') return;
  const compile = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  m.customProgramCacheKey = () => key + (wing ? '|wing-reflection' : '|rear-reflection');
  m.onBeforeCompile = function(shader, renderer) {
    compile.call(this,shader,renderer);
    shader.uniforms.mmPerUnit = {value:millimetres};
    shader.vertexShader = 'uniform float mmPerUnit; varying vec3 lampCoord;\n' +
      shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\nlampCoord = position * mmPerUnit;');
    const spill = wing ? `
      float edge = abs(lampCoord.x + 217.0);
      float wash = 0.27 * exp(-edge * 0.018) + 1.1 * exp(-edge * 0.095);
    ` : `
      float z = abs(lampCoord.z);
      float ring = clamp(floor((z-559.5)/113.0),0.,2.);
      float offset = abs(z - 616.0 - ring * 113.0);
      float x = -1980.0 + ring * 44.0 + 0.42 * (z-615.0-ring*112.0);
      float h = 717.0 + 4.0*ring - lampCoord.y;
      float edge = length(vec2(max(0.,offset-32.), h-37.0));
      float dist = length(vec2(edge, lampCoord.x - x + 7.0));
      float wash = 1.1 * exp(-dist * 0.035) + 6.65 * exp(-dist*dist * .00081);
      wash *= 1.0 - smoothstep(44., 66., offset);
    `;
    shader.fragmentShader = 'varying vec3 lampCoord;\n' +
      shader.fragmentShader.replace('#include <opaque_fragment>', `
        {
          ${spill}
          outgoingLight += vec3(1.,.002,.007) * wash;
        }
        #include <opaque_fragment>
      `);
  };
}

// Reflect the underside of the raised intake in the shallow channel ahead
// of it. Intersect the reflected view ray with the mouth in roof coordinates.
function intakeReflection(m,intake) {
  const compile = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  m.customProgramCacheKey = () => key + '|roof-duct';
  m.onBeforeCompile = function(shader,renderer) {
    compile.call(this,shader,renderer);
    shader.uniforms.intakeGain = intake;
    const varyings = 'varying vec3 roofPoint, roofRay;\n';
    shader.vertexShader = varyings + shader.vertexShader.replace('#include <project_vertex>', `
      #include <project_vertex>
      roofPoint = position * 18.0 + vec3(0.,1090.,0.);
      roofRay = inverseTransformDirection(
          reflect(normalize(mvPosition.xyz),normalize(transformedNormal)),modelViewMatrix);
    `);
    shader.fragmentShader = 'uniform float intakeGain;\n' + varyings + shader.fragmentShader.replace('#include <opaque_fragment>', `
      {
        if (abs(roofPoint.z)<205. && roofPoint.x>-366. && roofRay.x<-.001) {
          float d = (-366. - roofPoint.x) / roofRay.x;
          vec3 strike = roofPoint + d * roofRay;
          vec2 uv = abs(vec2(strike.z / 138., (strike.y - 1120.) / 37.));
          float r = pow(dot(uv*uv,uv*uv),.25);
          float amt = (1.-smoothstep(.96,1.08,r)) * (1.-smoothstep(148.,195.,abs(roofPoint.z)));
          float rim = smoothstep(.83,1.,r);
          outgoingLight = mix(outgoingLight,vec3(.012,.015,.022)+vec3(.35,.008,.01)*rim,amt*.89*intakeGain);
        }
      }
      #include <opaque_fragment>
    `);
  };
}

// Window light falls away below the dashboard. Use the actual height of
// the trim to keep the treatment smooth across the edge of the footwell.
function cabinLight(m) {
  const compile = m.onBeforeCompile;
  const key = m.customProgramCacheKey();
  m.customProgramCacheKey = () => key + '|interior-light';
  m.onBeforeCompile = function(shader,renderer) {
    compile.call(this,shader,renderer);
    shader.vertexShader = 'varying float trimHeight;\n'+
      shader.vertexShader.replace('#include <project_vertex>', `
        #include <project_vertex>
        trimHeight = (modelMatrix*vec4(transformed,1.)).y * 18.;
      `);
    shader.fragmentShader='varying float trimHeight;\n'+
      shader.fragmentShader.replace('#include <opaque_fragment>', `
        {
          float exposed = smoothstep(145.,735.,trimHeight);
          outgoingLight *= .14+.86*exposed;
        }
        #include <opaque_fragment>
      `);
  };
}
