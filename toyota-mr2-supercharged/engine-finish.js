// The AW11 mechanical meshes use full-car mm / 18 in their own local frame.
// Use that frame for the casting pores, the zinc bloom and the hose finish.
// The finish stays on each object as it is lifted or the car is pulled apart.
const finishSource = `
  varying vec3 bayMM;
  uniform vec3 bayFinish;
  uniform vec2 bayOpening;
  uniform vec2 bayPatina;
  float awHash(vec3 v) {
    v = fract(v * vec3(0.1031, 0.1030, 0.0973));
    v += dot(v, v.yxz + 33.33);
    return fract((v.x + v.y) * v.z);
  }
  float awCloud(vec3 p) {
    vec3 c = floor(p), s = fract(p);
    s *= s*(3.0-2.0*s);
    return mix(
      mix(mix(awHash(c),awHash(c+vec3(1,0,0)),s.x),
          mix(awHash(c+vec3(0,1,0)),awHash(c+vec3(1,1,0)),s.x),s.y),
      mix(mix(awHash(c+vec3(0,0,1)),awHash(c+vec3(1,0,1)),s.x),
          mix(awHash(c+vec3(0,1,1)),awHash(c+vec3(1,1,1)),s.x),s.y),s.z) - .5;
  }
  vec3 awPore(vec3 v) {
    v = fract(v * vec3(0.1031, 0.1030, 0.0973));
    v += dot(v, v.yxz + 33.33);
    return fract((v.xxy + v.yzz) * v.zyx);
  }
  vec3 awPores(vec3 p) {
    vec3 c = floor(p), s = fract(p);
    s *= s*(3.0-2.0*s);
    return mix(
      mix(mix(awPore(c),awPore(c+vec3(1,0,0)),s.x),
          mix(awPore(c+vec3(0,1,0)),awPore(c+vec3(1,1,0)),s.x),s.y),
      mix(mix(awPore(c+vec3(0,0,1)),awPore(c+vec3(1,0,1)),s.x),
          mix(awPore(c+vec3(0,1,1)),awPore(c+vec3(1,1,1)),s.x),s.y),s.z) - .5;
  }
`;

// A broad ceiling diffuser and two strip lights surround the work stand.
// Use reflected world directions. They also illuminate the piping above
// the rim of the open bay. A closed lid screens this light.
function reflections(THREE) {
  return THREE.ShaderChunk.envmap_physical_pars_fragment.replace(
    'return envMapColor.rgb * envMapIntensity;', `
    vec3 incoming = envMapColor.rgb * envMapIntensity;
    float blur = .019 + roughness * roughness * .88;
    float top = 1.-smoothstep(.20-blur,.20+blur,abs(reflectVec.x-.41));
    top *= 1.-smoothstep(.64-blur,.64+blur,abs(reflectVec.z+.06));
    top *= smoothstep(.1,.6,reflectVec.y);
    float side = 1.-smoothstep(.109-blur,.109+blur,abs(reflectVec.y-.405));
    side *= smoothstep(.25,.68,reflectVec.z);
    float rim = 1.-smoothstep(.13-blur,.13+blur,abs(reflectVec.y-.64));
    rim *= smoothstep(.17,.61,-reflectVec.z);
    vec3 softboxes = top * vec3(2.12,2.38,2.56)
                   + side * vec3(1.62,1.53,1.44)
                   + rim * vec3(1.58,1.63,1.79);
    float openSide = mix(1.,.72+smoothstep(635.,797.,bayMM.y)*.28,bayOpening.y);
    float strength = (1.-.6*roughness) * openSide * (1.-.94*bayOpening.x);
    return incoming + softboxes * strength;
  `);
}

const surface = `
  float pixelSpan = max(length(dFdx(bayMM)),length(dFdy(bayMM)));
  float finishWeight = 1.0 - smoothstep(.3, 2.8, pixelSpan);
  if (finishWeight > .001 && bayFinish.x > .0) {
    vec3 cell = floor(bayMM / bayFinish.z);
    vec3 speckle = vec3(awHash(cell), awHash(cell+7.13), awHash(cell-4.77))-.5;
    // At inspection distance, resolve casting pores between the old
    // sample positions. Keep the distant finish and its cheaper path.
    float spacing = pixelSpan / bayFinish.z;
    if (spacing < .62) {
      vec3 p = mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6) * (bayMM * (2.12/bayFinish.z));
      vec3 fine = awPores(p);
      speckle = mix(fine*1.21, speckle, smoothstep(.22,.62,spacing));
    }
    float tiny = finishWeight * (1.-smoothstep(.48,1.9,spacing));
    float bloom = awCloud(bayMM*.125) + .66 * awCloud(bayMM*.34);
    float fleck = (speckle.r + speckle.g + speckle.b)*tiny;
    float grain = bayFinish.x * (fleck*.38+finishWeight*bloom*.24);
    diffuseColor.rgb *= (1.0 + grain);
    // Mottling left by the plated bands, hot primaries and the larger,
    // cooler silencer. Coordinates remain fixed to the metal.
    if (bayPatina.x > 0.) {
      float haze = awCloud(bayMM*.029 + 2.1) + bloom*.48;
      float hot = smoothstep(.01,.81,haze+.08*fleck);
      float worn = smoothstep(.4,.96,-haze+.16*fleck);
      vec3 tint = mix(vec3(1.),vec3(1.19,.81,.62),hot);
      tint *= mix(vec3(1.),vec3(.69,.78,.88),worn);
      diffuseColor.rgb *= mix(vec3(1.),tint,finishWeight*bayPatina.x);
      roughnessFactor += (hot*.098+worn*.084)*finishWeight*bayPatina.x;
    }
    if (bayPatina.y > 0.) {
      float rubber = awCloud(bayMM*.041+2.7)*.6+bloom*.38;
      diffuseColor.rgb *= 1.+(rubber*.5+fleck*.13)*bayPatina.y*finishWeight;
      roughnessFactor += rubber*.12*bayPatina.y*finishWeight;
    }
    roughnessFactor = clamp(roughnessFactor + grain*.57, .08, .96);
    normal = normalize(normal + mat3(viewMatrix)*speckle*bayFinish.y*tiny);
  }
`;

function profile(name) {
  // Relative colour variation, normal variation and underlying grain size, mm.
  if (/Print|enamel|Letter|Oil_mark/.test(name)) return [0,0,1];
  if (/Casting|turboCast/.test(name)) return [.23,.084,.51];
  if (/cast|E51Gray|stipple|oxide/i.test(name)) return [.39,.138,.66];
  if (/header|collector|silencer|catalyst|hotPipe|turbineHeat/i.test(name)) return [.31,.079,.55];
  if (/coupler|hose/i.test(name)) return [.32,.098,.49];
  if (/covers/.test(name)) return [.18,.075,.36];
  if (/steel|zinc|iron|alloy|gold|copper|shield|blade|hxPlate|hxTube|chargeAl|ferrule|abv/i.test(name)) return [.25,.075,.44];
  if (/rubber|hose|loom|Boot|band|jacket/i.test(name)) return [.26,.085,.45];
  if (/chrome/i.test(name)) return [.12,.025,.28];
  return [.145,.048,.36];
}

export function finishEngine(THREE, car, enclosure, renderer) {
  const done = new Set(), lights = reflections(THREE);
  car.traverse(o => {
    const m = o.material;
    if (!o.isMesh || !m?.name.startsWith('AW11_') || done.has(m)) return;
    done.add(m);
    if (m.map) m.map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    const contact = o.geometry.hasAttribute('_contact');
    const before = m.onBeforeCompile, key = m.customProgramCacheKey();
    m.customProgramCacheKey = () => key + '|aw11-finish-' + Number(contact);
    m.onBeforeCompile = function(shader, context) {
      before.call(this, shader, context);
      shader.uniforms.bayFinish = {value: new THREE.Vector3(...profile(m.name))};
      const heat = /header|collector|catalyst|downpipe|weld|hotCasting|hotPipe|turboOxide|turbineHeat/i.test(m.name) ? .98
        : /silencer|heatRib|heatShield|flange/i.test(m.name) ? .58
        : /cast|steel|zinc|cadmium|copper/i.test(m.name) ? .17 : 0;
      const rubber = /coupler|radiatorHose|underHose|blueBoot|orangeBoot/.test(m.name) ? 1.
        : /hose|loom|rubber/i.test(m.name) ? .61 : 0;
      shader.uniforms.bayPatina = {value: new THREE.Vector2(heat, rubber)};
      shader.uniforms.bayOpening = enclosure;
      shader.vertexShader = 'varying vec3 bayMM;\n' + shader.vertexShader.replace(
        '#include <begin_vertex>', '#include <begin_vertex>\n bayMM = position * 18.;'
      );
      shader.fragmentShader = finishSource + shader.fragmentShader
        .replace('#include <envmap_physical_pars_fragment>', lights)
        .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n'+surface)
        .replace('#include <opaque_fragment>', `
          // A separated engine sees the studio on every side. In the car the
          // firewall and the two aprons screen the lower and forward surfaces.
          float below = (1. - smoothstep(545., 805., bayMM.y));
          float inner = smoothstep(-982., -734., bayMM.x);
          float inside = smoothstep(292.,510.,bayMM.y) * smoothstep(-1400.,-1360.,bayMM.x);
          float shade = inside * (.43*below + .31*inner);
          float room = 1.-bayOpening.x*.76*inside-bayOpening.y*shade;
          outgoingLight *= max(.19,room);
          ${contact ? 'outgoingLight *= 1.-.57*localContact;' : ''}
          #include <opaque_fragment>
        `);
    };
  });
}

// Use the existing shadow map for the entire car. For a close inspection the
// same map covers the service opening so a hose can cast a millimetre-scale
// shadow on the metal below. The key stays fixed in world space while orbiting.
export function inspectionShadow(THREE, scene, light) {
  const home = light.position.clone(), camera = light.shadow.camera;
  const studio = {left:camera.left, right:camera.right, bottom:camera.bottom,
    top:camera.top, near:camera.near, far:camera.far};
  const {bias, normalBias, intensity} = light.shadow;
  const aim = new THREE.Vector3(-56,35,0);
  const close = new THREE.Vector3(-118,329,75).add(aim);
  scene.add(light.target);
  let mode = false;
  return active => {
    if (mode === active) return false;
    mode = active;
    light.position.copy(mode ? close : home);
    if (mode) light.target.position.copy(aim);
    else light.target.position.setScalar(0);
    light.target.updateMatrixWorld();
    Object.assign(camera, mode ? {left:-47,right:47,top:47,bottom:-47,near:244,far:487} : studio);
    camera.updateProjectionMatrix();
    Object.assign(light.shadow, mode ? {bias:-.000047,normalBias:.012,intensity:.88} : {bias,normalBias,intensity});
    return true;
  };
}
