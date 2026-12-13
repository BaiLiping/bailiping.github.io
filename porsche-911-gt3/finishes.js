// The glass and paint use the same studio at every viewing angle. Model space
// is 18 mm per unit, with +X forward, +Y up, and the driver's door on -Z.
// The four channels track assembly, left and right mirror position, and
// exterior glazing. This lets the reflections fade as parts are inspected.
export function studioFinish(THREE, environment) {
  const panels = { value: new Float32Array([1, 1, 1, 1]) };
  const { smoothstep } = THREE.MathUtils;

  function update(state, pulls) {
    let aligned = 1 - smoothstep(state.explode, 0, .35);
    for (const [part, offset] of pulls) {
      if (/Body_Assembly|Body_Shell|Mirror|Wing_|SwanNeck|Door_|Glass/.test(part.name)) {
        aligned *= 1 - smoothstep(offset.cur.lengthSq(), 0, 144);
      }
    }
    const blend = panels.value;
    blend[0] = aligned;
    blend[1] = 1 - smoothstep(state.doorL, .02, .38);
    blend[2] = 1 - smoothstep(state.doorR, .02, .38);
    blend[3] = (1 - state.cabinBlend) * (1 - state.xray);
  }

  function apply(material, doorPane) {
    const name = material.name;
    switch (name) {
      case 'Mat_Wheel_Satin_Black':
        material.envMap = environment;
        material.envMapIntensity = 1.61;
        return;
      case 'Mat_PCCB_Ceramic_Rotor':
        material.envMapIntensity = 1.09;
        return;
      case 'Mat_Suspension_Spring_Yellow':
        // Bring the spring out of the wheel house shadow as the corner opens.
        material.clearcoat = .08;
        insert(material, 'color_fragment', spring);
        return;
      case 'Mat_Rear_Reflector_Red':
        insert(material, 'aomap_fragment', reflector);
        return;
      case 'Mat_Rear_Display_Plate_Blue':
        insert(material, 'aomap_fragment', plate);
        return;
      case 'Mat_Lugano_Blue_Q5G':
        insert(material, 'aomap_fragment', paint);
        return;
      case 'Mat_Automotive_Glass':
      case 'Mat_Rear_Window_Smoke':
      case 'Mat_Fixed_Quarter_Glass': {
        const rear = name === 'Mat_Rear_Window_Smoke';
        const quarter = name === 'Mat_Fixed_Quarter_Glass';
        material.opacity = rear ? .297 : quarter ? .193 : doorPane ? .145 : .291;
        insert(material, 'opaque_fragment', pane(quarter, doorPane, rear), false, doorPane);
      }
    }
  }

  function insert(material, chunk, body, retain = true, doorPane = false) {
    const tag = `#include <${chunk}>`;
    const key = `gt3-${material.name}-${doorPane ? 'door' : chunk}`;
    material.customProgramCacheKey = () => key;
    material.onBeforeCompile = shader => {
      shader.uniforms.gt3Panels = panels;
      shader.fragmentShader = 'uniform vec4 gt3Panels;\n' +
        shader.fragmentShader.replace(tag, (retain ? tag + '\n' : '') + body);
    };
  }
  return { apply, update };
}

const spring = `diffuseColor.rgb *= mix(1., .053, gt3Panels.x);`;

// The red corner reflectors return light towards its source. Give the
// rear softbox a tight lobe along the car's longitudinal axis and keep
// the ribs dark at the oblique angles where the lens wraps onto the side.
const reflector = `
  vec3 eye = inverseTransformDirection(geometryViewDir,viewMatrix);
  float heading = max(0.,-eye.x);
  // The nearer corner sees the outer rim of the softbox first.
  vec3 p = (cameraPosition-(vec4(vViewPosition,0.)*viewMatrix).xyz) / 254.;
  float edge = smoothstep(.136,.172,abs(p.z));
  float flash = pow(max(0.,-normalize(eye + vec3(0.,-.04,.57*p.z)).x), 22.);
  float glint = pow(max(0.,-eye.x), 8.) * (edge + (1.-edge)*.055);
  float side = 1.-smoothstep(.0,.365,heading);
  reflectedLight.indirectDiffuse *= vec3(.67,.73,.68);
  reflectedLight.directDiffuse *= vec3(.67,.73,.68);
  reflectedLight.indirectSpecular *= .18;
  reflectedLight.directSpecular *= .23;
  reflectedLight.indirectDiffuse += vec3(.005,.007,.007);
  reflectedLight.indirectDiffuse += flash * vec3(.486,.058,.013);
  reflectedLight.indirectDiffuse += glint * vec3(.24,.062,.032);
  reflectedLight.indirectDiffuse += side * vec3(.078,.033,.036);
`;

const plate = `
  float retro = smoothstep(.76,1.,saturate(dot(geometryViewDir,geometryNormal)));
  reflectedLight.indirectDiffuse += retro * vec3(.084,.107,.166);
  reflectedLight.indirectSpecular *= .34;
`;

const paint = `
{
  vec3 ray = inverseTransformDirection(reflect(-geometryViewDir, geometryNormal), viewMatrix);
  vec3 p = (cameraPosition-(vec4(vViewPosition,0.0)*viewMatrix).xyz) / 254.0;
  vec3 n = inverseTransformDirection(geometryNormal,viewMatrix);
  float facing = saturate(dot(geometryViewDir,geometryNormal));
  // The radiance and falloff of the boxes were fit to the paint in
  // the 28 studio images. All positions are in the same 3D studio.
  // Intersect a cylindrical cove, then the two long ceiling softboxes.
  float radius = 1.166;
  float a = max(.001,dot(ray.xz,ray.xz));
  float b = dot(p.xz,ray.xz);
  float dist = (sqrt(max(.001,b*b + a*(radius*radius-dot(p.xz,p.xz))))-b)/a;
  vec3 wall = p+ray*dist;
  vec3 toEye = inverseTransformDirection(geometryViewDir,viewMatrix);
  float key = smoothstep(-.56,.74,wall.z/radius);
  vec2 top = p.xz + ray.xz*((1.06-p.y)/max(.001,ray.y));
  float ceiling = (1.-smoothstep(.0,.48,abs(abs(top.y)-.45))) *
                  (1.-smoothstep(.47,1.08,abs(top.x))) * smoothstep(.25,.50,ray.y);
  float power = .394+.099*n.z+.059*n.x;
  power += .23*smoothstep(-.21,.23,n.y);
  power *= .17+.83*smoothstep(-.87,-.025,n.y);
  reflectedLight.indirectDiffuse = mix(reflectedLight.indirectDiffuse,material.diffuseColor*power,.90);

  // Use a raked ellipsoid for the greenhouse reflected in the rear fender.
  // This is a geometric proxy in millimetres. It stays fixed to the car as
  // the camera moves, and has no inputs from a particular reference view.
  vec3 body = p*4572.;
  vec3 radii = vec3(1473.3,702.3,663.0);
  vec3 start = body-vec3(-458.1,755.5,0.);
  start.y -= 0.01978*start.x;
  start /= radii;
  vec3 direction = normalize(vec3(ray.x,ray.y-0.01978*ray.x,ray.z)/radii);
  vec3 hit = start + direction*max(.0,-dot(start,direction));
  float inward = -sign(p.z)*ray.z;
  float haunch = gt3Panels.x * smoothstep(.094,.153,abs(p.z))*(1.-smoothstep(-.228,-.159,p.x));
  float screen = smoothstep(.03,.16,inward)*smoothstep(.37,.58,n.y)*haunch;
  float shadowDistance = dot(hit,hit);
  shadowDistance -= .224 * hit.x*hit.x*hit.y*hit.y*clamp(2.-shadowDistance,0.,1.);
  float occlusion = screen * (1.-smoothstep(.996,1.027,shadowDistance));

  // Horizontal light banks, measured in fractions of a car length.
  // A low fill below the wall softens the transition onto the doors.
  float high = smoothstep(.65,.94,toEye.y);
  float oblique = smoothstep(.12,.65,toEye.y);
  float outer = smoothstep(.117,.182,abs(p.z));
  float side = smoothstep(.20,.80,abs(n.z));
  float reach = .5+.5*smoothstep(.02,.85,abs(ray.z));
  float sideRise = (1.-high)*smoothstep(.45,.87,abs(n.z))*reach;
  float h = wall.y - .1861 + dist*sideRise*.8976*clamp(toEye.y-.1494,0.,.50);
  // Filter the narrow, bright edge over the pixel footprint at grazing angles.
  float blur = .0054 + .0046*min(dist,3.) + min(.013,.43*fwidth(h));
  float lit = smoothstep(-blur,blur,h);
  float band = lit*exp(-max(0.,h)*3.673);
  float sky = smoothstep(.0984,.2534,ray.y)*(1.-smoothstep(.3478,.8325,ray.y));
  float spread = .7339 + .2163*key;
  float sides = smoothstep(.18,.83,abs(wall.z)/1.166);
  float softBox = band*(.2752+.7344*sides)*(.5425+.4741*key);
  float roll = smoothstep(.40,.95,abs(n.z))*(1.-smoothstep(.23,.36,n.y));
  float belt = smoothstep(.28,.65,abs(n.z))*(1.-smoothstep(.245,.55,n.y));
  float bounce = smoothstep(.02,.38,-ray.y)*(1.-smoothstep(.47,1.,-ray.y));
  float facingSide = smoothstep(.24,.76,facing)*side;
  float rear = 1.-smoothstep(-.86,-.38,n.x);
  float floorBank = smoothstep(-.54,-.14,ray.y)*(1.-smoothstep(-.14,.015,ray.y));
  float clearFresnel = pow(1.-facing,3.8787);

  // Ambient fill and the broad return from the sweep at ground level.
  float light = .0253 + .0008*key + .0004*sky - .0006*roll;
  light += .01*floorBank*(1.-key) - .0031*bounce;
  light += .0102*smoothstep(-.25,.098,ray.y)*roll;
  light -= .0005*ceiling;
  light += softBox*(.0837+.0459*belt+.0756*oblique*belt);
  light += band*.0587*(1.-smoothstep(.26,.65,facing));
  light += band*.1891*smoothstep(.34,.79,n.y)*(1.-smoothstep(.76,.97,n.y))*smoothstep(.34,.62,abs(n.x))*spread;
  light *= 1.-.4214*rear*(1.-smoothstep(.063,.127,p.y));
  // Occlusion on the concave return alongside the corner vents.
  float low = (1.-smoothstep(.077,.127,p.y))*(1.-smoothstep(-.41,-.19,p.x));
  float lowTurn = smoothstep(.33,.90,-toEye.x)*(1.-smoothstep(.30,.75,facing));
  light *= 1.-.6927*low*lowTurn;
  light *= 1.-.0794*low*smoothstep(.56,.94,-toEye.x)*smoothstep(.35,.68,abs(ray.z));

  // Soft overhead banks and the return around the shoulders.
  float upperRoll = smoothstep(.55,.93,n.y);
  float edge = smoothstep(.23,.68,n.y);
  float hood = smoothstep(.15,.43,p.x);
  float ceilingRim = smoothstep(.52,.84,n.y)*smoothstep(.14,.66,ray.y)*(1.-smoothstep(.67,.97,ray.y));
  light += clearFresnel*(.1694+.2305*band+.0513*ceiling+1.9735*spread*(.55+.45*sides)*sky);
  light += .0301*upperRoll*sky*spread*smoothstep(.29,.50,abs(p.x));
  light += .0107*upperRoll*(1.-smoothstep(.28,.66,abs(n.z)))*sky*(.25+.75*key);
  light += .0044*ceilingRim*(.34+.66*abs(n.z));
  light += .0202*smoothstep(.07,.32,n.y)*smoothstep(.07,.37,abs(n.z))*(1.-smoothstep(.58,.93,n.y))*smoothstep(.30,.72,ray.y)*(1.-smoothstep(.72,.955,ray.y))*key;
  light *= 1.-.08*hood*edge;
  light *= 1.-.0514*outer*edge*facingSide*smoothstep(.22,.59,ray.y);
  light *= 1.-.0201*rear*(1.-smoothstep(.17,.34,abs(n.y)));
  light *= 1.-.3774*(1.-smoothstep(-.93,-.03,n.y));
  light *= 1.-.1951*smoothstep(.06,.74,abs(toEye.x))*upperRoll;

  // Temper the steep return over the rear wheels and across the roof.
  float contour = smoothstep(.21,.60,n.y)*smoothstep(.12,.17,abs(p.z))*(1.-smoothstep(-.21,-.105,p.x));
  light *= 1.-.0439*contour*smoothstep(.24,.56,facing);
  light *= 1.+.2146*smoothstep(.68,.85,abs(toEye.x))*smoothstep(.77,.94,n.y);
  light += .0074*smoothstep(.46,.93,n.y)*smoothstep(.15,.43,ray.y)*(1.-smoothstep(.55,.86,ray.y))*(1.-outer);
  light += .0369*rear*smoothstep(.3,.92,abs(n.z))*smoothstep(.10,.148,p.y);

  // The two gently curved sides of the cove reflected in the rear fenders.
  float away = smoothstep(.02,.42,inward);
  float glance = smoothstep(.58,.87,ray.x);
  float nearPanel = smoothstep(.59,.96,n.y)*haunch*away;
  light *= 1.-.4188*haunch*smoothstep(.43,.88,inward);
  light *= 1.-.0936*haunch*(1.-smoothstep(.23,.66,abs(ray.x)))*smoothstep(.29,.55,inward);
  light *= 1.-.1949*nearPanel*(1.-glance);
  light += .0435*nearPanel*glance*sky;

  // Outside edge of each elevated softbox.
  float highWall = smoothstep(.2316,.3662,ray.y)*(1.-smoothstep(.546,1.3143,ray.y));
  float flared = smoothstep(.115,.154,abs(p.z));
  float arch = 1.-smoothstep(-.32,-.13,p.x);
  float topBank = smoothstep(.45,.81,abs(ray.z))*smoothstep(.32,.68,n.y);
  float highPaint = .0229+.0005*key-.0014*ceiling+.0236*sky;
  highPaint += (.1026+.0416*arch)*topBank*flared*highWall*(.1829+1.1352*key);
  light *= 1.-.1299*smoothstep(.24,.72,facing)*smoothstep(.36,.88,abs(n.z));
  float illumination = max(.001, mix(light,highPaint,high));
  illumination *= 1.+.1069*smoothstep(.38,.93,n.z);
  float gain = 1.0045+.1167*n.z+.0926*n.y-.0367*n.x-.093*roll+.0412*facingSide+.0519*rear;
  reflectedLight.indirectDiffuse *= gain*(1.+.204*roll)*vec3(1.,1.,.913);
  float door = smoothstep(-.23,-.11,p.x)*(1.-smoothstep(.13,.239,p.x));
  reflectedLight.indirectDiffuse *= 1.+.135*door*roll*smoothstep(.094,.16,p.y);

  // The apron curves into the diffuser. Only grazing reflections reach
  // the lower bevel next to the deep outlet.
  illumination *= 1.-.889*low*smoothstep(.82,.98,-toEye.x)*smoothstep(.23,.64,abs(n.z));
  illumination *= 1.-.13*outer*smoothstep(.34,.80,abs(n.z))*smoothstep(.18,.48,n.y);
  // The return of the long light at the front of the studio crosses
  // both shoulders. Filter the cutoff over a pixel at grazing incidence.
  float endLight = smoothstep(.62,.85,ray.x)*smoothstep(.11,.47,n.y);
  endLight *= smoothstep(-.045,.096,ray.y)*(1.-smoothstep(.29,.52,ray.y));
  endLight *= smoothstep(626.,776.,body.y)*(1.-smoothstep(925.,1077.,body.y));
  endLight *= (1.-smoothstep(-1370.,-796.,body.x))*smoothstep(420.,652.,abs(body.z));
  endLight *= smoothstep(.73,.975,-toEye.x)*(1.-smoothstep(.175,.40,facing));
  float lampSide = smoothstep(-.33,.33,wall.z)-.5;
  float turn = smoothstep(-.052,.17,toEye.z*sign(p.z));
  float lipCut = .23*(facing-.15)+.10*(ray.x-.905)+.242*(n.y-.78)-1.65*(p.x+.337);
  lipCut += (.072+.19*(.83-n.y))*lampSide+.015*(wall.y-.50)+.014;
  float margin = .009+.025*(1.-smoothstep(.72,.93,ray.x))+min(.021,.6*fwidth(lipCut));
  lipCut += turn*(.78*(facing-.17)+1.55*(p.x+.337)+.31*(ray.x-.82));
  float endPanel = smoothstep(-margin-.073*turn,margin+.073*turn,lipCut);
  float direct = ( .323+.714*smoothstep(0.,.52,n.y) )*(1.-.07*smoothstep(.13,.74,ray.y));
  direct *= clamp(1.-.21*lampSide+.275*(wall.y-.43),.52,1.53);
  direct *= 1.-.634*smoothstep(.14,.46,facing);
  float outside = (.284+.090*(ray.x-.91)+.040*lampSide)*(1.-.77*smoothstep(.04,.25,facing));
  illumination = mix(illumination,max(.045,mix(outside,direct,endPanel)),.927*endLight*(1.-.33*turn));

  float paneFlash = smoothstep(.64,.99,ray.x);
  float reflection = (.006+.008*smoothstep(.25,.65,inward)) + .175*paneFlash*paneFlash*sky;
  reflection *= .50+.50*smoothstep(.025,.16,abs(1.-shadowDistance));
  illumination = mix(illumination,reflection,occlusion);
  reflectedLight.indirectDiffuse *= 1.-.14*occlusion;
  float sparkle = .033*pow(max(0.,1.-abs(shadowDistance-.96)*1.8),6.);
  illumination += sparkle*(1.-occlusion)*haunch*smoothstep(.38,.63,ray.x)*sky*(1.-smoothstep(.61,.94,abs(ray.z)));

  // Spoiler mainplane and the two hollow wing uprights
  float below = 1.-smoothstep(945.,1070.,body.y);
  vec2 panel = body.xz+ray.xz*(1087.-body.y)/max(.001,ray.y);
  float wing = (1.-smoothstep(169.,230.,abs(panel.x+2015.))) *
           (1.-smoothstep(670.,717.,abs(panel.y)))*below*smoothstep(.02,.08,ray.y);
  wing *= gt3Panels.x * smoothstep(716.,830.,body.y);
  // Intersect the swan neck at the outer plate, then taper it inboard
  // where it folds over the wing. Clear the triangular window in its web.
  vec2 support = body.xy+ray.xy*(abs(body.z)-481.)/max(.001,inward);
  float inset = .091 * max(0.,-1800.-support.x);
  support += ray.xy*inset/max(.001,inward);
  float q = -support.x;
  float z = support.y;
  float f = max(0.,z-965.);
  float nearEdge = 1604.+.818*f+33.*smoothstep(1080.,1155.,z);
  float farEdge = 1797.+.002*(z-990.)*(z-990.)+41.*smoothstep(1049.,1120.,z);
  float base = 962.-(.06+.00074*(q-1603.))*(q-1603.);
  float web = smoothstep(-8.,8.,min(q-nearEdge,farEdge-q));
  web *= smoothstep(-6.,6.,z-base);
  float slot = min(q-1665.-.84*(z-974.),1732.+.55*(z-974.)-q);
  web *= 1.-smoothstep(-6.,6.,slot)*smoothstep(967.,985.,z)*(1.-smoothstep(1097.,1112.,z));
  float saddle = smoothstep(-9.,9.,min(q-1773.,2078.-q))*smoothstep(1098.,1117.,z);
  float post = max(saddle,web)*(1.-smoothstep(1146.,1165.,z));
  post *= gt3Panels.x * smoothstep(488.,506.,abs(body.z))*smoothstep(.043,.142,inward);
  // Exclude rays below the foot before the quadratic outline flares outward.
  post *= smoothstep(885.,920.,z) * (1.-smoothstep(2100.,2160.,q));
  illumination = mix(illumination,.012+.006*sky,max(.916*wing,post));
  reflectedLight.indirectDiffuse *= 1.-.196*max(wing,post);

  // Light inside the recessed duct bounces off painted blue surfaces.
  // Limit that fill to the footprint of the lip above the rear light.
  float span = abs(body.z) / 600.;
  float r2 = span * span;
  float sillHeight = body.y - (805.2-r2*(11.1+3.*r2));
  float sillDepth = body.x + 2174.5-r2*(98.5+70.8*r2);
  float mouth = (1.-smoothstep(.897,1.044,span))*(1.-smoothstep(37.,52.,sillDepth));
  mouth *= smoothstep(0.,13.,sillHeight)*(1.-smoothstep(52.,84.,sillHeight));
  mouth *= gt3Panels.x;
  float underside = mouth * smoothstep(.015,.40,-n.y);
  reflectedLight.indirectDiffuse += material.diffuseColor*(.179*underside);
  illumination *= 1.-.66*underside;

  // Occlude the sky when the ray from the sill hits the crest above.
  float overhang = max(0.,98.-sillHeight-r2*(3.+45.*r2));
  vec2 lipHit = body.xz + ray.xz*overhang/max(.21,ray.y);
  float reach2 = min(1.13,abs(lipHit.y)/600.);
  reach2 *= reach2;
  float lipX = -2193.6+reach2*(93.6+reach2*(-37.4+170.8*reach2));
  float shadeLip = smoothstep(-34.,8.,lipHit.x-lipX);
  shadeLip *= 1.-smoothstep(.88,1.06,reach2);
  shadeLip = max(shadeLip, .96*smoothstep(12.,28.,sillDepth));
  shadeLip *= 1.-.12*smoothstep(.64,.93,abs(ray.z))*smoothstep(.14,.72,span);
  shadeLip *= mouth * smoothstep(-.02,.37,n.y) * (1.-smoothstep(21.,41.,sillHeight));
  float glint = (1.-smoothstep(.6,5.,sillDepth)) * (1.-smoothstep(.38,.66,facing));
  shadeLip *= 1.-1.0*glint*sky;
  illumination *= 1.-.987*shadeLip;
  reflectedLight.indirectDiffuse *= 1.-.43*shadeLip;
  reflectedLight.directDiffuse *= 1.-.43*shadeLip;

  // The grazing reflection of the side bank sweeps across the crown.
  float crown = (1.-smoothstep(.90,1.08,span))*smoothstep(31.,69.,sillHeight);
  crown *= (1.-smoothstep(120.,260.,sillDepth)) * (1.-smoothstep(935.,983.,body.y));
  float softEdge = smoothstep(.13,.21,ray.y)*(1.-smoothstep(.31,.53,ray.y));
  float white = .84*smoothstep(.90,.975,n.y) * (1.-smoothstep(.18,.37,facing));
  float rim = .027*smoothstep(.025,.11,n.y)*(1.-smoothstep(.21,.41,n.y));
  illumination += gt3Panels.x * crown * softEdge * (white+rim) * (1.-max(wing,post));

  // Reflection of the outboard mirror housing.
  float closed = gt3Panels.x * (p.z < 0. ? gt3Panels.y : gt3Panels.z);
  vec3 mirrorRadius = vec3(161.,146.,139.);
  vec3 origin = (body-vec3(332.,930.,950.*sign(p.z)))/mirrorRadius;
  vec3 mirrorRay = normalize(ray/mirrorRadius);
  vec3 nearest = origin + mirrorRay*max(0.,-dot(origin,mirrorRay));
  float fade = closed * (1.-smoothstep(.182,.189,abs(p.z)));
  fade *= smoothstep(-420.,80.,body.x) * (1.-smoothstep(530.,800.,body.x));
  float mask = (1.-smoothstep(.95,1.03,dot(nearest,nearest)))*fade;
  reflectedLight.indirectDiffuse *= 1.-mask*.42;
  illumination = mix(illumination,.011 + .025*(1.-smoothstep(.54,.65,length(nearest.xy-vec2(-.05,-.27)))),mask);
  // Soft occlusion beneath the mirror foot.
  vec3 under = (body-vec3(397.,843.,830.*sign(p.z)))/vec3(100.,73.,70.);
  float shadow = closed * (1.-smoothstep(.2,1.36,dot(under,under)));
  reflectedLight.indirectDiffuse *= 1.-shadow*.47;
  illumination *= 1.-shadow*.63;
  // Suppress hairline glints from the environment map along the broad
  // shoulder. The studio banks supply the clear reflection in this area.
  float micro = 1.-.94*(1.-smoothstep(-.25,-.13,p.x))*smoothstep(.15,.177,p.y);
  reflectedLight.indirectSpecular = .04*micro*reflectedLight.indirectSpecular
     + vec3(.965,1.,1.009)*illumination;
  reflectedLight.directSpecular *= .08*micro;
  clearcoatSpecularDirect *= .05*micro;
  clearcoatSpecularIndirect *= .055*micro;
}
`;

// The screens face the long lights above the car. Side glazing sees the
// side wall and is much less reflective when viewed through the cabin.
function pane(quarter, doorPane, rear) {
  const side = quarter || doorPane;
  return `
    float facing = saturate(abs(dot(geometryNormal,geometryViewDir)));
    float grazing = pow(1.0 - facing, 5.0);
    float paneAlpha = mix(diffuseColor.a, 1.0, grazing * smoothstep(.1,.4,diffuseColor.a));
    vec3 ray = inverseTransformDirection(reflect(-geometryViewDir, geometryNormal), viewMatrix);
    vec3 toEye = inverseTransformDirection(geometryViewDir,viewMatrix);
    vec3 p = (cameraPosition-(vec4(vViewPosition,0.)*viewMatrix).xyz)*18.;
    float daylight = smoothstep(.25,.55,toEye.y);
    float strength, extraAlpha;
    ${side ? `
      float oblique = smoothstep(.20,.89,abs(toEye.x));
      float sideGain = smoothstep(.18,.62,toEye.y);
      float wall = smoothstep(-.30,.32,ray.y);
      float through = smoothstep(.18,.66,toEye.z*sign(p.z));
      ${quarter ? `
        strength = .155 + .218*sideGain + .49*oblique;
        strength *= mix(.47,1.,smoothstep(-.67,-.08,toEye.x));
        extraAlpha = .095 + .478*sideGain + .485*oblique;
      ` : `
        strength = .58 + .17*wall + .83*sideGain + .64*oblique;
        extraAlpha = .103 + .158*oblique + .61*sideGain;
      `}
      float wallFade = smoothstep(.18,.59,toEye.y);
      float bottom = 1.-smoothstep(910.,1182.,p.y);
      float bank = smoothstep(-.12,.13,ray.y);
      strength *= (1.-.34*wallFade)*(.63+.62*bottom);
      strength *= mix(1.,.18+.82*bank,wallFade);
      extraAlpha *= mix(1.,.32+.68*bank,wallFade);
      extraAlpha += .127*wallFade*bottom;
      strength += .067*wallFade;
      float shade = 1.-smoothstep(.83,.96,toEye.y);
      extraAlpha += .15*(1.-shade);
      strength *= .52+.48*shade;
      strength *= mix(.035,1.,through);
      extraAlpha *= mix(.47,1.08,smoothstep(-.04,.17,ray.y))*through;
      // A raking view along the outside of the side panes sees the
      // rear of the studio even when the eye is inside their lateral span.
      float backWall = smoothstep(.78,.97,-toEye.x)*(1.-smoothstep(.12,.48,facing));
      float grazingLight = .53 + .26 * smoothstep(-.19,.25,ray.y);
      strength = mix(strength,grazingLight,backWall);
      extraAlpha += .48*backWall;
      float above = smoothstep(.80,.96,toEye.y);
      strength += ${quarter ? ".034" : ".105"}*above;
      extraAlpha += .202*above;
    ` : `
      float sky = smoothstep(-.18,.27,ray.y)*(1.-smoothstep(.417,.775,ray.y));
      float upper = smoothstep(820.,1280.,p.y);
      float high = smoothstep(.53,.93,toEye.y);
      float edge = 1.-smoothstep(.15,.55,facing);
      strength = .013+.146*sky + 1.88*sky*pow(1.-facing,3.7);
      extraAlpha = .41*edge + .165*sky*(1.-high);
      ${rear ? `
        strength *= 1.-.38*upper;
        strength += .243*smoothstep(988.,1187.,p.y);
        strength *= 1.-.88*high;
        strength *= mix(.085,1.,smoothstep(981.,1195.,p.y));
        strength += .041*high;
        extraAlpha += .14*smoothstep(1010.,1185.,p.y);
      ` : `
        strength *= .75+upper*.85*(1.-smoothstep(-.52,.40,ray.z));
        strength += .051*(1.-smoothstep(900.,1170.,p.y));
        strength *= 1.-.37*smoothstep(.58,.8,ray.y);
        strength *= 1.-.51*daylight;
        strength += .15*upper*daylight;
        strength += .045 * (1.-daylight) * smoothstep(-.75,-.33,ray.z);
        strength *= 1.-.60*smoothstep(.20,.68,ray.z);
        float front = smoothstep(.21,.60,toEye.x);
        float shadow = (1.-daylight)*front;
        strength *= 1.-.71*shadow*smoothstep(-.48,.24,ray.z);
        extraAlpha += .196*front*(1.-high);
        strength += .032*high;
      `}
      strength += .15*smoothstep(.04,.31,ray.y)*(1.-daylight);
      strength += .46*(1.-high)*pow(upper,3.)*(1.-daylight);
      strength += .84*(1.-smoothstep(.085,.29,facing))*(1.-daylight);
      ${rear ? `
        float opening = smoothstep(.45,.93,-toEye.x)*(1.-daylight);
        float lower = 1.-smoothstep(1020.,1190.,p.y);
        strength *= 1.-.69*opening*lower;
        extraAlpha += opening*(.066+.093*lower);
        strength *= 1.-.31*smoothstep(.26,.41,toEye.y)*(1.-high);
      ` : `
        // The softbox rolls off towards the darker end of the windscreen.
        float up = smoothstep(.20,.64,toEye.x)*(1.-daylight);
        float shade = (1.-smoothstep(.45,.745,abs(ray.z)))*up;
        float hoodEdge = (1.-smoothstep(925.,1170.,p.y)) * (1.-daylight);
        strength *= (1.-.81*shade)*(1.-.61*hoodEdge);
        strength += .63*smoothstep(.57,.84,ray.z)*up*(1.-.70*hoodEdge);
        extraAlpha += .168*shade+.05*hoodEdge;
        strength += .04*high;
        float back = smoothstep(.72,1.04,-toEye.x);
        extraAlpha *= 1.-.91*back;
        strength *= 1.-.96*back;
      `}
    `}
    float exterior = gt3Panels.w;
    paneAlpha += exterior*(1.-paneAlpha)*min(.86,extraAlpha)*smoothstep(.05,.125,diffuseColor.a);
    vec3 paneRadiance = totalSpecular * ${side ? '.08' : '.175'} + strength*vec3(.72,.884,1.05);
    vec3 reflection = mix(totalSpecular, paneRadiance, exterior) +
      (1.-${side ? '.84' : '.55'}*exterior)*(clearcoatSpecularDirect + clearcoatSpecularIndirect);
    ${side ? '' : `
      // The glass reflects a darker horizon at grazing incidence. This
      // band traces the crown where it meets the roof against the white sweep.
      float horizon = (1.-smoothstep(.045,.15,facing)) * exterior;
      reflection *= 1. - .82 * horizon;
      paneAlpha += (1. - paneAlpha) * horizon * .76;
    `}
    vec3 transmittedTint = totalDiffuse * diffuseColor.a;
    gl_FragColor = vec4((transmittedTint + reflection * smoothstep(.05,.30,diffuseColor.a)) /
      max(paneAlpha, .05), paneAlpha);
  `;
}
