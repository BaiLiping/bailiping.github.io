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
        material.envMapIntensity = 2.08;
        return;
      case 'Mat_PCCB_Ceramic_Rotor':
        material.envMapIntensity = 1.28;
        material.customProgramCacheKey = () => 'gt3-pccb-ceramic-v1';
        material.onBeforeCompile = shader => {
          shader.vertexShader = 'varying vec2 discPosition;\n' +
            shader.vertexShader.replace('#include <begin_vertex>', `
              #include <begin_vertex>
              discPosition = position.xy * 18.;
            `);
          shader.fragmentShader = 'varying vec2 discPosition;\n' +
            shader.fragmentShader.replace('#include <aomap_fragment>', `
              #include <aomap_fragment>
              // The abrasive track follows wheel rotation and the exposed
              // cutouts stay dark. Filter individual scores at a distance.
              float r = length(discPosition);
              vec2 v = discPosition / max(r,.001);
              float mip = fwidth(r);
              float scratch = sin(r*3.1)*.067*(1. - smoothstep(.18,.79,mip));
              float track = .039*cos(r*.715)*(1. - smoothstep(.68,3.,mip));
              float grain = cos(r*.21)*sin(dot(discPosition,vec2(.55,.35)))*.026;
              float facing = abs(dot(geometryViewDir,geometryNormal));
              float brushed = pow(abs(.862*v.y-.506*v.x),5.);
              float glint = .68*brushed + .071*v.y;
              float ao = .45+.55*smoothstep(109.,134.,r);
              ao *= 1.-.25*smoothstep(179.,207.,r);
              reflectedLight.indirectSpecular *= ao*(.85+scratch+track+grain+glint);
              reflectedLight.indirectDiffuse *= ao*(.95+scratch+track+grain);
              reflectedLight.indirectSpecular += vec3(.052,.057,.063)*glint*facing;
            `);
        };
        return;
      case 'Mat_Suspension_Spring_Yellow':
        // Bring the spring out of the wheel house shadow as the corner opens.
        material.clearcoat = .08;
        insert(material, 'color_fragment', spring);
        return;
      case 'Mat_Rear_Reflector_Red':
        material.defines = { ...material.defines, USE_UV: '' };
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

// The two sections of the unlit corner lens have different prism angles.
// The molded lattice travels with the cap when the bumper is pulled away.
const reflector = `
{
  vec3 eye = inverseTransformDirection(geometryViewDir,viewMatrix);
  vec2 mm = vUv * vec2(320.,64.);
  float s = saturate((mm.x - 20.) / 300.);
  float facing = saturate(dot(geometryViewDir, geometryNormal));
  float heading = max(0.,-eye.x);
  vec3 world = cameraPosition - (vec4(vViewPosition,0.) * viewMatrix).xyz;
  float azimuth = sign(world.z) * eye.z;
  float pitch = eye.y;
  // Stagger the small triangular cells and integrate distant rows.
  vec2 cells = mm / vec2(2.42,2.1);
  float footprint = max(fwidth(cells.x),fwidth(cells.y));
  vec2 f = vec2(cells.x + .5 * mod(floor(cells.y),2.),cells.y);
  float radial = length(fract(f) - .5);
  float prism = (1. - smoothstep(.10,.36,radial) - .17)
              * (1. - smoothstep(.35,1.08,footprint));
  float ribs = cos(1.38 * mm.x + 1.16 * mm.y) * cos(1.41 * mm.y - .89 * mm.x);
  ribs *= 1. - smoothstep(.65,1.38,footprint);
  float joint = abs(mm.x - 184.);
  float seam = 1. - smoothstep(.48,1.45,joint);

  // The lens wraps around the bumper. The outboard prisms see the rear
  // softbox first as the observer moves toward the back of the car.
  float side = 1. - smoothstep(.02,.69,heading);
  float bevel = smoothstep(.018,.28,facing);
  float spot = 1. - smoothstep(.24,.79,abs(azimuth + .32 - .40 * s));
  spot *= smoothstep(.61,.96,heading) * smoothstep(.0,.11,pitch);
  float high = 1. - smoothstep(.135,.47,abs(azimuth + .21));
  float inboard = 1. - smoothstep(.052,.51,s);
  float outboard = smoothstep(.36,.93,s);
  float glint = high * pow(heading,5.) * outboard;
  float box = smoothstep(.030,.104,pitch) * (1.-smoothstep(.33,.9,pitch));
  float body = .91 - .11 * outboard;
  float section = smoothstep(183.5,184.5,mm.x);
  float glare = .78 * side * (1.-smoothstep(-.30,.3,-eye.x));
  vec3 returnLight = spot * mix(vec3(.09,.008,.001),vec3(.37,.024,.004),outboard);
  returnLight += pow(heading,9.) * high * vec3(.44,.062,.015);
  returnLight += glint * vec3(.014,.019,.036);
  returnLight += side * mix(vec3(.016,.004,.004),vec3(.082,.043,.039),inboard);
  returnLight += glare * mix(vec3(.094,.030,.030),vec3(.11,.10,.138),inboard);
  returnLight += (.26 + .74 * smoothstep(-.8,.4,eye.z)) * (.44 + .56 * side)
                 * (1.-spot) * inboard * vec3(.22,.026,.008);
  float wrap = smoothstep(-.76,.66,eye.z) * (.44 + .56 * side);
  float caustic = 1. - smoothstep(.03,.46,abs(s - .34));
  returnLight += wrap * (.27 + .86 * caustic) * vec3(.122,.009,.001);
  float highSide = side * smoothstep(.13,.41,pitch);
  returnLight += highSide * vec3(.31,.035,.005);
  returnLight = returnLight * box + mix(vec3(.011,.002,.002),vec3(.071,.018,.005),box);
  // Absorption in the rolled cap, and the narrow return from the
  // vertical divider as the viewer drops below the studio lights.
  float pattern = clamp(1. + 1.65 * prism + .395 * ribs - (.78 - .61 * box) * seam, .25, 2.);
  float band = 1. - smoothstep(.3,13.8,joint);
  float rim = 1. - smoothstep(.6,4.6,min(abs(mm.y - 48.5),abs(mm.y - 19.7)));
  pattern *= (1. - .57 * rim) * (1. - .28 * inboard * spot);
  returnLight += (1. - box) * vec3(.57,.011,.029) * band;
  // At grazing angles a band of light returns from the far end of
  // the reflector. Its brightness falls away beneath the painted lip.
  float bounce = smoothstep(.24,.48,-azimuth)*box;
  float brightEnd = smoothstep(.38,.93,s);
  float edgeBand = (1.-smoothstep(.34,.52,facing));
  returnLight += bounce*mix(vec3(.31,.038,.007),vec3(.69,.09,.028),brightEnd);
  float shading = mix(.36 + .10 * azimuth, .76, box) * body * pattern;
  reflectedLight.indirectDiffuse *= shading;
  reflectedLight.directDiffuse *= shading;
  float roll = 1. - smoothstep(.18,.50,facing);
  vec3 sheen = vec3(.132,.137,.157) * roll * box * high * pow(heading,4.);
  float endShine = smoothstep(.37,.73,-azimuth)*box;
  float endRoll = smoothstep(.18,.68,s)*bounce*edgeBand;
  sheen *= 1.-.9*bounce;
  reflectedLight.indirectDiffuse += returnLight * pattern * bevel * (1.-.85 * roll) + sheen;
  reflectedLight.indirectDiffuse += endRoll*vec3(.24,.044,.024)*bevel;
  float innerGlint = smoothstep(.15,.43,s)*(1.-smoothstep(.31,.73,s));
  reflectedLight.indirectDiffuse += (endShine+.50*bounce*innerGlint)*vec3(.502,.073,.021);
  reflectedLight.indirectDiffuse += bounce * edgeBand * vec3(.09,.029,.044);
  reflectedLight.indirectDiffuse += vec3(.27,.013,.002) * (.115 + prism)
                                  * (1.-box) * (1.-.66 * section) * facing;
  reflectedLight.indirectDiffuse += (1. - box) * vec3(.008,.002,.006);
  reflectedLight.indirectDiffuse += highSide * vec3(.105,.018,.002);
  reflectedLight.indirectSpecular *= .36;
  reflectedLight.directSpecular *= .43;
}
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

  // Inside each wheel-house outlet the clear coat catches the image of
  // the dark return. Its reach increases at grazing incidence. The rim
  // bends forward above the lower bevel and recedes toward the wheel.
  float apron = smoothstep(230.,264.,body.y)*(1.-smoothstep(516.,550.,body.y));
  apron *= smoothstep(530.,652.,abs(body.z))*(1.-smoothstep(-1790.,-1630.,body.x))*gt3Panels.x;
  float outerHeight = max(.0,body.y-332.)/190.;
  float railY = 843.5-15.*outerHeight*outerHeight;
  float railX = -1917.+.249*(521.-body.y);
  float insetMm = railX-body.x+16.;
  float outRay = sign(body.z)*ray.z;
  float cheek = apron*smoothstep(4.,14.,railY-abs(body.z));
  float across = toEye.z*sign(body.z);
  float hand = smoothstep(-.1,.1,p.z);
  float facingOut = smoothstep(.1,.75,across);
  float returnDepth = 85.-79.*across+26.*across*across;
  returnDepth += 39.*(1.-smoothstep(-.4,.28,across));
  returnDepth += 15.*(ray.x-.35)-5.8*hand*facingOut;
  returnDepth += (6.-.057*(body.y-284.))*(1.-smoothstep(335.,400.,body.y));
  returnDepth += 4.*smoothstep(372.,530.,body.y)*across;
  // The farther corner reflects the wall across the return. The
  // bend near the sill shifts the reflection toward the plate.
  float farSide = smoothstep(.205,.40,-across);
  float lowerBend = 1.-smoothstep(324.,399.,body.y);
  float wallDepth = 122.+14.*lowerBend + 80.*smoothstep(.42,.74,-across);
  returnDepth = mix(returnDepth,wallDepth,farSide);
  float reachWall = insetMm-returnDepth;
  float turnBlur = 1.9+min(5.,.66*fwidth(reachWall));
  float dark = 1.-smoothstep(-turnBlur,turnBlur,reachWall);
  float returnLight = smoothstep(.10,.24,ray.y)*(1.-smoothstep(.66,.93,ray.y));
  // The inclined plane picks up a strip light along the far wall.
  // Its outer edge recedes where the return rolls under the sill.
  float sideLimit = smoothstep(-.10,.33,toEye.x);
  float spanBank = min(181.-39.*smoothstep(.936,.982,across),32.+244.*across);
  spanBank -= 60.*sideLimit;
  float along = mix(spanBank,min(181.,114.-127.*ray.x),.041);
  float rimDistance = along-insetMm-.028*(body.y-320.);
  rimDistance -= 8.*smoothstep(347.,374.,body.y)*smoothstep(94.,186.,insetMm);
  float rimBlur = 1.65+min(4.,.5*fwidth(rimDistance));
  float lampEnd = smoothstep(-rimBlur,rimBlur,rimDistance);
  float bank = (.122+.119*hand*(1.-.82*smoothstep(.591,.965,across)));
  bank += .065*hand*(1.-smoothstep(.5,5.,abs(rimDistance-1.6)));
  float heightBank = smoothstep(.149,.198,n.y)*smoothstep(.088,.169,ray.y);
  float lowerPanel = lampEnd*heightBank*smoothstep(.23,.29,across);
  lowerPanel *= 1.-smoothstep(.21,.41,toEye.y);
  float backGlow = 1.-smoothstep(-.04,.195,across);
  backGlow *= smoothstep(.39,.73,abs(n.z))*(1.-smoothstep(130.,342.,insetMm));
  float ambient = .019+.002*key+.006*smoothstep(.11,.38,n.y);
  ambient += (.062-.026*hand)*backGlow;
  float glancing = farSide*(1.-smoothstep(141.,291.,insetMm));
  ambient += (.1 + .023*lowerBend)*glancing;
  float face = mix(ambient,bank,lowerPanel);
  float upright = smoothstep(335.,389.,body.y);
  float recess = .011+.003*key+.005*returnLight+.006*upright;
  recess += .01*glancing;
  float rollIn = smoothstep(.16,.76,across)*upright;
  float insideWall = (1.-smoothstep(69.,82.,insetMm));
  float facet = dark+(1.-dark)*smoothstep(343.,380.,body.y)*hand*insideWall*smoothstep(.19,.58,across);
  float shade = mix(face,recess,facet);
  shade += .006*smoothstep(.16,.26,n.y)*(1.-lowerPanel)*(1.-facet);
  illumination = mix(illumination,shade,cheek);
  // Shallow grazing reflection as the lower edge rolls onto the shelf.
  float ledge = smoothstep(473.,539.,abs(body.z))*(1.-smoothstep(628.,688.,abs(body.z)));
  ledge *= 1.-smoothstep(401.,432.,body.y);
  ledge *= smoothstep(-.86,-.57,n.y)*(1.-smoothstep(-.36,-.16,n.y));
  ledge *= gt3Panels.x * (1.-smoothstep(-2070.,-2020.,body.x));
  ledge *= smoothstep(288.,323.,body.y);
  float lowerFill = 1.-smoothstep(.06,.76,across);
  reflectedLight.indirectDiffuse += material.diffuseColor*ledge*(.18+.16*lowerFill);
  illumination += ledge*(.004+.014*lowerFill);
  float paintFactor = (1.-(.34-.094*rollIn)*facet)*(1.-.204*lowerPanel);
  paintFactor *= 1.-.112*upright*smoothstep(385.,532.,body.y);
  paintFactor *= 1.-.214*returnLight*(1.-lowerPanel);
  reflectedLight.indirectDiffuse *= mix(1.,paintFactor,cheek);
  reflectedLight.directDiffuse *= mix(1.,paintFactor,cheek);

  // Crease over the rear reflector. Station is the local tangent-plane
  // distance around the corner, starting at the centreline of the car.
  float station = 940.+.82*(body.x+1920.)+.42*(abs(body.z)-828.);
  float bezel = 582.-.045*(station-575.)-32.*smoothstep(841.,981.,station);
  float relief = body.y-bezel;
  float cornerMask = gt3Panels.x*smoothstep(463.,588.,station)*(1.-smoothstep(1130.,1295.,station));
  float rimBlend = smoothstep(903.,959.,station);
  rimBlend *= mix(smoothstep(-8.,1.,abs(body.z)-railY),1.,smoothstep(485.,522.,body.y));
  cornerMask *= mix(smoothstep(-8.,3.,relief),smoothstep(235.,401.,body.y),rimBlend);
  cornerMask *= smoothstep(431.,588.,abs(body.z))*(1.-smoothstep(-1590.,-1417.,body.x));
  cornerMask *= (1.-smoothstep(640.,653.,body.y))*(1.-smoothstep(.22,.74,toEye.y));
  cornerMask *= 1.-smoothstep(.22,.84,toEye.x);
  float sideEye = smoothstep(.21,.56,across);
  float grazing = 1.-smoothstep(-.11,.16,across);
  float heightTrim = smoothstep(709.,893.,station);
  float edgeHeight = 637.-.144*(station-616.)-46.*smoothstep(930.,1110.,station);
  float farHeight = 638.-18.*smoothstep(975.,1225.,station);
  edgeHeight = mix(farHeight,edgeHeight,sideEye);
  float bankDepth = body.y-edgeHeight+14.*h;
  float deltaBank = 1.1 + min(2.,.49*fwidth(bankDepth));
  float curveEdge = smoothstep(-deltaBank,deltaBank,bankDepth);
  float shelfLight = .121+.116*hand;
  float lowBank = mix(.14,.258,hand)*(1.-.53*smoothstep(.064,.41,h));
  shelfLight = mix(lowBank,shelfLight,.32);
  float backing = .024+.006*hand+.009*(1.-sideEye)+.009*smoothstep(-.05,.30,ray.y);
  float sideGleam = (.311-.094*hand)*(1.-.91*farSide);
  backing += grazing*sideGleam*(1.-smoothstep(.062,.65,facing));
  float returnBank = mix(backing, shelfLight,curveEdge*smoothstep(.0,.06,n.y)*(.63+.37*sideEye));
  float floorStart = body.y-527.-.064*max(0.,edgeHeight-574.)-.00137*pow(max(0.,station-1088.),2.);
  float wrap = smoothstep(934.,1091.,station)*smoothstep(.313,.453,across);
  float feather = 2.+15.*smoothstep(1000.,1150.,station);
  float slopeEdge = smoothstep(-feather,feather,floorStart);
  returnBank = mix(returnBank,shelfLight,wrap*slopeEdge);
  returnBank = mix(returnBank,backing,(1.-slopeEdge)*smoothstep(915.,964.,station));
  returnBank = mix(returnBank,illumination,smoothstep(1024.,1240.,station)*sideEye);

  // Shorter, curved end of the bank reflected off the lip itself.
  float reachLamp = station-854.+1.9*ray.x+2.6*outRay;
  float widthLamp = 30.+307.*smoothstep(-.317,.605,across);
  float tLamp = saturate(reachLamp/widthLamp);
  float crownLamp = sqrt(max(0.,4.*tLamp*(1.-tLamp)))*(1.33-.56*tLamp-.40*tLamp*tLamp);
  float centerLamp = 577.-.30*reachLamp+13.*smoothstep(29.,185.,reachLamp);
  float creaseBank = body.y+mix(.65,5.1,sideEye)*(ray.y-.13)-centerLamp;
  float radiusLamp = 2.45+17.1*smoothstep(23.,215.,widthLamp);
  radiusLamp *= 1.+.65*hand*(1.-smoothstep(-.05,.26,across));
  float glintTop = abs(creaseBank)-radiusLamp*crownLamp;
  glintTop += (1.-sideEye) * (1.-hand) * (1.2 - tLamp);
  float lampHit = 1.-smoothstep(-1.25,1.25,glintTop);
  lampHit *= smoothstep(-.21,-.055,n.y)*smoothstep(-1.,2.,reachLamp)*(1.-smoothstep(widthLamp-2.,widthLamp+3.,reachLamp));
  float sparkleTop = (.205+.24*(1.-smoothstep(-.17,.145,across)))*(1.+.18*hand);
  sparkleTop *= (1.-.33*smoothstep(.19,.42,across))*(.76+.6*smoothstep(-12.,12.,-creaseBank));
  sparkleTop *= .90+.21*sky;
  float edgeFlash = (1.-smoothstep(.1,2.2,abs(glintTop+1.6)));
  float foldLight = mix(.024, .067+.008*hand, smoothstep(.5,14.,abs(creaseBank)));
  foldLight += edgeFlash*(.052+.051*hand);
  foldLight = mix(foldLight,shelfLight,smoothstep(.21,.63,tLamp));
  float lampBrightness = mix(sparkleTop,foldLight,smoothstep(.33,.51,across));
  float lampReturn = lampHit*smoothstep(-9.,4.,floorStart)*(1.-farSide);
  float topBankLight = mix(returnBank,lampBrightness,lampReturn);
  topBankLight = mix(illumination,topBankLight,.96);
  float creaseShade = (1.-smoothstep(.25,6.,abs(relief-1.6)))*(1.-heightTrim);
  creaseShade *= smoothstep(528.,623.,station);
  topBankLight *= 1.-.85*creaseShade;
  reflectedLight.indirectDiffuse *= 1.-.65*creaseShade*cornerMask;
  illumination = mix(illumination,topBankLight,cornerMask);

  // A pair of narrow overhead panels run lengthwise above the
  // front fenders. Their reflections taper across the bonnet crown
  // and disappear when the surface rolls over the headlamp openings.
  float forward = smoothstep(770.,1280.,body.x)*(1.-smoothstep(1930.,2230.,body.x));
  float wingCrown = smoothstep(.54,.91,n.y)*smoothstep(310.,610.,abs(body.z));
  float ceilingEdge = abs(abs(top.y)-.64);
  float dif = min(.086,.5*fwidth(ceilingEdge));
  float overheadBank = (1.-smoothstep(.021,.12+dif,ceilingEdge)) * smoothstep(.15,.43,ray.y);
  float daylight = smoothstep(.0,.28,ray.y)*(1.-smoothstep(.68,.96,ray.y));
  illumination += gt3Panels.x*forward*wingCrown*(.046*daylight+.22*overheadBank)
                * (.45+.55*(1.-facing));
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
    ${!side && !rear ? `
      // The windscreen sees the upper diffusers through its upper
      // half. Preserve an unobstructed view from the driver's seat.
      float archFall = smoothstep(853.,1249.,p.y);
      strength += .082*archFall*smoothstep(.03,.61,ray.y)*(1.-smoothstep(.3,.8,ray.z));
      extraAlpha += .10*archFall;
    ` : ''}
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
