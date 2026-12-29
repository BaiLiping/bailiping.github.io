// Public camera pages, trail maps and on-demand geometry for each mountain.
const palisades = 'https://www.palisadestahoe.com/mountain-information/';
const kirkwood = 'https://www.kirkwood.com/the-mountain/';
const heavenly = 'https://www.skiheavenly.com/the-mountain/';

export const resorts = {
  heavenly: {
    name:'Heavenly', sides:['California','Nevada'],
    cams:heavenly+'mountain-conditions/mountain-cams.aspx',
    map:heavenly+'about-the-mountain/trail-map.aspx',
    status:heavenly+'mountain-conditions/terrain-and-lift-status',
    load:()=>import('./heavenly-data.mjs'),
  },
  palisades: {
    name:'Palisades', sides:['Olympic Valley','Alpine'],
    cams:palisades+'webcams', map:palisades+'trail-maps', status:palisades+'mountain-report',
    load:()=>import('./palisades-data.mjs'),
  },
  kirkwood: {
    name:'Kirkwood', sides:['Front side','Back side'],
    cams:kirkwood+'mountain-conditions/mountain-cams.aspx',
    map:kirkwood+'about-the-mountain/trail-map.aspx',
    status:kirkwood+'mountain-conditions/terrain-and-lift-status.aspx',
    load:()=>import('./kirkwood-data.mjs'),
  },
};

export function resortOf(camera) {
  return camera?.resortIndex ? camera.groups[0] : null;
}

// Pins correspond to the named lift, lodge or base area. The panoramic
// cameras use the operator's published positions. See README.md.
function camera(key,id,name,area,lat,lng,feet,resortIndex) {
  return {id,name,area,lat,lng,feet,resortIndex,road:resorts[key].name,groups:[key,'tahoe','ca']};
}

function video(id,name,heading,area,lat,lng,feet,index,oid) {
  // Ozolio permits camera previews but requires the resort site for playback.
  const tab=area===alpine ? 'alpine' : 'palisades';
  return {...camera('palisades',id,name,area,lat,lng,feet,index),
    provider:'Palisades Tahoe',
    url:resorts.palisades.cams+'#tab='+tab+':~:text='+encodeURIComponent(heading),
    preview:'https://relay.ozolio.com/pub.api?cmd=poster&oid='+oid};
}

function panorama(id,name,area,lat,lng,feet,index) {
  const url='https://palisadestahoe.roundshot.com/'+id+'/';
  return {...camera('palisades','pano-'+id,name,area,lat,lng,feet,index),
    provider:'Roundshot',url,preview:url+'structure.json'};
}

function brownrice(id,name,lat,lng,feet,index,server) {
  return {...camera('kirkwood',id,name,'Kirkwood · CA',lat,lng,feet,index),
    embed:'https://player.brownrice.com/embed/'+id,
    preview:'https://'+server+'.brownrice.com/cam-images/'+id+'.jpg'};
}

const valley='Olympic Valley · CA', alpine='Alpine Meadows · CA';
export const resortCameras = [
  video('highcamp','High Camp','Palisades Scope',valley,39.19539,-120.26116,8120,2,'EMB_EIFC0000015B'),
  video('palisadesbase','Palisades Base','Palisades Base',valley,39.1964,-120.2354,6230,1,'EMB_ZIGI00000147'),
  video('siberia','Siberia Express','Palisades Siberia Cam',valley,39.18275,-120.27218,8660,3,'EMB_OBCE00000ECB'),
  video('fareast','Far East','Far East Cam',valley,39.19012,-120.23164,7150,4,'EMB_EMST000001C4'),
  panorama('silverado','Silverado · 360°',valley,39.195719,-120.266931,8200,8),
  video('alpinepeak','Alpine Peak · Base Lodge','Alpine Peak Cam',alpine,39.16445,-120.23857,6910,5,'EMB_VPAY0000014C'),
  video('alpinerace','Alpine Race · Kangaroo','Alpine Race Cam',alpine,39.16362,-120.2399,6950,6,'EMB_KIYV000003C2'),
  video('alpinechalet','Alpine Chalet','Alpine Chalet Cam',alpine,39.159465,-120.235381,7080,7,'EMB_FPOI000010AB'),
  panorama('alpine','Alpine Summit · 360°',alpine,39.150858,-120.248306,8490,9),
  brownrice('kirkwoodcornice','Cornice Cam',38.6839,-120.06766,7800,2,'live5'),
  brownrice('kirkwoodredcliffs','Red Cliffs Cam',38.6838,-120.0663,7810,3,'live7'),
  brownrice('kirkwoodsnowstake','Kirkwood Snow Stake',38.688,-120.072,7770,1,'live9'),
];
