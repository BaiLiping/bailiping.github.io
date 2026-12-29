import { stops } from './relief.mjs?v=16';
import { colors } from './coverage.mjs?v=17';
import { summits } from './peak-data.mjs';

// The DEM is a local set of 256px XYZ tiles. Both sources use the same files
// so the geometry and the hill shading can request different levels of detail.
export const coverage = [-122.78, 37.12, -119.04, 39.865];
export const emptyLine = () => ({ type: 'FeatureCollection', features: [] });
const range = (...entries) => ['interpolate', ['linear'], ['zoom'], ...entries];
const labels = {
  'text-color': '#fff', 'text-halo-color': 'rgba(20,37,42,.86)', 'text-halo-width': 1.5,
};
const title = {
  'text-font': ['Noto Sans Bold'], 'text-padding': 8, 'text-max-width': 9,
  'text-field': ['coalesce', ['get', 'name_en'], ['get', 'name']],
};

export function sceneStyle(shaded, exaggeration) {
  const tiles = new URL('./dem/', import.meta.url).href + '{z}/{x}/{y}.png';
  const dem = {
    type: 'raster-dem', tileSize: 256, encoding: 'terrarium', tiles: [tiles],
    minzoom: 6, maxzoom: 11, bounds: coverage,
  };
  const major = ['in', 'class', 'motorway', 'trunk', 'primary', 'secondary'];
  return {
    version: 8,
    glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
    terrain: { source: 'surface', exaggeration },
    sky: {
      'sky-color': '#6ba2cf', 'horizon-color': '#f6f5ee', 'fog-color': '#dceafa',
      'sky-horizon-blend': .7, 'horizon-fog-blend': .84, 'fog-ground-blend': .18,
    },
    sources: {
      surface: dem, height: { ...dem },
      ortho: {
        type: 'raster', tileSize: 256, maxzoom: 16,
        tiles: ['https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}'],
        attribution: 'USGS / USDA',
      },
      osm: { type: 'vector', url: 'https://tiles.openfreemap.org/planet' },
      profile: { type: 'geojson', data: emptyLine() },
      drive: { type: 'geojson', data: emptyLine(), tolerance: 0 },
      blackouts: { type: 'geojson', data: emptyLine(), tolerance: 0 },
      termini: { type: 'geojson', data: emptyLine() },
      towers: { type: 'geojson', data: emptyLine() },
      summits: {type:'geojson', data:{type:'FeatureCollection', features:summits}},
      pinSpaces: {type:'geojson', data:emptyLine()},
      landmarks: {
        type: 'geojson',
        data: {type: 'FeatureCollection', features: [
          {type: 'Feature', properties: {name: 'Lake Tahoe'},
            geometry: {type: 'Point', coordinates: [-120.032,39.085]}},
          {type: 'Feature', properties: {name: 'RNO'},
            geometry: {type: 'Point', coordinates: [-119.7757,39.5055]}},
        ]},
      },
    },
    layers: [
      { id: 'backdrop', type: 'background', paint: {'background-color': '#d5dfdd'} },
      { id: 'elevation', type: 'color-relief', source: 'height', paint: {
        'color-relief-color': ['interpolate', ['linear'], ['elevation'],
          ...stops.flatMap(([ft, color]) => [ft*.3048, color])],
      }},
      { id: 'imagery', type: 'raster', source: 'ortho', paint: {
        'raster-brightness-min': .09, 'raster-saturation': .1,
        'raster-opacity': shaded ? .82 : 1, 'raster-fade-duration': 160,
      }},
      { id: 'light', type: 'hillshade', source: 'height', paint: {
        'hillshade-exaggeration': .44, 'hillshade-shadow-color': '#102944',
        'hillshade-highlight-color': '#fff3d4', 'hillshade-accent-color': '#233751',
        'hillshade-illumination-anchor': 'map',
      }},
      { id: 'lakes', type: 'fill', source: 'osm', 'source-layer': 'water', paint: {
        'fill-color': '#187fb4', 'fill-opacity': range(8, .88, 12, .73, 16, .28),
      }},
      { id: 'state', type: 'line', source: 'osm', 'source-layer': 'boundary',
        filter: ['==', 'admin_level', 4], paint: {
          'line-color': '#faf7f0', 'line-width': 1, 'line-opacity': .48, 'line-dasharray': [6,4],
        }},
      { id: 'gap-areas', type: 'fill', source: 'blackouts', filter: ['==','$type','Polygon'],
        paint: {'fill-color':'#ee163a', 'fill-opacity':range(7,.85,10,.64,13,.4)} },
      { id: 'gap-boundary', type: 'line', source: 'blackouts', filter: ['==','$type','Polygon'],
        paint: {'line-color':'#9d0029', 'line-width': range(8,1,12,2), 'line-opacity':.88} },
      { id: 'roads', type: 'line', source: 'osm', 'source-layer': 'transportation', filter: major,
        paint: {'line-color': '#ffe395', 'line-width': range(7, .65, 11, 1.8, 15, 2.8),
          'line-opacity': range(9, .8, 13, .6, 16, .26)} },
      { id: 'route-edge', type: 'line', source: 'profile', paint: {
        'line-color': '#173f54', 'line-width': 6,
      }},
      { id: 'route', type: 'line', source: 'profile', paint: {
        'line-color': '#71e3ff', 'line-width': 3,
      }},
      { id: 'drive-edge', type: 'line', source: 'drive', layout: {'line-join':'round'}, paint: {
        'line-color': '#fff', 'line-width': range(6,7,10,9,15,12),
      }},
      { id: 'drive-line', type: 'line', source: 'drive', layout: {'line-join':'round'}, paint: {
        'line-color': ['match',['get','status'],'covered',colors.covered,'gap',colors.gap,colors.unknown],
        'line-width': range(6,4.5,10,6,15,8),
      }},
      { id: 'gap-edge', type: 'line', source: 'blackouts', filter: ['==','$type','LineString'],
        layout: {'line-cap':'round','line-join':'round'}, paint: {
          'line-color':'#fff', 'line-width':range(6,13,10,12,15,14),
        }},
      { id: 'drive-gaps', type: 'line', source: 'blackouts', filter: ['==','$type','LineString'],
        layout: {'line-cap':'round','line-join':'round'}, paint: {
          'line-color': '#d8002c', 'line-width': range(6,9,10,8,15,10),
        }},
      { id: 'drive-unknown', type: 'line', source: 'drive', filter: ['==','status','unknown'],
        paint: {'line-color':'#fff', 'line-dasharray':[2,2], 'line-width':1.5} },
      { id: 'buildings', type: 'fill-extrusion', source: 'osm', 'source-layer': 'building',
        minzoom: 14, filter: ['!', ['has', 'hide_3d']], paint: {
          'fill-extrusion-base': ['coalesce', ['get','render_min_height'], 0],
          'fill-extrusion-height': ['coalesce', ['get','render_height'], 0],
          'fill-extrusion-color': '#ede7db', 'fill-extrusion-opacity': range(14,0,15,.88),
        }},
      { id: 'cell-sites', type: 'circle', source: 'towers', paint: {
        'circle-radius': range(6,4,10,6,14,8), 'circle-color':'#7324af',
        'circle-stroke-width':1.7, 'circle-stroke-color':'white',
      }},
      { id: 'drive-ends', type: 'circle', source: 'termini', paint: {
        'circle-color':'#113b31','circle-radius':6,'circle-stroke-width':2,'circle-stroke-color':'#fff',
      }},
      { id: 'peaks', type: 'symbol', source: 'osm', 'source-layer': 'mountain_peak', minzoom: 11,
        filter: ['all',['==','class','peak'],['!in','name',...summits.map(f=>f.properties.name)]],
        layout: {...title, 'text-size': 12, 'text-padding': 18}, paint: labels },
      { id: 'towns', type: 'symbol', source: 'osm', 'source-layer': 'place',
        filter: ['in','class','city','town','village'], layout: {
          ...title, 'text-size': range(8,12,13,16), 'text-padding': 8,
          'text-variable-anchor':['center','top','bottom','left','right'], 'text-radial-offset':1,
        }, paint: labels },
      { id: 'summits', type: 'symbol', source: 'summits', minzoom: 8,
        filter: ['<=',['get','zoom'],['zoom']], layout: {
          ...title, 'symbol-sort-key':['get','rank'], 'icon-image':'summit',
          'icon-padding':1, 'text-variable-anchor':['bottom','top','left','right','bottom-right','bottom-left'],
          'text-radial-offset':.8, 'text-padding':4, 'text-size':range(8,11,11,13,14,15),
          'text-max-width':10,
        }, paint:{
          'text-opacity':['case',['boolean',['feature-state','open'],false],0,1],
          'text-color':'#282451','text-halo-color':'#fffffff2','text-halo-width':1.9,
        } },
      // DOM camera pins are outside MapLibre's collision system. Reserve their
      // screen space before placing peak and town labels.
      { id:'pin-spaces', type:'symbol', source:'pinSpaces', layout:{
          'icon-image':'pin-space','icon-anchor':'bottom','icon-allow-overlap':true,
        } },
      { id: 'road-names', type: 'symbol', source: 'osm', 'source-layer': 'transportation_name',
        minzoom: 12, layout: { ...title, 'symbol-placement': 'line', 'text-size': 12,
          'text-field': ['coalesce',['get','ref'],['get','name']] }, paint: labels },
      { id: 'landmarks', type: 'symbol', source: 'landmarks', layout: {
        ...title, 'text-size': range(8,13,12,19), 'text-letter-spacing': .09,
        'text-transform': 'uppercase',
      }, paint: {...labels,'text-halo-color':'rgba(13,50,68,.65)'} },
      { id: 'drive-cities', type: 'symbol', source: 'termini', layout: {
        ...title, 'text-size': 14, 'text-variable-anchor': ['bottom','top','left','right'],
        'text-radial-offset': .8, 'text-padding': 6,
      }, paint: {...labels,'text-halo-width':2} },
    ],
  };
}
