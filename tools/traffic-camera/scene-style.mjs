import { stops } from './relief.mjs';

// The DEM is a local set of 256px XYZ tiles. Both sources use the same files
// so the geometry and the hill shading can request different levels of detail.
export const coverage = [-121.43, 38.17, -119.14, 39.865];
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
      { id: 'roads', type: 'line', source: 'osm', 'source-layer': 'transportation', filter: major,
        paint: {'line-color': '#ffe395', 'line-width': range(7, .65, 11, 1.8, 15, 2.8),
          'line-opacity': range(9, .8, 13, .6, 16, .26)} },
      { id: 'route-edge', type: 'line', source: 'profile', paint: {
        'line-color': '#173f54', 'line-width': 6,
      }},
      { id: 'route', type: 'line', source: 'profile', paint: {
        'line-color': '#71e3ff', 'line-width': 3,
      }},
      { id: 'buildings', type: 'fill-extrusion', source: 'osm', 'source-layer': 'building',
        minzoom: 14, filter: ['!', ['has', 'hide_3d']], paint: {
          'fill-extrusion-base': ['coalesce', ['get','render_min_height'], 0],
          'fill-extrusion-height': ['coalesce', ['get','render_height'], 0],
          'fill-extrusion-color': '#ede7db', 'fill-extrusion-opacity': range(14,0,15,.88),
        }},
      { id: 'towns', type: 'symbol', source: 'osm', 'source-layer': 'place',
        filter: ['in','class','city','town','village'], layout: {
          ...title, 'text-size': range(8,12,13,16), 'text-padding': 12,
        }, paint: labels },
      { id: 'peaks', type: 'symbol', source: 'osm', 'source-layer': 'mountain_peak', minzoom: 11,
        filter: ['==','class','peak'], layout: {...title, 'text-size': 12, 'text-padding': 18},
        paint: labels },
      { id: 'road-names', type: 'symbol', source: 'osm', 'source-layer': 'transportation_name',
        minzoom: 12, layout: { ...title, 'symbol-placement': 'line', 'text-size': 12,
          'text-field': ['coalesce',['get','ref'],['get','name']] }, paint: labels },
      { id: 'landmarks', type: 'symbol', source: 'landmarks', layout: {
        ...title, 'text-size': range(8,13,12,19), 'text-letter-spacing': .09,
        'text-transform': 'uppercase',
      }, paint: {...labels,'text-halo-color':'rgba(13,50,68,.65)'} },
    ],
  };
}
