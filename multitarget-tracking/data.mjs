import fs from 'node:fs';
export const sources={repo:'https://github.com/BaiLiping/RFS_Filters',evaluation:'https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md'};
// Pin sources behind the historical results to the revision reviewed for this page.
// Runnable examples and the maintained Python modules follow the default branch.
const reviewed = '7d7b9bce1846a67c7fe48d9e10236a8b30d7a9c5';
export const code = {
  simulation: `${sources.repo}/tree/master/simulation`,
  runner: `${sources.repo}/blob/master/nuScenes/tracking.py`,
  filters: `${sources.repo}/tree/master/rfs_filters/filters`,
  examples: `${sources.repo}/blob/master/nuScenes/README.md`,
  procedure: `${sources.repo}/blob/${reviewed}/nuScenes/trackers/PMBMGNN/README.md`,
  evaluation: `${sources.repo}/tree/${reviewed}/nuScenes/evaluate`,
  visualization: `${sources.repo}/blob/${reviewed}/nuScenes/visualize_tracking_result.py`,
  archivedReadme: `${sources.repo}/blob/${reviewed}/README.md`,
  archivedSimulation: `${sources.repo}/tree/${reviewed}/simulation`,
  archivedTrackers: `${sources.repo}/tree/${reviewed}/nuScenes/trackers`,
};
export const figures=JSON.parse(fs.readFileSync(new URL('./assets/figures.json',import.meta.url),'utf8'));
const log=fs.readFileSync(new URL('./assets/validation-results.txt',import.meta.url),'utf8');
const classNames={bicycle:'Bicycle',bus:'Bus',car:'Car',motorcy:'Motorcycle',pedestr:'Pedestrian',trailer:'Trailer',truck:'Truck'};
export const results=log.split('\n').filter(l=>/^(bicycle|bus|car|motorcy|pedestr|trailer|truck)\s/.test(l)).map(l=>{const [label,...v]=l.trim().split(/\s+/);return {name:classNames[label],amota:Number(v[0]),amotp:Number(v[1]),recall:Number(v[2]),ids:Number(v[13]),fragmentations:Number(v[14])}});
export const metrics=Object.fromEntries(log.split('Aggregated results:')[1].trim().split('\n').filter(l=>/^\w+\s+[\d.]+$/.test(l)).map(l=>{const [k,v]=l.trim().split(/\s+/);return [k,Number(v)]}));
export const groups=[
 {id:'occlusion',title:'Occlusion and missed detections',indices:[1,2]},
 {id:'crossing',title:'Crossings and overlapping tracks',indices:[3,4,5,6,31]},
 {id:'classification',title:'Classification changes',indices:[7,8,19,20,21,22,23,25,28,32,35,40]},
 {id:'birth',title:'Birth-rate tuning and track restarts',indices:[9,11,12,13,14,15,16,17,18,26,34,38,39]},
 {id:'turning',title:'Turning motion',indices:[29,30,33,41]},
 {id:'comparison',title:'TO-PMB and MHT comparisons',indices:[43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,64,65]},
 {id:'coalescence',title:'Coalescence and long associations',indices:[66,67,68,69,70,71,72,73]},
 {id:'additional',title:'Additional source figures and sequence',indices:[10,24,27,36,37,42,62,63]}
];
export function figure(index){return figures.find(f=>f.index===index)}
export const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
export const figureUrl=index=>{const file=figure(index).file;return './assets/'+(file.endsWith('.gif')?'playback/'+file.replace('.gif','-2x.gif'):file)};
export const figureDetailUrl=index=>'./#figure-'+index;

// Chapter destinations double as the slide IDs for the article's deep links.
export const chapters = [
  {id:'approach', label:'Tracking', start:'question', question:'How does a track keep its ID?', topic:'One car, a missed detection and the choice of a match'},
  {id:'results', label:'Results', start:'validation', question:'What does the validation score tell us?', topic:'Accuracy, position error and identity switches'},
  {id:'analysis', label:'Failure cases', start:'sequences', question:'Where do identities break?', topic:'Occlusion, crossings, changing labels and turns'},
  {id:'tuning', label:'Trade-offs', start:'birth', question:'When should a track end?', topic:'The cost of starting too many or too few tracks'},
];
export const num = n => String(n).padStart(2, '0');
export const ranked = [...results].sort((a,b) => b.amota - a.amota);
export const byClass = Object.fromEntries(results.map(r => [r.name, r]));
export const logUrl = './assets/validation-results.txt';

// Handwritten nuScenes-format example, run with GNN-PMB at the pinned revision.
// Positions are x coordinates in metres, rounded to two decimal places.
export const exampleUrl = sources.repo + '/blob/d3385123b78e9f7b09f10db572a28b0ef04fa35b/nuScenes/README.md#try-a-four-sample-scene';
export const frames = [
  {time:0, detection:10, estimate:10},
  {time:0.5, detection:11, estimate:11},
  {time:0.9, detection:null, estimate:11.8},
  {time:1.5, detection:13.1, estimate:13.09},
];

export const failureCases = [
  {
    id:'crossings', label:'Crossing tracks', figure:3, group:'crossing',
    title:'Two bus tracks restart at a crossing',
    observed:'The buses cross paths. Both tracks end near the intersection, and the tracker starts new ones.',
    test:'Compare the possible matches on either side of the crossing. Could either bus have gone undetected for a frame?',
    caption:'Both buses lose their original tracks around the intersection.',
  },
  {
    id:'classification', label:'Changing labels', figure:22, group:'classification',
    title:'A change of class can split a track',
    observed:'The detector alternates between labels for one object. A tracker that processes each class separately can lose the match.',
    test:'Combine class evidence across frames and check whether the same ID survives a brief change of label.',
    caption:'The archive records alternating class labels along this trajectory.',
  },
  {
    id:'turning', label:'Turning motion', figure:29, group:'turning',
    title:'A track ends during a turn',
    observed:'The track ends as the path curves. In this example the tracker already uses radar velocity.',
    test:'Compare straight-line and turning predictions on the same detections. Does the next box fall outside the region the tracker searches?',
    caption:'Follow the bend in the blue trajectory through the centre of the plot.',
  },
];
