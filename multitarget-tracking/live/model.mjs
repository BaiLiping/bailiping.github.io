export const cases = [
  {id:'occlusion',title:'Occlusion',still:'figure-02.png',animation:'figure-01.gif',observation:'The detector misses a pedestrian for 13 frames.',watch:'Follow the pedestrian’s path before the gap. Where would you expect the next box?'},
  {id:'crossing',title:'Crossing tracks',still:'figure-05.png',animation:'figure-06.gif',observation:'The tracker switches IDs at a crossing.',watch:'Pick one path before the crossing and follow it out the other side.'},
  {id:'bus',title:'Bus-track intersection',still:'figure-03.png',animation:'figure-04.gif',observation:'Two bus tracks end and restart when their paths cross.',watch:'Look for the point at which the original track stops and another begins.'},
  {id:'classification',title:'Alternating classification',still:'figure-22.png',animation:'figure-21.gif',observation:'The same object receives different class labels.',watch:'Watch when the label changes. Stop to see a related still from the archive.'}
];
export function initialState(){return {selected:0,playing:true,visible:true}}
export function transition(state,action){
  if(action.type==='select')return {...state,selected:Math.max(0,Math.min(cases.length-1,Number(action.index)||0)),playing:true};
  if(action.type==='play')return {...state,playing:!state.playing};
  if(action.type==='visibility')return {...state,visible:!!action.visible};
  return initialState();
}
export function currentView(state){const item=cases[state.selected];return {...item,src:'../assets/'+(state.playing&&state.visible?'playback/'+item.animation.replace('.gif','-2x.gif'):item.still),playing:state.playing&&state.visible}}
