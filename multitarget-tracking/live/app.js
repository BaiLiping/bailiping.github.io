(()=>{
const cases = [
  {id:'occlusion',title:'Occlusion',still:'figure-02.png',animation:'figure-01.gif',observation:'The detector misses a pedestrian for 13 frames.',watch:'Follow the pedestrian’s path before the gap. Where would you expect the next box?'},
  {id:'crossing',title:'Crossing tracks',still:'figure-05.png',animation:'figure-06.gif',observation:'The tracker switches IDs at a crossing.',watch:'Pick one path before the crossing and follow it out the other side.'},
  {id:'bus',title:'Bus-track intersection',still:'figure-03.png',animation:'figure-04.gif',observation:'Two bus tracks end and restart when their paths cross.',watch:'Look for the point at which the original track stops and another begins.'},
  {id:'classification',title:'Alternating classification',still:'figure-22.png',animation:'figure-21.gif',observation:'The same object receives different class labels.',watch:'Watch when the label changes. Stop to see a related still from the archive.'}
];
function initialState(){return {selected:0,playing:true,visible:true}}
function transition(state,action){
  if(action.type==='select')return {...state,selected:Math.max(0,Math.min(cases.length-1,Number(action.index)||0)),playing:true};
  if(action.type==='play')return {...state,playing:!state.playing};
  if(action.type==='visibility')return {...state,visible:!!action.visible};
  return initialState();
}
function currentView(state){const item=cases[state.selected];return {...item,src:'../assets/'+(state.playing&&state.visible?'playback/'+item.animation.replace('.gif','-2x.gif'):item.still),playing:state.playing&&state.visible}}

let state=initialState();
if(new URLSearchParams(location.search).get('embed')==='region')document.documentElement.dataset.embedded='true';
const scene=document.querySelector('#scene'),picture=document.querySelector('#picture'),play=document.querySelector('#play');
scene.innerHTML=cases.map((c,i)=>`<option value="${i}">${c.title}</option>`).join('');
function render(){const v=currentView(state);if(picture.getAttribute('src')!==v.src)picture.src=v.src;picture.alt=`Original nuScenes visualization: ${v.title}. ${v.observation}`;document.querySelector('#observation').textContent=v.observation;document.querySelector('#watch').textContent=v.watch;play.textContent=v.playing?'Stop animation':'Play animation';play.setAttribute('aria-pressed',String(v.playing));document.querySelector('#full-image').href=v.src;scene.value=state.selected;document.querySelector('#status').textContent=v.playing?'Playing at 2× · loops continuously':'Still image';}
scene.addEventListener('change',()=>{state=transition(state,{type:'select',index:scene.value});render()});
play.addEventListener('click',()=>{state=transition(state,{type:'play'});render()});
window.addEventListener('message',event=>{if(event.source!==parent)return;if(event.data?.type==='bento-live-pause'||event.data?.type==='bento-live-resume'){state=transition(state,{type:'visibility',visible:event.data.type==='bento-live-resume'});render()}});
document.addEventListener('visibilitychange',()=>{if(document.hidden){state=transition(state,{type:'visibility',visible:false});render()}else{state={...state,visible:true};render()}});
picture.addEventListener('error',()=>{document.querySelector('#status').textContent='Image unavailable. Try another sequence or reload the page.'});
render();

})();
