// Share the run-wide tables across the spatial and factor-graph views.
const files = new Map();
function jsonFile(path) {
  if (!files.has(path)) {
    const pending = fetch(path).then(response => {
      if (!response.ok) throw new Error(path + " returned HTTP " + response.status);
      return response.json();
    }).catch(error => { files.delete(path); throw error; });
    files.set(path,pending);
  }
  return files.get(path);
}

export function selectedEttRun() {
  return new URLSearchParams(location.search).get("ett")==="damped" ? "damped" : "undamped";
}

export function saveEttRun(run,frame) {
  const url = new URL(location.href);
  url.searchParams.set("ett",run);
  url.searchParams.set("frame",String(frame));
  history.replaceState(history.state,"",url);
}

export const ettDirectory = run => run==="damped" ? "./data/ett-bp-damped" : "./data/ett-bp";
const runDirectory = run => run==="damped" ? ettDirectory(run) : "./data";
export const getTrackRun = run => jsonFile(runDirectory(run)+"/animation.json");
export const getScanContext = run => jsonFile(runDirectory(run)+"/scan-context.json");
export const getEttPriors = run => jsonFile(ettDirectory(run)+"/message-inputs.json");
export const getEttCatalog = run => jsonFile(ettDirectory(run)+"/index.json");
