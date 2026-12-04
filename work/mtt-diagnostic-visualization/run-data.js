// Share the run-wide tables across the spatial and factor-graph views.
function jsonFile(path) {
  let pending;
  return () => {
    if (!pending) pending = fetch(path).then(response => {
      if (!response.ok) throw new Error(path + " returned HTTP " + response.status);
      return response.json();
    }).catch(error => { pending = null; throw error; });
    return pending;
  };
}

export const getTrackRun = jsonFile("./data/animation.json");
export const getScanContext = jsonFile("./data/scan-context.json");
export const getEttPriors = jsonFile("./data/ett-bp/message-inputs.json");
