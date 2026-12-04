export function numberLabel(value) {
  if (value == null) return "—";
  if (value === -Infinity) return "−∞";
  if (value === Infinity) return "∞";
  if (value === 0 || value === 1) return String(value);
  if (value > .99999 && value < 1) return "1 − " + (1 - value).toExponential(3);
  return String(Number(value.toPrecision(6)));
}

export function originLabel(id) { return id == null ? "unknown" : id === -1 ? "clutter" : "T" + id; }

export function showFields(list, pairs) {
  const fields = document.createDocumentFragment();
  for (const [name, value] of pairs) {
    const div = document.createElement("div"), key = document.createElement("dt"), dd = document.createElement("dd");
    key.textContent = name;
    dd.textContent = typeof value === "string" ? value : numberLabel(value);
    if (typeof value === "number") dd.title = String(value);
    div.append(key, dd); fields.append(div);
  }
  list.replaceChildren(fields);
}

export function svgElement(name, attrs, content) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (content != null) node.textContent = content;
  return node;
}

export function bindIterations(prefix, currentPass, passCount, setPass) {
  const el = key => document.getElementById(prefix + "-" + key);
  let timer;
  function stop() {
    clearInterval(timer);
    timer = undefined;
    el("play").textContent = "Play iterations";
  }
  function seek(index) { stop(); setPass(index); }
  el("scrub").addEventListener("input", () => seek(Number(el("scrub").value) - 1));
  el("pass").addEventListener("change", () => seek((Math.round(el("pass").valueAsNumber) || 1) - 1));
  el("prev").addEventListener("click", () => seek(currentPass() - 1));
  el("next").addEventListener("click", () => seek(currentPass() + 1));
  el("play").addEventListener("click", () => {
    if (timer !== undefined) { stop(); return; }
    if (currentPass() === passCount() - 1) setPass(0);
    el("play").textContent = "Pause iterations";
    timer = setInterval(() => {
      setPass(currentPass() + 1);
      if (currentPass() === passCount() - 1) stop();
    }, 400);
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  return {stop, seek};
}
