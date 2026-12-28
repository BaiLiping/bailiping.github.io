const NS = 'http://www.w3.org/2000/svg';
export function add(node, tag, attributes, text) {
  const shape = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attributes)) shape.setAttribute(k, v);
  if (text !== undefined) shape.textContent = text;
  node.append(shape);
  return shape;
}

export function text(svg, x, y, value, anchor='middle', cls='') {
  return add(svg, 'text', {x,y,'text-anchor':anchor, class:cls},value);
}
