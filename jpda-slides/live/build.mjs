import {readFileSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';

// Give the opaque, scripts-only iframe a self-contained module. Avoid requiring
// CORS on local previews or a second copy of the inference implementation.
export function buildLab() {
  const read = name => readFileSync(new URL(name,import.meta.url),'utf8');
  const program = ['../../jpda/math.mjs','model.mjs','render.mjs','app.mjs'].map(file => {
    const source = read(file)
      .replace(/^import \{[^}]+\} from '[^']+';$/gm,'')
      .replace(/^export (?=(?:function|const) )/gm,'');
    assert.doesNotMatch(source,/^(?:import|export) |<\/script/im);
    return '// '+file+'\n'+source;
  }).join('\n');
  new Function(program);
  const html = read('template.html.in').replace('<script type="module" src="./app.mjs"></script>',
    () => '<script type="module">\n'+program+'\n  </script>');
  writeFileSync(new URL('index.html',import.meta.url),html);
}
