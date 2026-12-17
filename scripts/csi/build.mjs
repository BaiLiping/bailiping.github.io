import { build } from 'vite'
import { cp, mkdir, rm, readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

process.chdir(fileURLToPath(new URL('.', import.meta.url)))
const pages = ['csi-monitor', 'csi-sensing']
await build({
  publicDir: false,
  build: {
    assetsDir: 'assets/csi/ui',
    rollupOptions: { input: pages.map(page => page + '/index.html') }
  }
})
// Replace just this application's compiled files. Leave the measurements alone.
const ui = 'assets/csi/ui'
await rm('../../' + ui, { recursive: true, force: true })
await cp('dist/' + ui, '../../' + ui, { recursive: true })
for (const page of pages) {
  await mkdir('../../' + page, { recursive: true })
  await cp('dist/' + page + '/index.html', '../../' + page + '/index.html')
}
const notices = []
for (const name of ['react','react-dom','scheduler','lucide-react','@fontsource-variable/inter']) {
  const license = await readFile('node_modules/' + name + '/LICENSE', 'utf8')
  notices.push(name + '\n' + license.trim())
}
await writeFile('../../assets/csi/licenses.txt', notices.join('\n\n') + '\n')
