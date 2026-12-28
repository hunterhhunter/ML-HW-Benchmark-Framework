// Regenerate after npm ci. Keep license text and attribution from the installed copies.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'

const root = fileURLToPath(new URL('../', import.meta.url))
const read = (path) => readFileSync(join(root, path), 'utf8').replaceAll('\r\n', '\n')
const { packages } = JSON.parse(read('package-lock.json'))
const output = 'public/third-party-licenses.txt'
const sections = [
  'Third-party notices for the web console',
  'Vite React TypeScript template (v8.0.4)\n' +
    'https://github.com/vitejs/vite/tree/v8.0.4/packages/create-vite/template-react-ts\n\n' +
    read('../LICENSES/Vite-template-MIT.txt').trimEnd(),
]

for (const [path, entry] of Object.entries(packages)) {
  if (!path || entry.dev) continue
  const { name, version } = JSON.parse(read(join(path, 'package.json')))
  if (version !== entry.version || !path.endsWith('node_modules/' + name)) {
    throw new Error('Run npm ci before generating notices for ' + path)
  }
  const files = readdirSync(join(root, path))
    .filter((file) => /^(licen[cs]e|copying|notice)(\.(md|txt))?$/i.test(file))
    .sort()
  if (!files.length) throw new Error('Check license files for ' + name)
  for (const file of files) {
    const body = read(join(path, file)).trimEnd()
    if (!body) throw new Error('Empty notice in ' + path)
    sections.push(name + ' ' + version + ' (' + file + ')\n\n' + body)
  }
}

const text = sections.join('\n\n' + '-'.repeat(72) + '\n\n') + '\n'
if (process.argv.includes('--check')) {
  if (read(output) !== text) throw new Error('Regenerate ' + output + ' with node scripts/third-party-licenses.mjs')
} else {
  writeFileSync(join(root, output), text)
}
