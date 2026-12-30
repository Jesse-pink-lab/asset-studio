// node tools/bundle.mjs ENTRY.js OUT.js     one script for a page that loads its models by address
import * as esbuild from 'esbuild';
const [, , entry, out] = process.argv; await esbuild.build({ entryPoints: [entry], bundle: true, format: 'esm', outfile: out, target: 'es2022', loader: { '.glsl': 'text' }, logLevel: 'warning' });
