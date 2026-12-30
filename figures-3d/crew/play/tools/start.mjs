// node tools/start.mjs [PAGE.html]     how long the page takes to open, stage by stage
import { serve, launch } from './serve.mjs';
const file = process.argv[2], { s, port } = await serve(), b = await launch(1920, 1080);
try { for (let i = 0; i < 2; i++) { const p = await b.newPage(); await p.goto(file ? 'file:///' + file + '?quiet&fixed' : `http://127.0.0.1:${port}/crew/play/build/dev.html?quiet&fixed`); await p.waitForFunction('window.READY===true', { timeout: 90000 }); console.log(await p.evaluate(() => { let t = 0; return performance.getEntriesByType('mark').map(m => { const o = `${(m.startTime / 1000).toFixed(2)} s  (+${((m.startTime - t) / 1000).toFixed(2)})  ${m.name}`; t = m.startTime; return o }).join('\n') + '\n' })); await p.close() } } finally { await b.close(); s.close() }
