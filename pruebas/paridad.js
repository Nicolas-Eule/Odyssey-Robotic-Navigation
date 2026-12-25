// Lee casos en JSON por stdin, corre cada mision y devuelve el resultado.
const N = require('../visor/nucleo.js');
const casos = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(casos.map(c => {
  const e = N.ESCENAS[c.escena], ny = N.ANCHOS[e], t = N.generarTerreno(e, ny, c.dif, N.semilla(c.seed));
  const r = N.mision({ H: t.H, ny, rob: N.ROBOTS[c.robot], pol: c.pol, sensor: c.sensor, tray: c.tray, rec: c.rec, dirigido: true, usaRec: true, mecanismo: true, seed: c.seed });
  let sh = 0; for (const v of t.H) sh += v;
  return [r.res, r.dist, r.tiempo, r.ops, r.ciclo, sh];
})));
