// Evaluates attacks (FGSM, BIM, C&W) against defenses on MNIST and writes the results table.
//   node run_eval.js [--n 2000] [--cw 200] [--trainN 30000] [--retrain]
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import * as tf from '@tensorflow/tfjs';
import {setWasmPaths} from '@tensorflow/tfjs-backend-wasm';
import {loadModelFile, saveModelFile, loadMnistCsv} from './lib/io.js';

// The WASM backend is ~4x faster than the default pure-JS CPU backend and needs no native install
setWasmPaths(path.join(path.dirname(fileURLToPath(import.meta.url)), 'node_modules/@tensorflow/tfjs-backend-wasm/dist/') + '/');
await tf.setBackend('wasm');
await tf.ready();

globalThis.tf = tf;  // adversarial.js and defenses.js expect a global `tf`
const {fgsm, bim, cw} = await import('../src/adversarial.js');
const D = await import('../src/defenses.js');

const args = process.argv.slice(2);
const opt = (name, dflt) => args.includes(name) ? Number(args[args.indexOf(name) + 1]) : dflt;
const N = opt('--n', 2000), N_CW = opt('--cw', 200), TRAIN_N = opt('--trainN', 30000), RETRAIN = args.includes('--retrain');

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'docs', 'data');
const mnist = f => path.join(root, 'mnist', f);
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

/************************************************************************
* Models: the pre-trained baseline plus the two trained defenses (cached on disk)
************************************************************************/

async function getDefendedModel(file, build) {
  if (!RETRAIN && fs.existsSync(mnist(file))) { log('loading cached', file); return loadModelFile(mnist(file)); }
  const model = await build();
  await saveModelFile(model, mnist(file));
  return model;
}

const base = await loadModelFile(mnist('mnist_dnn.json'));
let train;  // loaded lazily: only needed when a defense has to be trained
const getTrain = async () => train ??= await loadMnistCsv(mnist('mnist_train.csv'), TRAIN_N);

const advTrained = await getDefendedModel('mnist_dnn_advtrain.json', async () => {
  log('adversarial training (BIM, ε=0.2) ...');
  const {x, y} = await getTrain();
  return D.adversarialTraining(await loadModelFile(mnist('mnist_dnn.json')), x, y,
    {ε: 0.2, epochs: 5, onEpoch: (e, l) => log(`  epoch ${e} loss ${l.toFixed(4)}`)});
});
const distilled = await getDefendedModel('mnist_dnn_distilled.json', async () => {
  log('defensive distillation (T=20) ...');
  const {x, y} = await getTrain();
  return D.distill(x, y, {T: 20, epochs: 8, onEpoch: (n, e, l) => log(`  ${n} epoch ${e} loss ${l.toFixed(4)}`)});
});

/************************************************************************
* Evaluation
************************************************************************/

const test = await loadMnistCsv(mnist('mnist_test.csv'), N);
const labels = tf.tensor1d(test.labels, 'int32');
const accuracy = (model, x) => tf.tidy(() => model.predict(x).argMax(1).equal(labels.slice(0, x.shape[0])).mean().dataSync()[0]);

const ATTACKS = [
  ...[0.1, 0.2, 0.3].map(ε => ({name: `FGSM ε=${ε}`, run: (m, x, y) => fgsm(m, x, y, {ε})})),
  ...[0.1, 0.2, 0.3].map(ε => ({name: `BIM ε=${ε}`, run: (m, x, y) => bim(m, x, y, {ε, α: ε / 4, iters: 10})})),
];

/** C&W is a per-image targeted attack: returns accuracy on the adversarial images and mean L2 distortion. */
function evalCW(attackModel, evalModel) {
  let correct = 0, hit = 0, l2 = 0;
  for (let i = 0; i < N_CW; i++) {
    const target = (test.labels[i] + 1 + (i % 9)) % 10;
    const [xi, yi, ti] = tf.tidy(() => [test.x.slice([i, 0], [1, 784]), test.y.slice([i, 0], [1, 10]), tf.oneHot([target], 10).toFloat()]);
    // C&W optimizes atanh(2x-1), which is infinite for pixels exactly at 0 or 1 (and turns into NaN),
    // so we start from the image clipped slightly inside (0, 1)
    const adv = cw(attackModel, xi.clipByValue(1e-3, 1 - 1e-3), yi, ti, {c: 5, κ: 1, iters: 100});
    const pred = evalModel.predict(adv).argMax(1).dataSync()[0];
    correct += pred === test.labels[i]; hit += pred === target;
    l2 += tf.norm(adv.sub(xi)).dataSync()[0];
    if (adv.dataSync().some(Number.isNaN)) { throw new Error(`C&W produced NaN for test image ${i}`); }
    tf.dispose([xi, yi, ti, adv]);
  }
  return {acc: correct / N_CW, targetHit: hit / N_CW, l2: l2 / N_CW};
}

// Each row: the model that is evaluated, and the model the attacker differentiates through.
//  - white-box: attacker has the defended model itself (strongest, the realistic threat model)
//  - oblivious: attacker crafts examples on the undefended model, unaware of the preprocessing
const median = D.withPreprocessing(base, x => D.medianFilter(x, 3));
const ROWS = [
  {name: 'Undefended', model: base, attacker: base, threat: 'white-box'},
  {name: 'Bit-depth reduction (2 bit)', model: D.withPreprocessing(base, x => D.bitDepthReduction(x, 2)), attacker: base, threat: 'oblivious'},
  {name: 'Median filter 3x3', model: median, attacker: base, threat: 'oblivious'},
  {name: 'Median filter 3x3', model: median, attacker: median, threat: 'white-box (adaptive)', noCW: true},
  {name: 'Adversarial training', model: advTrained, attacker: advTrained, threat: 'white-box'},
  {name: 'Defensive distillation (T=20)', model: distilled, attacker: distilled, threat: 'white-box'},
];

const results = {n: N, nCW: N_CW, rows: []};
for (const row of ROWS) {
  log('evaluating', row.name, `[${row.threat}]`);
  const out = {defense: row.name, threat: row.threat, clean: accuracy(row.model, test.x), attacks: {}};
  for (const atk of ATTACKS) {
    const adv = tf.tidy(() => atk.run(row.attacker, test.x, test.y));
    out.attacks[atk.name] = accuracy(row.model, adv);
    adv.dispose();
  }
  if (!row.noCW) { out.attacks['C&W (targeted)'] = evalCW(row.attacker, row.model); }
  results.rows.push(out);
}

/************************************************************************
* Report
************************************************************************/

fs.writeFileSync(path.join(root, 'results.json'), JSON.stringify(results, null, 2));

const pct = v => (100 * v).toFixed(1) + '%';
const cols = ATTACKS.map(a => a.name);
let md = `# Evaluation results (MNIST, first ${N} test images; C&W on first ${N_CW})\n\n`;
md += `Cells show **accuracy under attack** (higher = more robust). C&W is targeted; its cell shows accuracy / targeted success rate / mean L2 distortion.\n\n`;
md += `| Defense | Threat model | Clean | ${cols.join(' | ')} | C&W (targeted) |\n|${'---|'.repeat(cols.length + 4)}\n`;
for (const r of results.rows) {
  const c = r.attacks['C&W (targeted)'];
  md += `| ${r.defense} | ${r.threat} | ${pct(r.clean)} | ${cols.map(k => pct(r.attacks[k])).join(' | ')} | ${c ? `${pct(c.acc)} / ${pct(c.targetHit)} / ${c.l2.toFixed(2)}` : 'n/a'} |\n`;
}
fs.writeFileSync('RESULTS.md', md);
console.log('\n' + md);
