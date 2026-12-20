/**
 * Interactive demo: attack an MNIST digit, with and without a defense.
 * Uses adversarial.js (attacks, by Kenny Song) and defenses.js (defenses, added in this fork).
 */
import {fgsm, bim} from './adversarial.js';
import {bitDepthReduction, medianFilter, withPreprocessing} from './defenses.js';

const MODEL_FILES = {
  base: 'data/mnist/mnist_dnn.json',
  advtrain: 'data/mnist/mnist_dnn_advtrain.json',
  distilled: 'data/mnist/mnist_dnn_distilled.json',
};

// For each defense: the model that classifies, the model the attacker differentiates through, and a threat-model note
const DEFENSES = {
  none:      {label: 'None',                         model: m => m.base, attacker: m => m.base,
              note: 'The attacker has full access to the model (white-box).'},
  bitdepth:  {label: 'Bit-depth reduction (2 bit)',  model: m => withPreprocessing(m.base, x => bitDepthReduction(x, 2)), attacker: m => m.base,
              note: 'Oblivious attacker: the examples are crafted on the undefended model, then pass through the defense.'},
  median:    {label: 'Median filter (3x3)',          model: m => withPreprocessing(m.base, x => medianFilter(x, 3)), attacker: m => m.base,
              note: 'Oblivious attacker: the examples are crafted on the undefended model, then pass through the defense.'},
  advtrain:  {label: 'Adversarial training',         model: m => m.advtrain, attacker: m => m.advtrain,
              note: 'White-box: the attacker differentiates through the hardened model itself.'},
  distilled: {label: 'Defensive distillation (T=20)', model: m => m.distilled, attacker: m => m.distilled,
              note: 'White-box: the attacker differentiates through the distilled model itself.'},
};

const ATTACKS = {
  fgsm: (model, x, y, ε) => fgsm(model, x, y, {ε}),
  bim: (model, x, y, ε) => bim(model, x, y, {ε, α: ε / 4, iters: 10}),
};

const $ = id => document.getElementById(id);
const models = {};
let digits = [];       // [{pixels: Float32Array(784), label}]
let selected = 0;

/************************************************************************
* Loading
************************************************************************/

async function load() {
  const [csv] = await Promise.all([
    fetch('data/mnist/mnist_sample.csv').then(r => r.text()),
    ...Object.entries(MODEL_FILES).map(async ([k, url]) => { models[k] = await tf.loadLayersModel(url); }),
  ]);
  digits = csv.trim().split('\n').slice(1).map(line => {
    const cols = line.split(',').map(Number);
    return {label: cols[0], pixels: Float32Array.from(cols.slice(1), v => v / 255)};
  });
}

/************************************************************************
* Drawing
************************************************************************/

/** Draws 784 values in [0, 1] onto a canvas as a grayscale 28x28 image. */
function drawGray(canvas, values) {
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(28, 28);
  values.forEach((v, i) => {
    const g = Math.round(255 * Math.min(1, Math.max(0, v)));
    image.data.set([g, g, g, 255], 4 * i);
  });
  ctx.putImageData(image, 0, 0);
}

function renderPicker() {
  $('picker').innerHTML = '';
  digits.forEach((d, i) => {
    const c = document.createElement('canvas');
    c.width = c.height = 28;
    c.className = 'thumb' + (i === selected ? ' selected' : '');
    c.addEventListener('click', () => { selected = i; renderPicker(); });
    drawGray(c, d.pixels);
    $('picker').appendChild(c);
  });
}

function verdict(pred, truth) {
  const ok = pred.label === truth;
  return `<b class="${ok ? 'ok' : 'bad'}">${pred.label}</b> (${(100 * pred.conf).toFixed(1)}%)`;
}

/************************************************************************
* Run one attack
************************************************************************/

function classify(model, x) {
  return tf.tidy(() => {
    const p = model.predict(x);
    return {label: p.argMax(1).dataSync()[0], conf: p.max().dataSync()[0]};
  });
}

function run() {
  const {pixels, label} = digits[selected];
  const defense = DEFENSES[$('defense').value];
  const ε = Number($('eps').value);
  const model = defense.model(models), attacker = defense.attacker(models);

  const result = tf.tidy(() => {
    const x = tf.tensor2d(pixels, [1, 784]);
    const y = tf.oneHot([label], 10).toFloat();
    const adv = ATTACKS[$('attack').value](attacker, x, y, ε);
    return {adv: adv.dataSync(), before: classify(model, x), after: classify(model, adv)};
  });

  drawGray($('c-orig'), pixels);
  drawGray($('c-adv'), result.adv);
  drawGray($('c-diff'), result.adv.map((v, i) => 0.5 + (v - pixels[i]) / (2 * ε)));  // perturbation, amplified, gray = no change

  const success = result.after.label !== label;
  $('out').innerHTML = `
    <p>True digit: <b>${label}</b></p>
    <p>Prediction on original: ${verdict(result.before, label)}</p>
    <p>Prediction on adversarial: ${verdict(result.after, label)}</p>
    <p class="${success ? 'bad' : 'ok'}"><b>${success ? 'Attack succeeded' : 'Defense held'}</b></p>
    <p class="note">${defense.note}</p>`;
}

/************************************************************************
* Results table (produced by eval/run_eval.js)
************************************************************************/

async function renderResults() {
  const res = await fetch('data/results.json').then(r => r.json());
  const attacks = Object.keys(res.rows[0].attacks).filter(a => !a.startsWith('C&W'));
  const heat = v => `background: hsl(${Math.round(120 * v)}, 60%, ${88 - 18 * (1 - v)}%)`;  // red (0) to green (1)
  const pct = v => (100 * v).toFixed(1) + '%';

  let html = `<thead><tr><td>Defense</td><td>Threat model</td><td>Clean</td>${attacks.map(a => `<td>${a}</td>`).join('')}<td>C&amp;W (targeted success)</td></tr></thead><tbody>`;
  for (const r of res.rows) {
    const cw = r.attacks['C&W (targeted)'];
    html += `<tr><td>${r.defense}</td><td>${r.threat}</td><td>${pct(r.clean)}</td>`;
    html += attacks.map(a => `<td style="${heat(r.attacks[a])}">${pct(r.attacks[a])}</td>`).join('');
    html += cw ? `<td style="${heat(1 - cw.targetHit)}">${pct(cw.targetHit)}</td>` : '<td>n/a</td>';
    html += '</tr>';
  }
  $('results').innerHTML = html + '</tbody>';
  $('results-caption').textContent = `Accuracy under attack on the first ${res.n} MNIST test images (C&W: first ${res.nCW}). Higher is better; for C&W lower is better.`;
}

/************************************************************************
* Init
************************************************************************/

$('eps').addEventListener('input', () => { $('eps-label').textContent = $('eps').value; });
$('run').addEventListener('click', run);

load().then(() => {
  renderPicker();
  $('run').disabled = false;
  $('run').textContent = 'Run attack';
  run();
});
renderResults().catch(() => { $('results-caption').textContent = 'Run eval/run_eval.js to generate results.'; });
