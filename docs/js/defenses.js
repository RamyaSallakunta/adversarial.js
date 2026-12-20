/**
 * Defenses against adversarial examples, built on top of adversarial.js.
 *
 * Added in the RamyaSallakunta/adversarial.js fork, an extension of Kenny Song's adversarial.js.
 * Like adversarial.js, this module expects TensorFlow.js to be available as the global `tf`.
 *
 * Two kinds of defense live here:
 *  - Input preprocessing ("feature squeezing"): cheap transforms applied before the model.
 *  - Training-time defenses: adversarial training and defensive distillation, which return
 *    a new, hardened model.
 */
import {bim} from './adversarial.js';

/************************************************************************
* Input preprocessing
************************************************************************/

/**
 * Bit-depth reduction: quantizes pixel values in [0, 1] to 2^bits levels, which erases
 * small perturbations. (Xu et al., "Feature Squeezing", 2018)
 *
 * @param {tf.Tensor} img - Images with shape [batch, pixels], values in [0, 1].
 * @param {number} bits - Bits per pixel to keep.
 */
export function bitDepthReduction(img, bits = 2) {
  const levels = 2 ** bits - 1;
  return tf.round(img.mul(levels)).div(levels);
}

/**
 * Median filter over square images (e.g. 28x28 MNIST digits flattened to 784 pixels).
 *
 * @param {tf.Tensor} img - Images with shape [batch, side*side].
 * @param {number} size - Odd window size.
 */
export function medianFilter(img, size = 3) {
  const batch = img.shape[0];
  const side = Math.round(Math.sqrt(img.shape[1]));
  const r = (size - 1) / 2;
  const padded = img.reshape([batch, side, side]).pad([[0, 0], [r, r], [r, r]], 0);

  // Stack every shifted copy of the image, then take the median along the stack axis
  const shifts = [];
  for (let dy = 0; dy < size; dy++) {
    for (let dx = 0; dx < size; dx++) {
      shifts.push(padded.slice([0, dy, dx], [batch, side, side]));
    }
  }
  const mid = Math.floor(shifts.length / 2);

  // tf.topk has no gradient, so we define the median's gradient ourselves: it flows to the
  // window element(s) that equal the median (split evenly on ties). This keeps the filter
  // differentiable, so gradient-based attacks can target it directly.
  const median = tf.customGrad((stacked, save) => {
    const med = tf.topk(stacked, mid + 1).values.slice([0, 0, 0, mid], [batch, side, side, 1]);
    save([stacked, med]);
    return {
      value: med.reshape([batch, side, side]),
      gradFunc: (dy, [stackedIn, medIn]) => {
        const mask = stackedIn.equal(medIn).toFloat();
        return mask.div(mask.sum(3, true)).mul(dy.expandDims(3));
      },
    };
  });
  return median(tf.stack(shifts, 3)).reshape([batch, side * side]);
}

/**
 * Wraps a model so that every input goes through `preprocess` first.
 * The result exposes predict(), so it can be passed to any attack in adversarial.js.
 */
export function withPreprocessing(model, preprocess) {
  return {predict: img => model.predict(preprocess(img))};
}

/************************************************************************
* Adversarial training
************************************************************************/

/**
 * Adversarial training (Madry et al., 2018): every step trains on a clean batch plus a
 * batch of adversarial examples crafted against the *current* weights.
 * The model is trained in place.
 *
 * @param {tf.LayersModel} model - Softmax classifier to harden (modified in place).
 * @param {tf.Tensor} x - Training images [n, pixels].
 * @param {tf.Tensor} y - One-hot training labels [n, classes].
 * @param {Object} config
 * @param {number} config.ε - L_inf budget of the training attack.
 * @param {number} config.iters - BIM steps used to craft training examples.
 * @param {function} config.onEpoch - Optional callback (epoch, loss).
 */
export async function adversarialTraining(model, x, y, {ε = 0.2, iters = 5, epochs = 5, batchSize = 128, lr = 0.001, onEpoch = null} = {}) {
  model.compile({optimizer: tf.train.adam(lr), loss: 'categoricalCrossentropy'});
  const n = x.shape[0];

  for (let epoch = 0; epoch < epochs; epoch++) {
    const order = tf.util.createShuffledIndices(n);
    let lossSum = 0, batches = 0;
    for (let start = 0; start + batchSize <= n; start += batchSize) {
      const idx = tf.tensor1d(Array.from(order.slice(start, start + batchSize)), 'int32');
      const loss = tf.tidy(() => {
        const xb = x.gather(idx), yb = y.gather(idx);
        const adv = bim(model, xb, yb, {ε, α: ε / (iters / 2), iters});
        return [xb.concat(adv), yb.concat(yb)];
      });
      lossSum += await model.trainOnBatch(loss[0], loss[1]);
      tf.dispose([idx, ...loss]);
      batches++;
    }
    if (onEpoch) { onEpoch(epoch + 1, lossSum / batches); }
  }
  return model;
}

/************************************************************************
* Defensive distillation
************************************************************************/

/**
 * Builds a small dense classifier. With `softmax: false` it outputs logits.
 */
export function buildDense({inputDim = 784, hidden = 128, classes = 10, softmax = true} = {}) {
  const model = tf.sequential();
  model.add(tf.layers.dense({units: hidden, activation: 'relu', inputShape: [inputDim]}));
  model.add(tf.layers.dense({units: classes}));
  if (softmax) { model.add(tf.layers.softmax()); }
  return model;
}

/**
 * Defensive distillation (Papernot et al., 2016).
 *  1. Train a teacher with softmax temperature T.
 *  2. Label the training set with the teacher's soft probabilities (at temperature T).
 *  3. Train a student of the same architecture on those soft labels, also at temperature T.
 *  4. Deploy the student at temperature 1.
 *
 * @returns {tf.LayersModel} The distilled model, ending in a softmax layer (like the other models).
 */
export async function distill(x, y, {T = 20, epochs = 8, batchSize = 128, hidden = 128, onEpoch = null} = {}) {
  const loss = (yTrue, logits) => tf.losses.softmaxCrossEntropy(yTrue, logits.div(T));
  const inputDim = x.shape[1], classes = y.shape[1];

  async function train(model, labels, name) {
    model.compile({optimizer: tf.train.adam(0.001), loss});
    await model.fit(x, labels, {epochs, batchSize, shuffle: true, verbose: 0,
      callbacks: {onEpochEnd: (e, logs) => onEpoch && onEpoch(name, e + 1, logs.loss)}});
  }

  const teacher = buildDense({inputDim, hidden, classes, softmax: false});
  await train(teacher, y, 'teacher');
  const soft = tf.tidy(() => tf.softmax(teacher.predict(x).div(T)));

  const student = buildDense({inputDim, hidden, classes, softmax: false});
  await train(student, soft, 'student');

  const deployed = buildDense({inputDim, hidden, classes, softmax: true});
  deployed.setWeights(student.getWeights());
  tf.dispose([teacher, student, soft]);
  return deployed;
}
