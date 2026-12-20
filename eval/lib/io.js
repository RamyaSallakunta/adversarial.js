// Node helpers: load/save tfjs models in the same format the browser demo uses, and read MNIST CSVs.
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import * as tf from '@tensorflow/tfjs';

/** Loads a tfjs LayersModel from a model.json + weights.bin pair on disk. */
export async function loadModelFile(jsonPath) {
  const json = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
  const {paths, weights} = json.weightsManifest[0];
  const bin = fs.readFileSync(path.join(path.dirname(jsonPath), paths[0]));
  const weightData = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
  return tf.loadLayersModel(tf.io.fromMemory({modelTopology: json.modelTopology, weightSpecs: weights, weightData}));
}

/** Saves a tfjs LayersModel as model.json + weights.bin (loadable with tf.loadLayersModel in the browser). */
export async function saveModelFile(model, jsonPath) {
  const binName = path.basename(jsonPath, '.json') + '.weights.bin';
  await model.save(tf.io.withSaveHandler(async artifacts => {
    fs.writeFileSync(jsonPath, JSON.stringify({
      modelTopology: artifacts.modelTopology,
      format: 'layers-model',
      generatedBy: artifacts.generatedBy,
      convertedBy: artifacts.convertedBy,
      weightsManifest: [{paths: ['./' + binName], weights: artifacts.weightSpecs}],
    }));
    fs.writeFileSync(path.join(path.dirname(jsonPath), binName), Buffer.from(artifacts.weightData));
    return {modelArtifactsInfo: {dateSaved: new Date(), modelTopologyType: 'JSON'}};
  }));
}

/** Reads the first `limit` rows of an MNIST CSV (header row, then label + 784 pixels) into tensors. */
export async function loadMnistCsv(csvPath, limit = Infinity) {
  const pixels = [], labels = [];
  const rl = readline.createInterface({input: fs.createReadStream(csvPath)});
  let first = true;
  for await (const line of rl) {
    if (first) { first = false; continue; }  // header
    if (labels.length >= limit) { break; }
    const cols = line.split(',');
    labels.push(Number(cols[0]));
    const row = new Float32Array(784);
    for (let i = 0; i < 784; i++) { row[i] = cols[i + 1] / 255; }
    pixels.push(row);
  }
  rl.close();
  const x = tf.tensor2d(pixels.flatMap(r => Array.from(r)), [labels.length, 784]);
  const y = tf.oneHot(tf.tensor1d(labels, 'int32'), 10).toFloat();
  return {x, y, labels};
}
