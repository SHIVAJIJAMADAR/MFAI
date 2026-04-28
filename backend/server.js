const express = require('express');
const cors = require('cors');
const fs = require('fs');
const path = require('path');
const multer = require('multer');
const { processImage } = require('./imageProcessor');
const { processAudio } = require('./audioProcessor');     // NEW
const { processText } = require('./textProcessor');       // NEW

const app = express();
app.use(cors());
app.use(express.json({ limit: '50mb' }));

// ------------------------------
// EXISTING PCA & DATASET LOGIC
// ------------------------------
const MODALITY_SIZES = { Image: 4, Audio: 2, Text: 5 };
const TOTAL_FEATURES = 11;
const N_COMPONENTS = 5;

const FEATURE_META = {
  Image: [
    { name: 'Age (years)', min: 30, max: 65, step: 1 },
    { name: 'Gender', min: 1, max: 2, step: 1 },
    { name: 'Height (cm)', min: 140, max: 195, step: 1 },
    { name: 'Weight (kg)', min: 45, max: 120, step: 0.1 },
  ],
  Audio: [
    { name: 'Systolic BP', min: 80, max: 180, step: 1 },
    { name: 'Diastolic BP', min: 50, max: 120, step: 1 },
  ],
  Text: [
    { name: 'Cholesterol', min: 1, max: 3, step: 1 },
    { name: 'Glucose', min: 1, max: 3, step: 1 },
    { name: 'Smoker', min: 0, max: 1, step: 1 },
    { name: 'Alcohol', min: 0, max: 1, step: 1 },
    { name: 'Active', min: 0, max: 1, step: 1 },
  ]
};

function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length; }

function standardize(X) {
  const n = X.length, d = X[0].length;
  const means = [], stds = [];
  for (let j = 0; j < d; j++) {
    const col = X.map(r => r[j]);
    const m = mean(col);
    const s = Math.sqrt(col.reduce((a, v) => a + (v - m) ** 2, 0) / n) || 1;
    means.push(m); stds.push(s);
  }
  return { Xs: X.map(row => row.map((v, j) => (v - means[j]) / stds[j])), means, stds };
}

function standardizeOne(row, means, stds) {
  return row.map((v, j) => (v - means[j]) / stds[j]);
}

function covarianceMatrix(Xs) {
  const n = Xs.length, d = Xs[0].length;
  const cov = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let i = 0; i < d; i++)
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += Xs[k][i] * Xs[k][j];
      cov[i][j] = s / (n - 1);
    }
  return cov;
}

function powerIteration(C, nComp, iters = 100) {
  const d = C.length;
  const vecs = [];
  let Cm = C.map(r => [...r]);
  for (let c = 0; c < nComp; c++) {
    let v = Array.from({ length: d }, () => Math.random() - 0.5);
    for (let t = 0; t < iters; t++) {
      let nv = new Array(d).fill(0);
      for (let i = 0; i < d; i++)
        for (let j = 0; j < d; j++)
          nv[i] += Cm[i][j] * v[j];
      const norm = Math.sqrt(nv.reduce((a, x) => a + x * x, 0)) || 1;
      v = nv.map(x => x / norm);
    }
    vecs.push(v);
    for (let i = 0; i < d; i++)
      for (let j = 0; j < d; j++)
        Cm[i][j] -= v[i] * v[j] * (v.reduce((a, x, k) => a + x * Cm[k][j], 0));
  }
  return vecs;
}

function loadCardioDataset() {
  const csvPath = path.join(__dirname, 'cardio_train.csv');
  if (!fs.existsSync(csvPath)) return null;
  const lines = fs.readFileSync(csvPath, 'utf8').trim().split('\n');
  const headers = lines[0].split(';');
  const rows = lines.slice(1).map(line => {
    const vals = line.split(';');
    const obj = {};
    headers.forEach((h, i) => obj[h.trim()] = vals[i]?.trim());
    return obj;
  });
  const X = [];
  for (const row of rows) {
    const ageYears = parseFloat(row.age) / 365;
    const ap_hi = parseFloat(row.ap_hi);
    const ap_lo = parseFloat(row.ap_lo);
    if (ap_hi < 50 || ap_hi > 300) continue;
    if (ap_lo < 30 || ap_lo > 200) continue;
    X.push([
      parseFloat(ageYears.toFixed(1)), parseFloat(row.gender),
      parseFloat(row.height), parseFloat(row.weight),
      ap_hi, ap_lo,
      parseFloat(row.cholesterol), parseFloat(row.gluc),
      parseFloat(row.smoke), parseFloat(row.alco), parseFloat(row.active),
    ]);
  }
  return X;
}

let trainedModel = null, datasetInfo = null;

function loadModelFromDisk() {
  try {
    const p = path.join(__dirname, 'models', 'model.json');
    if (fs.existsSync(p)) {
      const saved = JSON.parse(fs.readFileSync(p, 'utf8'));
      trainedModel = saved.model;
      datasetInfo = saved.info;
      return true;
    }
  } catch (e) {}
  return false;
}
loadModelFromDisk();

app.get('/api/health', (req, res) => res.json({
  status: 'ok', modelLoaded: !!trainedModel,
  dataset: datasetInfo?.datasetName || 'not trained', samples: datasetInfo?.samples || 0
}));

app.get('/api/features', (req, res) => res.json({ featureMeta: FEATURE_META, modalitySizes: MODALITY_SIZES }));

app.post('/api/train', (req, res) => {
  try {
    let X = loadCardioDataset();
    let datasetName, samples;
    if (X && X.length > 0) {
      datasetName = 'Cardiovascular Disease (Kaggle)'; samples = X.length;
    } else {
      datasetName = 'Synthetic Fallback'; samples = 500;
      X = Array.from({ length: samples }, () => Array.from({ length: TOTAL_FEATURES }, () => Math.random()));
    }
    const { Xs, means, stds } = standardize(X);
    const cov = covarianceMatrix(Xs);
    const components = powerIteration(cov, N_COMPONENTS);
    trainedModel = { components, means, stds, N_COMPONENTS };
    datasetInfo = { datasetName, samples, features: TOTAL_FEATURES, components: N_COMPONENTS, modalitySizes: MODALITY_SIZES, featureMeta: FEATURE_META };
    const modelDir = path.join(__dirname, 'models');
    if (!fs.existsSync(modelDir)) fs.mkdirSync(modelDir, { recursive: true });
    fs.writeFileSync(path.join(modelDir, 'model.json'), JSON.stringify({ model: trainedModel, info: datasetInfo }));
    res.json({ status: 'trained', datasetName, samples, inputFeatures: TOTAL_FEATURES, outputComponents: N_COMPONENTS, modalitySizes: MODALITY_SIZES, featureMeta: FEATURE_META });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/predict', (req, res) => {
  try {
    if (!trainedModel) loadModelFromDisk();
    if (!trainedModel) return res.status(400).json({ error: 'Model not trained yet.' });
    const { imageData, audioData, textData } = req.body;
    const available = [], missing = [];
    if (imageData?.length > 0) available.push('Image'); else missing.push('Image');
    if (audioData?.length > 0) available.push('Audio'); else missing.push('Audio');
    if (textData?.length > 0) available.push('Text'); else missing.push('Text');
    if (!available.length) return res.status(400).json({ error: 'At least one modality required.' });
    const weight = 1.0 / available.length;
    const availableFeatures = available.reduce((s, m) => s + MODALITY_SIZES[m], 0);
    const missingFeatures = missing.reduce((s, m) => s + MODALITY_SIZES[m], 0);
    const compressionPct = Math.round((1 - N_COMPONENTS / availableFeatures) * 100);
    const pad = (arr, size) => {
      const a = [...(arr || [])].slice(0, size).map(Number);
      while (a.length < size) a.push(0);
      return a;
    };
    const imgPart = available.includes('Image') ? pad(imageData, 4).map(v => v * weight) : new Array(4).fill(0);
    const audPart = available.includes('Audio') ? pad(audioData, 2).map(v => v * weight) : new Array(2).fill(0);
    const txtPart = available.includes('Text') ? pad(textData, 5).map(v => v * weight) : new Array(5).fill(0);
    const fused = [...imgPart, ...audPart, ...txtPart];
    const scaled = standardizeOne(fused, trainedModel.means, trainedModel.stds);
    const reduced = trainedModel.components.map(pc => pc.reduce((sum, w, i) => sum + w * scaled[i], 0));
    const riskHint = reduced[0] > 0.5
      ? 'Above average — possible elevated cardiovascular markers'
      : reduced[0] < -0.5
        ? 'Below average — lower cardiovascular markers'
        : 'Near average cardiovascular profile';
    res.json({
      reducedFeatures: reduced.map(v => Math.round(v * 1e6) / 1e6),
      availableModalities: available, missingModalities: missing,
      adaptiveWeight: Math.round(weight * 10000) / 10000,
      inputDimension: availableFeatures, missingDimension: missingFeatures,
      totalDimension: TOTAL_FEATURES, outputDimension: N_COMPONENTS,
      compressionRatio: compressionPct + '%', compressionPct,
      modalitySizes: MODALITY_SIZES, featureMeta: FEATURE_META,
      datasetName: datasetInfo?.datasetName, riskHint
    });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ------------------------------
// MULTER CONFIGURATIONS
// ------------------------------
const imageUpload = multer({ dest: 'uploads/images/' });
const audioUpload = multer({ dest: 'uploads/audio/' });
const textUpload = multer({ dest: 'uploads/text/' });

// ------------------------------
// IMAGE UPLOAD ENDPOINT
// ------------------------------
app.post('/api/image/process', imageUpload.single('image'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No image file provided.' });
    }
    const imagePath = req.file.path;
    const features = await processImage(imagePath);
    fs.unlink(imagePath, (err) => { if (err) console.error('Error deleting temp file:', err); });
    res.json(features);
  } catch (error) {
    console.error('/api/image/process error:', error);
    if (req.file) fs.unlink(req.file.path, () => {});
    res.status(500).json({ error: error.message });
  }
});

// ------------------------------
// AUDIO UPLOAD ENDPOINT
// ------------------------------
app.post('/api/audio/process', audioUpload.single('audio'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No audio file provided.' });
    }
    const audioPath = req.file.path;
    const features = await processAudio(audioPath);
    fs.unlink(audioPath, (err) => { if (err) console.error('Error deleting temp file:', err); });
    res.json(features);
  } catch (error) {
    console.error('/api/audio/process error:', error);
    if (req.file) fs.unlink(req.file.path, () => {});
    res.status(500).json({ error: error.message });
  }
});

// ------------------------------
// TEXT PROCESSING ENDPOINT
// ------------------------------
app.post('/api/text/process', textUpload.single('text'), async (req, res) => {
  try {
    let textInput;
    if (req.file) {
      textInput = req.file.path;   // File path to be read by Python script
    } else if (req.body.text) {
      textInput = req.body.text;   // Direct text string
    } else {
      return res.status(400).json({ error: 'No text provided. Upload a .txt file or send raw text in "text" field.' });
    }
    const features = await processText(textInput);
    if (req.file) fs.unlink(req.file.path, () => {});
    res.json(features);
  } catch (error) {
    console.error('/api/text/process error:', error);
    if (req.file) fs.unlink(req.file.path, () => {});
    res.status(500).json({ error: error.message });
  }
});

const PORT = 5000;
app.listen(PORT, () => console.log(`Backend → http://localhost:${PORT}`));