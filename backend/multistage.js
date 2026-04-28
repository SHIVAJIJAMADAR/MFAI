const Jimp = require('jimp')
const { fft } = require('fft-js')

// ---------- BASIC MATH ----------
const mean = arr => arr.reduce((a,b)=>a+b,0)/arr.length
const std = arr => {
  const m = mean(arr)
  return Math.sqrt(arr.reduce((s,x)=>s+(x-m)**2,0)/arr.length) || 1
}

// ---------- IMAGE FEATURES ----------
async function extractImageFeatures(path) {
  const img = await Jimp.read(path)
  img.resize(64,64).grayscale()

  const pixels = []
  img.scan(0,0,img.bitmap.width,img.bitmap.height,function(x,y,idx){
    pixels.push(this.bitmap.data[idx])
  })

  return [
    mean(pixels),
    std(pixels),
    Math.max(...pixels),
    Math.min(...pixels)
  ]
}

// ---------- AUDIO FFT FEATURES ----------
function extractAudioFeatures(signal) {
  const phasors = fft(signal)
  const mags = phasors.map(p => Math.sqrt(p[0]*p[0] + p[1]*p[1]))

  return [
    mean(mags),
    std(mags),
    Math.max(...mags),
    Math.min(...mags)
  ]
}

// ---------- TEXT FEATURES ----------
function extractTextFeatures(text) {
  text = (text || '').toLowerCase()
  const words = text.split(/\s+/)

  return [
    words.length,
    words.filter(w => w === 'smoker').length,
    words.filter(w => w === 'alcohol').length,
    words.filter(w => w === 'active').length,
    words.filter(w => w === 'inactive').length
  ]
}

// ---------- STANDARDIZE ----------
function standardize(X) {
  const means = X[0].map((_,j)=>mean(X.map(r=>r[j])))
  const stds  = X[0].map((_,j)=>std(X.map(r=>r[j])))

  return {
    Xs: X.map(r => r.map((v,j)=>(v-means[j])/stds[j])),
    means, stds
  }
}

// ---------- COVARIANCE ----------
function covarianceMatrix(X) {
  const n = X.length, d = X[0].length
  const C = Array.from({length:d},()=>Array(d).fill(0))

  for (let i=0;i<d;i++)
    for (let j=0;j<d;j++)
      for (let k=0;k<n;k++)
        C[i][j] += X[k][i]*X[k][j]/(n-1)

  return C
}

// ---------- POWER ITERATION PCA ----------
function powerIteration(C, k=2) {
  const d = C.length
  const vecs = []

  for (let c=0;c<k;c++) {
    let v = Array(d).fill(0).map(()=>Math.random())

    for (let t=0;t<50;t++) {
      let nv = Array(d).fill(0)

      for (let i=0;i<d;i++)
        for (let j=0;j<d;j++)
          nv[i]+=C[i][j]*v[j]

      const norm = Math.sqrt(nv.reduce((a,x)=>a+x*x,0)) || 1
      v = nv.map(x=>x/norm)
    }

    vecs.push(v)
  }

  return vecs
}

// ---------- APPLY PCA ----------
function applyPCA(X, k=2) {
  const { Xs } = standardize(X)
  const C = covarianceMatrix(Xs)
  const pcs = powerIteration(C, k)

  return Xs.map(row =>
    pcs.map(pc => pc.reduce((s,w,i)=>s+w*row[i],0))
  )
}

// ---------- MAIN PIPELINE ----------
async function processMultiModal({ imagePath, audioSignal, text }) {

  const imgF = imagePath ? await extractImageFeatures(imagePath) : [0,0,0,0]
  const audF = audioSignal ? extractAudioFeatures(audioSignal) : [0,0,0,0]
  const txtF = text ? extractTextFeatures(text) : [0,0,0,0,0]

  // Stage 1 PCA
  const imgP = applyPCA([imgF], 2)[0]
  const audP = applyPCA([audF], 2)[0]
  const txtP = applyPCA([txtF], 2)[0]

  // Fusion
  const fused = [...imgP, ...audP, ...txtP]

  // Final PCA
  const final = applyPCA([fused], 3)[0]

  return {
    imageFeatures: imgF,
    audioFeatures: audF,
    textFeatures: txtF,
    fusedVector: fused,
    reducedOutput: final
  }
}

module.exports = { processMultiModal }