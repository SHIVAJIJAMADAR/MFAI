import { useState } from 'react'
import axios from 'axios'

const API  = 'http://localhost:5000/api'
const neon = { image: '#22D3EE', audio: '#F87171', text: '#4ADE80' }

// Cardiovascular modality config
const SIZES = { image: 4, audio: 2, text: 5 }

const FEATURE_NAMES = {
  image: ['Age (yrs)', 'Gender', 'Height (cm)', 'Weight (kg)'],
  audio: ['Systolic BP', 'Diastolic BP'],
  text:  ['Cholesterol', 'Glucose', 'Smoker', 'Alcohol', 'Active']
}

const FEATURE_DESC = {
  image: 'Physical body measurements — what doctor sees',
  audio: 'Blood pressure sensor readings — machine data',
  text:  'Lab results + lifestyle self-reported form'
}

// Realistic cardiovascular value ranges for auto-fill
const CARDIO_RANGES = {
  image: [[30, 65], [1, 2], [150, 185], [55, 100]],
  audio: [[90, 160], [60, 100]],
  text:  [[1, 3], [1, 3], [0, 1], [0, 1], [0, 1]]
}

const MODALITY_STORY = {
  image: '🏥 Doctor Visit',
  audio: '💊 BP Machine',
  text:  '📋 Lab Report'
}

export default function App() {
  const [trained,     setTrained]     = useState(false)
  const [training,    setTraining]    = useState(false)
  const [running,     setRunning]     = useState(false)
  const [result,      setResult]      = useState(null)
  const [error,       setError]       = useState('')
  const [trainInfo,   setTrainInfo]   = useState(null)
  
  // Upload loading states
  const [imageUploading, setImageUploading] = useState(false)
  const [audioUploading, setAudioUploading] = useState(false)
  const [textUploading,  setTextUploading]  = useState(false)

  const [modality,    setModality]    = useState({
    image: { enabled: true,  data: '' },
    audio: { enabled: true,  data: '' },
    text:  { enabled: true,  data: '' },
  })

  const activeFeatures = Object.entries(modality)
    .filter(([, v]) => v.enabled)
    .reduce((sum, [k]) => sum + SIZES[k], 0)

  const trainModel = async () => {
    setTraining(true); setError(''); setResult(null)
    try {
      const r = await axios.post(`${API}/train`)
      setTrained(true)
      setTrainInfo(r.data)
    } catch (e) {
      setError(e.response?.data?.error || e.message)
    }
    setTraining(false)
  }

  const autoValues = (key) =>
    CARDIO_RANGES[key].map(([mn, mx]) => {
      const featureIndex = CARDIO_RANGES[key].findIndex(([a,b]) => a===mn && b===mx)
      const featureName = FEATURE_NAMES[key][featureIndex]
      const isInt = ['Gender','Smoker','Alcohol','Active','Cholesterol','Glucose'].includes(featureName)
      const v = mn + Math.random() * (mx - mn)
      return isInt ? Math.round(v) : +v.toFixed(1)
    })

  const autoFill = (key) => {
    const vals = autoValues(key)
    setModality(m => ({ ...m, [key]: { ...m[key], data: vals.join(', '), enabled: true } }))
  }

  const fillAllModalities = () => {
    setModality(m => ({
      image: { ...m.image, data: autoValues('image').join(', '), enabled: true },
      audio: { ...m.audio, data: autoValues('audio').join(', '), enabled: true },
      text:  { ...m.text,  data: autoValues('text').join(', '),  enabled: true },
    }))
  }

  // ─── IMAGE UPLOAD ──────────────────────────────────────────
  const handleImageUpload = async (event) => {
    const file = event.target.files[0]
    if (!file) return

    const formData = new FormData()
    formData.append('image', file)

    setImageUploading(true)
    setError('')
    try {
      const response = await axios.post(`${API}/image/process`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      const { age, gender, height, weight } = response.data
      setModality(m => ({
        ...m,
        image: {
          ...m.image,
          data: `${age}, ${gender}, ${height}, ${weight}`,
          enabled: true
        }
      }))
    } catch (err) {
      setError('Image processing failed: ' + (err.response?.data?.error || err.message))
    } finally {
      setImageUploading(false)
      event.target.value = ''
    }
  }

  // ─── AUDIO UPLOAD ──────────────────────────────────────────
  const handleAudioUpload = async (event) => {
    const file = event.target.files[0]
    if (!file) return

    const formData = new FormData()
    formData.append('audio', file)

    setAudioUploading(true)
    setError('')
    try {
      const response = await axios.post(`${API}/audio/process`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      const { systolic, diastolic } = response.data
      setModality(m => ({
        ...m,
        audio: {
          ...m.audio,
          data: `${systolic}, ${diastolic}`,
          enabled: true
        }
      }))
    } catch (err) {
      setError('Audio processing failed: ' + (err.response?.data?.error || err.message))
    } finally {
      setAudioUploading(false)
      event.target.value = ''
    }
  }

  // ─── TEXT UPLOAD ───────────────────────────────────────────
  const handleTextUpload = async (event) => {
    const file = event.target.files[0]
    if (!file) return

    const formData = new FormData()
    formData.append('text', file)

    setTextUploading(true)
    setError('')
    try {
      const response = await axios.post(`${API}/text/process`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      const { cholesterol, glucose, smoker, alcohol, active } = response.data
      setModality(m => ({
        ...m,
        text: {
          ...m.text,
          data: `${cholesterol}, ${glucose}, ${smoker}, ${alcohol}, ${active}`,
          enabled: true
        }
      }))
    } catch (err) {
      setError('Text processing failed: ' + (err.response?.data?.error || err.message))
    } finally {
      setTextUploading(false)
      event.target.value = ''
    }
  }

  const runPrediction = async () => {
    if (!trained) { setError('Please train the model first!'); return }
    setRunning(true); setError(''); setResult(null)

    const parse = (str) => {
      try { return str.trim() ? str.split(',').map(Number).filter(n => !isNaN(n)) : [] }
      catch { return [] }
    }

    const payload = {
      imageData: modality.image.enabled ? (parse(modality.image.data).length ? parse(modality.image.data) : autoValues('image')) : null,
      audioData: modality.audio.enabled ? (parse(modality.audio.data).length ? parse(modality.audio.data) : autoValues('audio')) : null,
      textData:  modality.text.enabled  ? (parse(modality.text.data).length  ? parse(modality.text.data)  : autoValues('text'))  : null,
    }

    try {
      const r = await axios.post(`${API}/predict`, payload)
      setResult(r.data)
    } catch (e) {
      setError(e.response?.data?.error || e.message)
    }
    setRunning(false)
  }

  return (
    <div style={S.page}>
      <div style={S.gridBg} />

      {/* ── HEADER ── */}
      <header style={S.header}>
        <div style={S.researchBadge}>🫀 CARDIOVASCULAR DISEASE · MEDICAL DATASET</div>
        <h1 style={S.h1}>Adaptive Multi-Modal<br/>Dimensionality Reduction</h1>
        <p style={S.sub}>70,000 real patient records · 11 clinical features · 3 medical modalities</p>
        <div style={S.tagRow}>
          {['Node.js', 'PCA', 'React', '70K Patients', 'Missing Modality'].map(t => (
            <span key={t} style={S.tag}>{t}</span>
          ))}
        </div>
      </header>

      <main style={S.main}>

        {/* ── DATASET INFO STRIP ── */}
        <div style={S.infoStrip}>
          <div style={{ fontSize: 10, color: '#F87171', letterSpacing: 3, marginBottom: 10 }}>
            🫀 DATASET — CARDIOVASCULAR DISEASE (Kaggle)
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            {[
              { icon: '📦', label: 'Samples',   val: '70,000 patients' },
              { icon: '🔢', label: 'Features',  val: '11 clinical features' },
              { icon: '🖼️', label: 'Image (4f)', val: 'Age · Gender · Height · Weight' },
              { icon: '❤️', label: 'Audio (2f)', val: 'Systolic BP · Diastolic BP' },
              { icon: '📋', label: 'Text (5f)',  val: 'Cholesterol · Glucose · Lifestyle' },
              { icon: '🎯', label: 'Target',     val: 'Cardio Disease: Yes / No' },
            ].map(i => (
              <div key={i.label} style={S.infoChip}>
                <span style={{ marginRight: 4 }}>{i.icon}</span>
                <span style={{ color: '#475569' }}>{i.label}: </span>
                <span style={{ color: '#CBD5E1', marginLeft: 4 }}>{i.val}</span>
              </div>
            ))}
          </div>
        </div>

        {/* ── STEP 1: TRAIN ── */}
        <section style={S.card('#22D3EE')}>
          <div style={S.stepLabel('#22D3EE')}>STEP 1 — TRAIN MODEL</div>
          <h2 style={S.cardH}>Train on Cardiovascular Dataset</h2>
          <p style={S.cardP}>
            Loads <code style={{ color: '#22D3EE' }}>cardio_train.csv</code> from your
            <code style={{ color: '#22D3EE' }}> backend/</code> folder →
            cleans invalid BP values → splits 11 features into 3 modalities →
            runs adaptive PCA → saves <code style={{ color: '#22D3EE' }}>models/model.json</code>
          </p>

          {/* Training checklist */}
          <div style={S.checkList}>
            {[
              '70,000 patient records loaded',
              'Age converted from days → years',
              'Invalid BP values filtered out',
              'Features split: Body(4) + BP(2) + Lab(5)',
              'PCA trained → 5 principal components',
              'Model saved to models/model.json',
            ].map((item, i) => (
              <div key={i} style={S.checkItem(trained)}>
                <span style={{ color: trained ? '#4ADE80' : '#334155', marginRight: 8 }}>
                  {trained ? '✅' : '○'}
                </span>
                {item}
              </div>
            ))}
          </div>

          {error && !trained && <div style={S.errorBox}>❌ {error}</div>}

          <button onClick={trainModel} disabled={training} style={S.primaryBtn('#22D3EE', training)}>
            {training ? '⏳ Loading 70K records & training PCA...' : trained ? '✅ Trained! Click to Retrain' : '🚀 Train on Cardiovascular Data'}
          </button>

          {trained && trainInfo && (
            <div style={S.successBox}>
              ✅ <strong>{trainInfo.datasetName}</strong> —
              {' '}{trainInfo.samples?.toLocaleString()} samples →
              {' '}{trainInfo.inputFeatures} features →
              {' '}{trainInfo.outputComponents} components saved
            </div>
          )}
        </section>

        {/* ── STEP 2: CONFIGURE ── */}
        <section style={S.card('#A78BFA')}>
          <div style={S.stepLabel('#A78BFA')}>STEP 2 — CONFIGURE PATIENT DATA</div>
          <h2 style={S.cardH}>Select Modalities</h2>
          <p style={S.cardP}>
            Simulate a real hospital scenario — turn OFF a modality to show what happens
            when that medical data is <strong>unavailable</strong>.
            <span style={{ color: '#A78BFA', marginLeft: 8 }}>
              Active: <strong>{activeFeatures} / 11</strong> features
            </span>
          </p>

          <button onClick={fillAllModalities} style={S.fillAllBtn}>
            ⚡ Auto-Fill All Modalities with Realistic Patient Data
          </button>

          <div style={S.modalGrid}>
            {['image', 'audio', 'text'].map(key => {
              const val = modality[key]
              const c   = neon[key]
              const uploading = key === 'image' ? imageUploading :
                                key === 'audio' ? audioUploading :
                                textUploading
              return (
                <div key={key} style={S.modalCard(val.enabled, c)}>

                  {/* Card Header */}
                  <div style={S.modalHeader}>
                    <div>
                      <div style={S.modalTitle(c)}>
                        {key === 'image' ? '🖼️' : key === 'audio' ? '❤️' : '📋'}
                        {' '}{key.toUpperCase()} MODALITY
                      </div>
                      <div style={S.modalStory}>{MODALITY_STORY[key]}</div>
                      <div style={S.modalDesc}>{FEATURE_DESC[key]}</div>
                      <div style={S.featureCount(c)}>{SIZES[key]} features</div>
                    </div>
                    {/* Toggle */}
                    <div>
                      <div style={S.toggleLabel(val.enabled, c)}>
                        {val.enabled ? 'AVAILABLE' : 'MISSING'}
                      </div>
                      <div onClick={() => setModality(m => ({ ...m, [key]: { ...m[key], enabled: !m[key].enabled } }))}
                        style={S.toggleTrack(val.enabled, c)}>
                        <div style={S.toggleThumb(val.enabled)} />
                      </div>
                    </div>
                  </div>

                  {/* Feature Name Tags */}
                  <div style={S.featureTags}>
                    {FEATURE_NAMES[key].map((n, i) => (
                      <span key={i} style={S.featureTag(c, val.enabled)}>{n}</span>
                    ))}
                  </div>

                  {val.enabled ? (
                    <>
                      {/* Upload UI for each modality */}
                      <div style={{ marginBottom: 10 }}>
                        <label style={{ 
                          fontSize: 11, 
                          color: c, 
                          cursor: 'pointer', 
                          border: `1px dashed ${c}`, 
                          padding: '8px', 
                          borderRadius: 6, 
                          display: 'inline-block',
                          width: '100%',
                          textAlign: 'center',
                          background: `${c}10`
                        }}>
                          {key === 'image' && '📸 Upload Full-Body Photo'}
                          {key === 'audio' && '🎤 Upload Heart Sound (WAV)'}
                          {key === 'text'  && '📄 Upload Lab Report (.txt)'}
                          <input 
                            type="file" 
                            accept={key === 'image' ? 'image/*' : key === 'audio' ? 'audio/*' : '.txt,text/plain'}
                            onChange={key === 'image' ? handleImageUpload : key === 'audio' ? handleAudioUpload : handleTextUpload}
                            style={{ display: 'none' }} 
                            disabled={uploading} 
                          />
                        </label>
                        {uploading && (
                          <div style={{ fontSize: 11, color: c, marginTop: 4, textAlign: 'center' }}>
                            ⏳ Analyzing {key}...
                          </div>
                        )}
                      </div>
                      <textarea
                        placeholder={`Enter ${SIZES[key]} values separated by commas\ne.g. ${CARDIO_RANGES[key].map(([mn, mx]) => Math.round((mn + mx) / 2)).join(', ')}`}
                        value={val.data}
                        onChange={e => setModality(m => ({ ...m, [key]: { ...m[key], data: e.target.value } }))}
                        style={S.textarea(c)}
                        rows={2}
                      />
                      <button onClick={() => autoFill(key)} style={S.autoFillBtn(c)}>
                        ⚡ Auto-Fill Realistic Values
                      </button>
                    </>
                  ) : (
                    <div style={S.missingBox}>
                      <div style={{ fontSize: 13, color: '#F59E0B', marginBottom: 6 }}>
                        ⚠️ This modality is MISSING
                      </div>
                      <div style={{ fontSize: 11, color: '#64748B', lineHeight: 1.6 }}>
                        Real scenario: <em>{
                          key === 'image' ? 'Patient record incomplete — no physical measurements'
                          : key === 'audio' ? 'BP machine unavailable or malfunction'
                          : 'Lab report not yet received'
                        }</em>
                        <br/>
                        System will: zero-pad {SIZES[key]} features + redistribute weight to available modalities
                      </div>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </section>

        {/* ── STEP 3: RUN ── */}
        <section style={S.card('#4ADE80')}>
          <div style={S.stepLabel('#4ADE80')}>STEP 3 — RUN ADAPTIVE PCA</div>
          <h2 style={S.cardH}>Dimensionality Reduction</h2>
          <p style={S.cardP}>
            Sends <strong style={{ color: '#4ADE80' }}>{activeFeatures} active clinical features</strong> to
            backend → adaptive weighting → PCA compression → 5 principal components output.
          </p>
          {error && <div style={S.errorBox}>❌ {error}</div>}
          <button onClick={runPrediction} disabled={running || !trained} style={S.primaryBtn('#4ADE80', running || !trained)}>
            {running
              ? '⏳ Processing patient data...'
              : !trained
                ? '⚠️ Train model first'
                : `▶ Run Adaptive PCA  (${activeFeatures} features → 5 components)`}
          </button>
        </section>

        {/* ── RESULTS ── */}
        {result && (
          <section style={S.card('#F97316')}>
            <div style={S.stepLabel('#F97316')}>RESULTS — DIMENSIONALITY REDUCTION OUTPUT</div>
            <h2 style={S.cardH}>Compressed Patient Profile</h2>

            {/* Dataset badge */}
            <div style={S.datasetBadge}>
              🫀 Dataset: <strong>{result.datasetName}</strong> &nbsp;·&nbsp;
              Input: <strong>{result.inputDimension} features</strong> &nbsp;·&nbsp;
              Output: <strong>{result.outputDimension} components</strong>
            </div>

            {/* 4 stat boxes */}
            <div style={S.statsRow}>
              {[
                { label: 'Input Dims',   val: result.inputDimension,  sub: `of ${result.totalDimension} total`, color: '#22D3EE' },
                { label: 'Output Dims',  val: result.outputDimension, sub: 'principal components',              color: '#4ADE80' },
                { label: 'Compression',  val: result.compressionRatio,sub: `saved ${result.compressionPct}% space`, color: '#FBBF24' },
                { label: 'Adaptive Wt', val: result.adaptiveWeight,  sub: `per modality ×${result.availableModalities.length}`, color: '#A78BFA' },
              ].map(s => (
                <div key={s.label} style={S.statBox(s.color)}>
                  <div style={{ fontSize: 24, fontWeight: 700, color: s.color }}>{s.val}</div>
                  <div style={{ fontSize: 10, color: '#64748B', marginTop: 3 }}>{s.label}</div>
                  <div style={{ fontSize: 9,  color: '#334155', marginTop: 2 }}>{s.sub}</div>
                </div>
              ))}
            </div>

            {/* Feature flow diagram */}
            <div style={S.flowDiagram}>
              <div style={{ fontSize: 11, color: '#64748B', marginBottom: 10 }}>Clinical Feature Flow:</div>
              <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                {['image', 'audio', 'text'].map((k, i) => {
                  const on = result.availableModalities.map(m => m.toLowerCase()).includes(k)
                  return (
                    <div key={k} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <div style={S.flowChip(neon[k], on)}>
                        <div style={{ fontWeight: 700, fontSize: 11 }}>
                          {k === 'image' ? '🖼️' : k === 'audio' ? '❤️' : '📋'} {k.toUpperCase()}
                        </div>
                        <div style={{ fontSize: 9, marginTop: 2 }}>
                          {FEATURE_NAMES[k].join(' · ')}
                        </div>
                        <div style={{ fontSize: 10, fontWeight: 700, marginTop: 4 }}>
                          {SIZES[k]}f {on ? '✅' : '⚠️ missing→zeros'}
                        </div>
                      </div>
                      {i < 2 && <span style={{ color: '#334155', fontSize: 18 }}>+</span>}
                    </div>
                  )
                })}
                <span style={{ color: '#334155', fontSize: 18 }}>=</span>
                <div style={S.flowChip('#22D3EE', true)}>
                  <div style={{ fontWeight: 700, fontSize: 11 }}>FUSED</div>
                  <div style={{ fontSize: 9, marginTop: 2 }}>{result.inputDimension} active features</div>
                  {result.missingDimension > 0 && (
                    <div style={{ fontSize: 9, color: '#F87171' }}>+{result.missingDimension} zeroed</div>
                  )}
                </div>
                <span style={{ color: '#334155', fontSize: 18 }}>→</span>
                <div style={S.flowChip('#4ADE80', true)}>
                  <div style={{ fontWeight: 700, fontSize: 11 }}>PCA OUTPUT</div>
                  <div style={{ fontSize: 9, marginTop: 2 }}>{result.outputDimension} components</div>
                  <div style={{ fontSize: 9, color: '#4ADE80' }}>{result.compressionRatio} compressed</div>
                </div>
              </div>
            </div>

            {/* Available / Missing */}
            <div style={S.modalityRow}>
              <div>
                <div style={{ fontSize: 11, color: '#4ADE80', marginBottom: 8, letterSpacing: 2 }}>✅ AVAILABLE MODALITIES</div>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  {result.availableModalities.map(m => (
                    <div key={m} style={S.availTag(neon[m.toLowerCase()])}>
                      <div style={{ fontWeight: 700 }}>{m}</div>
                      <div style={{ fontSize: 9 }}>{SIZES[m.toLowerCase()]} features · wt={result.adaptiveWeight}</div>
                      <div style={{ fontSize: 9, marginTop: 2 }}>{FEATURE_NAMES[m.toLowerCase()].join(', ')}</div>
                    </div>
                  ))}
                </div>
              </div>
              {result.missingModalities.length > 0 && (
                <div>
                  <div style={{ fontSize: 11, color: '#F87171', marginBottom: 8, letterSpacing: 2 }}>⚠️ MISSING — HANDLED BY SYSTEM</div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    {result.missingModalities.map(m => (
                      <div key={m} style={S.missingTag}>
                        <div style={{ fontWeight: 700, color: '#F87171' }}>{m}</div>
                        <div style={{ fontSize: 9, color: '#64748B' }}>{SIZES[m.toLowerCase()]} features → zero-padded</div>
                        <div style={{ fontSize: 9, color: '#64748B', marginTop: 2 }}>{FEATURE_NAMES[m.toLowerCase()].join(', ')}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* PC Components */}
            <div style={{ marginTop: 24 }}>
              <div style={{ fontSize: 12, color: '#64748B', marginBottom: 12 }}>
                {result.outputDimension} Principal Components — compressed cardiovascular profile:
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: `repeat(${result.outputDimension}, 1fr)`, gap: 10 }}>
                {result.reducedFeatures.map((v, i) => (
                  <div key={i} style={S.pcCell}>
                    <div style={{ fontSize: 10, color: '#475569', marginBottom: 4 }}>PC{i + 1}</div>
                    <div style={{ fontSize: 16, fontWeight: 700, color: i === 0 ? '#F97316' : '#E2E8F0' }}>
                      {v.toFixed(4)}
                    </div>
                    <div style={S.pcBar(Math.abs(v), i)} />
                    <div style={{ fontSize: 8, color: '#334155', marginTop: 4 }}>
                      {i === 0 ? 'most important' : i === result.outputDimension - 1 ? 'least important' : ''}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Risk hint */}
            <div style={S.riskBox}>
              <div style={{ fontSize: 11, color: '#F97316', marginBottom: 4, letterSpacing: 2 }}>
                🔍 PC1 CARDIOVASCULAR PATTERN ANALYSIS
              </div>
              <div style={{ fontSize: 13, color: '#E2E8F0' }}>{result.riskHint}</div>
              <div style={{ fontSize: 10, color: '#475569', marginTop: 6 }}>
                Based on PC1 = {result.reducedFeatures[0]?.toFixed(4)} — dominant pattern from {result.inputDimension} active clinical features
              </div>
            </div>

          </section>
        )}

      </main>

      <footer style={S.footer}>
        🫀 Dataset: <span style={{ color: '#F87171' }}>Cardiovascular Disease · 70K patients</span>
        &nbsp;|&nbsp; Active: <span style={{ color: '#FBBF24' }}>{activeFeatures}/11 features</span>
        &nbsp;|&nbsp; Backend: <span style={{ color: '#4ADE80' }}>localhost:5000</span>
      </footer>
    </div>
  )
}

/* ── STYLES (unchanged from original) ─────────────────────────────── */
const S = {
  page:       { fontFamily: "'Courier New', monospace", background: '#070B15', minHeight: '100vh', color: '#E2E8F0', overflowX: 'hidden', position: 'relative' },
  gridBg:     { position: 'fixed', inset: 0, pointerEvents: 'none', backgroundImage: 'linear-gradient(rgba(248,113,113,0.025) 1px,transparent 1px),linear-gradient(90deg,rgba(248,113,113,0.025) 1px,transparent 1px)', backgroundSize: '44px 44px' },
  header:     { textAlign: 'center', padding: '52px 20px 36px', background: 'linear-gradient(180deg,#0D1520 0%,transparent 100%)', position: 'relative', zIndex: 1 },
  researchBadge: { display: 'inline-block', fontSize: 10, letterSpacing: 3, color: '#F87171', border: '1px solid #F8717144', padding: '4px 16px', borderRadius: 20, marginBottom: 18 },
  h1:         { fontSize: 'clamp(22px,4vw,40px)', fontWeight: 700, margin: '0 0 10px', fontFamily: 'Georgia,serif', lineHeight: 1.2, background: 'linear-gradient(135deg,#E2E8F0,#94A3B8)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' },
  sub:        { fontSize: 13, color: '#64748B', margin: '0 0 18px' },
  tagRow:     { display: 'flex', gap: 8, justifyContent: 'center', flexWrap: 'wrap' },
  tag:        { fontSize: 10, padding: '3px 12px', borderRadius: 20, background: '#0D1525', border: '1px solid #1E3A5F', color: '#64748B' },
  main:       { maxWidth: 880, margin: '0 auto', padding: '0 20px 60px', position: 'relative', zIndex: 1, display: 'flex', flexDirection: 'column', gap: 20 },
  infoStrip:  { padding: '16px 20px', background: '#0A1020', border: '1px solid #F8717130', borderRadius: 10 },
  infoChip:   { fontSize: 11, padding: '5px 10px', background: '#060D18', borderRadius: 6, border: '1px solid #1E3A5F', display: 'flex', alignItems: 'center' },
  card:       (a) => ({ background: 'linear-gradient(135deg,#0A1525,#080F1C)', border: `1px solid ${a}35`, borderRadius: 14, padding: '24px', boxShadow: `0 0 40px ${a}07` }),
  stepLabel:  (c) => ({ display: 'inline-block', fontSize: 9, letterSpacing: 4, color: c, border: `1px solid ${c}50`, padding: '3px 12px', borderRadius: 20, marginBottom: 10 }),
  cardH:      { fontSize: 18, fontFamily: 'Georgia,serif', margin: '0 0 8px', fontWeight: 700 },
  cardP:      { fontSize: 13, color: '#64748B', margin: '0 0 16px', lineHeight: 1.7 },
  checkList:  { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 16 },
  checkItem:  (done) => ({ fontSize: 11, color: done ? '#4ADE80' : '#334155', padding: '5px 8px', background: done ? '#052e1630' : '#060D18', borderRadius: 5, border: `1px solid ${done ? '#16653430' : '#1E3A5F'}` }),
  primaryBtn: (c, d) => ({ padding: '12px 28px', background: d ? '#0A1020' : `${c}18`, border: `1px solid ${d ? '#1E3A5F' : c}`, borderRadius: 8, color: d ? '#334155' : c, fontSize: 13, cursor: d ? 'not-allowed' : 'pointer', fontFamily: 'inherit', letterSpacing: 1 }),
  successBox: { marginTop: 12, padding: '10px 14px', background: '#052e16', border: '1px solid #166534', borderRadius: 8, fontSize: 12, color: '#4ADE80' },
  errorBox:   { marginBottom: 12, padding: '10px 14px', background: '#2d0a0a', border: '1px solid #7f1d1d', borderRadius: 8, fontSize: 12, color: '#F87171' },
  fillAllBtn: { marginBottom: 16, fontSize: 11, padding: '8px 16px', background: '#A78BFA18', border: '1px solid #A78BFA50', borderRadius: 8, color: '#A78BFA', cursor: 'pointer', fontFamily: 'inherit' },
  modalGrid:  { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px,1fr))', gap: 14 },
  modalCard:  (on, c) => ({ padding: 16, borderRadius: 10, background: on ? `${c}08` : '#060D18', border: `1px solid ${on ? c + '50' : '#1E3A5F'}`, transition: 'all 0.3s' }),
  modalHeader:{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 10 },
  modalTitle: (c) => ({ fontSize: 12, color: c, fontWeight: 700, letterSpacing: 1 }),
  modalStory: { fontSize: 10, color: '#475569', marginTop: 2 },
  modalDesc:  { fontSize: 10, color: '#334155', marginTop: 3, maxWidth: 160, lineHeight: 1.4 },
  featureCount:(c) => ({ display: 'inline-block', fontSize: 9, color: c, border: `1px solid ${c}40`, padding: '1px 6px', borderRadius: 10, marginTop: 4 }),
  toggleLabel:(on, c) => ({ fontSize: 9, color: on ? c : '#475569', textAlign: 'right', marginBottom: 4, letterSpacing: 1 }),
  toggleTrack:(on, c) => ({ width: 38, height: 21, borderRadius: 11, background: on ? c : '#1E3A5F', cursor: 'pointer', position: 'relative', transition: 'all 0.3s', flexShrink: 0 }),
  toggleThumb:(on)    => ({ position: 'absolute', top: 3, left: on ? 19 : 3, width: 15, height: 15, borderRadius: '50%', background: '#E2E8F0', transition: 'left 0.3s' }),
  featureTags:{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 8 },
  featureTag: (c, on) => ({ fontSize: 8, padding: '2px 6px', borderRadius: 4, background: on ? `${c}15` : '#0A1020', color: on ? c : '#334155', border: `1px solid ${on ? c + '30' : '#1E2A40'}` }),
  textarea:   (c) => ({ width: '100%', background: '#040810', border: `1px solid ${c}30`, borderRadius: 6, color: '#CBD5E1', fontSize: 11, padding: '8px', fontFamily: 'inherit', resize: 'vertical', boxSizing: 'border-box', outline: 'none', marginBottom: 4 }),
  autoFillBtn:(c) => ({ fontSize: 10, padding: '4px 10px', background: `${c}15`, border: `1px solid ${c}40`, borderRadius: 6, color: c, cursor: 'pointer', fontFamily: 'inherit' }),
  missingBox: { padding: '10px', background: '#1a0f0020', border: '1px solid #78350f40', borderRadius: 6 },
  datasetBadge:{ marginBottom: 16, padding: '8px 14px', background: '#0D2D0D', border: '1px solid #166534', borderRadius: 6, fontSize: 11, color: '#4ADE80' },
  statsRow:   { display: 'flex', gap: 12, marginBottom: 20, flexWrap: 'wrap' },
  statBox:    (c) => ({ flex: 1, minWidth: 80, padding: '14px', borderRadius: 8, textAlign: 'center', background: `${c}10`, border: `1px solid ${c}30` }),
  flowDiagram:{ marginBottom: 20, padding: '14px', background: '#060D18', borderRadius: 8, border: '1px solid #1E3A5F' },
  flowChip:   (c, on) => ({ padding: '8px 12px', borderRadius: 8, background: on ? `${c}15` : '#0A1020', border: `1px solid ${on ? c + '50' : '#1E3A5F'}`, opacity: on ? 1 : 0.5 }),
  modalityRow:{ display: 'flex', gap: 24, flexWrap: 'wrap', marginTop: 4 },
  availTag:   (c) => ({ padding: '10px 14px', background: `${c}12`, border: `1px solid ${c}40`, borderRadius: 8, color: c }),
  missingTag: { padding: '10px 14px', background: '#2d0a0a20', border: '1px solid #7f1d1d40', borderRadius: 8 },
  pcCell:     { padding: '12px 8px', background: '#060D18', borderRadius: 8, border: '1px solid #1E3A5F', textAlign: 'center' },
  pcBar:      (v, i) => ({ height: 3, borderRadius: 2, background: i === 0 ? '#F97316' : '#334155', width: `${Math.min(v * 60, 100)}%`, margin: '6px auto 0', transition: 'width 0.5s' }),
  riskBox:    { marginTop: 20, padding: '14px 16px', background: '#1a0e0020', border: '1px solid #F9731640', borderRadius: 8 },
  footer:     { textAlign: 'center', padding: '18px', fontSize: 11, color: '#334155', borderTop: '1px solid #0D1525', position: 'relative', zIndex: 1 },
}