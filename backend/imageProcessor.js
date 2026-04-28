const faceapi = require('face-api.js');
const canvas = require('canvas');
const { PythonShell } = require('python-shell');
const path = require('path');

// ------------------------------
// 1. TensorFlow.js Setup (CPU backend)
// ------------------------------
require('@tensorflow/tfjs');

// ------------------------------
// 2. Face-API Initialization
// ------------------------------
const MODEL_URL = path.join(__dirname, 'models', 'face-api');
let isFaceApiReady = false;

async function initializeFaceApi() {
  if (isFaceApiReady) return;
  const { Canvas, Image, ImageData } = canvas;
  faceapi.env.monkeyPatch({ Canvas, Image, ImageData });
  console.log('[ImageProcessor] Loading face-api.js models...');
  await faceapi.nets.ssdMobilenetv1.loadFromDisk(MODEL_URL);
  await faceapi.nets.faceLandmark68Net.loadFromDisk(MODEL_URL);
  await faceapi.nets.ageGenderNet.loadFromDisk(MODEL_URL);
  console.log('[ImageProcessor] ✅ face-api.js initialized.');
  isFaceApiReady = true;
}

// ------------------------------
// 3. Face Detection & Features
// ------------------------------
async function extractFaceFeatures(imagePath) {
  await initializeFaceApi();
  const img = await canvas.loadImage(imagePath);
  const detection = await faceapi
    .detectSingleFace(img)
    .withFaceLandmarks()
    .withAgeAndGender();
  if (!detection) {
    throw new Error('No face detected in the image.');
  }
  return {
    age: Math.round(detection.age),
    gender: detection.gender === 'male' ? 2 : 1,
    faceBox: detection.detection.box,
    landmarks: detection.landmarks.positions
  };
}

// ------------------------------
// 4. Body Pose & Height/Weight (Python)
// ------------------------------
async function extractBodyFeatures(imagePath) {
  console.log('[ImageProcessor] Starting Python pose estimation...');
  return new Promise((resolve, reject) => {
    let options = {
      mode: 'text',
      pythonPath: 'python',   // Use 'python3' if needed on your system
      scriptPath: path.join(__dirname, 'python'),
      args: [imagePath]
    };

    const pyshell = new PythonShell('pose_estimator.py', options);
    let outputLines = [];

    pyshell.on('message', function (message) {
      console.log('[ImageProcessor] Python stdout:', message);
      outputLines.push(message);
    });

    pyshell.on('stderr', function (stderr) {
      console.error('[ImageProcessor] Python stderr:', stderr);
    });

    pyshell.end(function (err, code, signal) {
      if (err) {
        console.error('[ImageProcessor] Python process error:', err);
        reject(err);
        return;
      }
      
      console.log('[ImageProcessor] Python process exited with code:', code);
      
      if (outputLines.length === 0) {
        reject(new Error('Python script produced no output.'));
        return;
      }

      // The JSON output is typically the last line. If multiple lines, combine and try to parse.
      let jsonString = outputLines[outputLines.length - 1];
      
      // Sometimes JSON may be spread across multiple lines? Not expected, but handle gracefully.
      try {
        const bodyData = JSON.parse(jsonString);
        console.log('[ImageProcessor] Parsed body data:', bodyData);
        resolve(bodyData);
      } catch (parseError) {
        console.error('[ImageProcessor] Failed to parse JSON from line:', jsonString);
        // Fallback: try to find a line that looks like JSON
        for (const line of outputLines) {
          if (line.trim().startsWith('{')) {
            try {
              const bodyData = JSON.parse(line);
              console.log('[ImageProcessor] Parsed fallback JSON from line:', line);
              resolve(bodyData);
              return;
            } catch (e) {
              // continue
            }
          }
        }
        reject(new Error('Failed to parse Python output: ' + parseError.message));
      }
    });
  });
}

// ------------------------------
// 5. Main Orchestrator
// ------------------------------
async function processImage(imagePath) {
  console.log(`[ImageProcessor] Processing: ${imagePath}`);
  const [faceData, bodyData] = await Promise.all([
    extractFaceFeatures(imagePath),
    extractBodyFeatures(imagePath)
  ]);
  return {
    age: faceData.age,
    gender: faceData.gender,
    height: bodyData.height,
    weight: bodyData.weight
  };
}

module.exports = { processImage };