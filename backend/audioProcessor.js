const { PythonShell } = require('python-shell');
const path = require('path');

async function processAudio(audioPath) {
  console.log('[AudioProcessor] Processing:', audioPath);
  return new Promise((resolve, reject) => {
    let options = {
      mode: 'text',
      pythonPath: 'python',
      scriptPath: path.join(__dirname, 'python'),
      args: [audioPath]
    };

    const pyshell = new PythonShell('audio_processor.py', options);
    let output = '';

    pyshell.on('message', (msg) => { output = msg; });
    pyshell.on('stderr', (stderr) => console.error('[AudioProcessor] Python stderr:', stderr));

    pyshell.end((err) => {
      if (err) return reject(err);
      try {
        const data = JSON.parse(output);
        resolve(data);
      } catch (e) {
        reject(new Error('Failed to parse audio output'));
      }
    });
  });
}

module.exports = { processAudio };