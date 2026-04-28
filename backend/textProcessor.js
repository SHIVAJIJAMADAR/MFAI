const { PythonShell } = require('python-shell');
const path = require('path');

async function processText(textInput) {
  console.log('[TextProcessor] Processing:', textInput);
  return new Promise((resolve, reject) => {
    let options = {
      mode: 'text',
      pythonPath: 'python',
      scriptPath: path.join(__dirname, 'python'),
      args: [textInput]
    };

    const pyshell = new PythonShell('text_processor.py', options);
    let output = '';

    pyshell.on('message', (msg) => { output = msg; });
    pyshell.on('stderr', (stderr) => console.error('[TextProcessor] Python stderr:', stderr));

    pyshell.end((err) => {
      if (err) return reject(err);
      try {
        const data = JSON.parse(output);
        resolve(data);
      } catch (e) {
        reject(new Error('Failed to parse text output'));
      }
    });
  });
}

module.exports = { processText };