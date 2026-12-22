const $ = selector => document.querySelector(selector);
const box = $('textarea'), file = $('input'), result = $('#result');
let revision = 0, model, busy = false;
function statusText(message = '') {
  $('#status').textContent = message;
  $('#status').hidden = !message;
}
function update() {
  revision++;
  result.hidden = true;
  statusText();
  $('#count').textContent = box.value.length.toLocaleString('en-US') + ' / 5,000';
  $('#clear').hidden = !box.value;
  $('#clip').hidden = !!box.value;
}
function tab(image) {
  if (busy) return;
  update();
  $('#textTab').setAttribute('aria-pressed', !image);
  $('#imageTab').setAttribute('aria-pressed', image);
  $('#editor').hidden = $('#check').hidden = image;
  $('#upload').hidden = !image;
}
$('#textTab').onclick = () => tab(false);
$('#imageTab').onclick = () => tab(true);
$('#help').onclick = () => $('dialog').showModal();
$('#close').onclick = () => $('dialog').close();
box.oninput = update;
$('#clear').onclick = () => { box.value = ''; update(); box.focus(); };
$('#clip').onclick = async () => {
  const old = revision;
  try {
    const content = await navigator.clipboard.readText();
    if (old !== revision) return;
    if (!content) throw Error();
    if (content.length > 5000) return statusText('Please paste a shorter message, up to 5,000 characters.');
    box.value = content;
    update();
  } catch { statusText('Use Ctrl+V, ⌘V or your device’s Paste command in the message box.'); }
  box.focus();
};
$('#check').onclick = async () => {
  const message = box.value.trim(), old = revision;
  if (!message) { box.focus(); return statusText('Enter a message first.'); }
  statusText('Checking…');
  try {
    if (!model) {
      const response = await fetch('model.json');
      if (!response.ok) throw Error();
      model = await response.json();
    }
    if (old !== revision) return;
    const score = predict(message, model);
    const uncertain = score === null || Math.abs(score - .5) < .1;
    const spam = score >= .5;
    statusText();
    result.classList.toggle('warn', uncertain || spam);
    $('#result strong').textContent = uncertain ? 'Inconclusive' : spam ? 'Likely spam' : 'Likely not spam';
    $('#result p').textContent = uncertain ? 'Too little evidence to decide. Try the full English message.' :
      spam ? 'This resembles known spam. Avoid opening links or replying with personal details.' :
      'This resembles an ordinary message. Verify unexpected requests with the sender separately.';
    result.hidden = false;
    result.scrollIntoView({block:'nearest'});
  } catch { if (old === revision) statusText('Couldn’t load the model. Check your connection and try again.'); }
};
$('#browse').onclick = () => file.click();
file.onchange = () => { readImage(file.files[0]); file.value = ''; };
document.addEventListener('paste', event => {
  const picture = event.clipboardData.files[0];
  if (picture) { event.preventDefault(); readImage(picture); }
  else if (event.target === box && event.clipboardData.getData('text').length + box.value.length - (box.selectionEnd - box.selectionStart) > 5000) {
    event.preventDefault();
    statusText('Paste up to 5,000 characters at a time.');
  }
});
document.ondragover = event => {
  if (event.dataTransfer.types.includes('Files')) { event.preventDefault(); $('#browse').classList.add('over'); }
};
document.ondragleave = () => $('#browse').classList.remove('over');
document.ondrop = event => {
  event.preventDefault();
  $('#browse').classList.remove('over');
  readImage(event.dataTransfer.files[0]);
};
async function readImage(image) {
  if (!image || busy) return;
  if (!/^image\/(png|jpeg|webp)$/.test(image.type) || image.size > 10*1024*1024)
    return statusText('Choose a PNG, JPG or WebP image up to 10 MB.');
  if (box.value.trim() && !confirm('Replace your current text with the screenshot text?')) return;
  tab(true);
  busy = true;
  const controls = document.querySelectorAll('.tabs button,#browse');
  controls.forEach(b => b.disabled = true);
  statusText('Preparing the screenshot reader…');
  let worker, timer;
  try {
    const bitmap = await createImageBitmap(image);
    if (bitmap.width * bitmap.height > 16000000) {
      bitmap.close();
      return statusText('Please crop your image to the message and try again.');
    }
    bitmap.close();
    const base = new URL('.', location.href).href;
    const task = async () => {
      worker = await Tesseract.createWorker('eng', 1, {
        workerPath: base+'worker.min.js', corePath:base+'tesseract-core-lstm.wasm.js',
        langPath: base.slice(0,-1), workerBlobURL:false,
        logger: event => {
          if (event.status === 'recognizing text') statusText('Reading text… '+Math.round(event.progress*100)+'%');
        }
      });
      if (expired) { worker.terminate(); throw Error(); }
      await worker.setParameters({tessedit_pageseg_mode:'6'});
      return (await worker.recognize(image)).data.text.trim();
    };
    let expired = false;
    const content = await Promise.race([task(), new Promise((_,reject) => {
      timer = setTimeout(() => { expired = true; reject(Error()); }, 60000);
    })]);
    if (!content) return statusText('No text found. Try cropping around the message.');
    if (content.length > 5000) return statusText('Too much text. Crop to one message and try again.');
    box.value = content;
    busy = false;
    tab(false);
    statusText('Review the extracted text and correct any mistakes before checking.');
    box.focus();
  } catch { statusText('Couldn’t read that image. Try another screenshot or paste the text.'); }
  finally {
    clearTimeout(timer);
    worker?.terminate();
    busy = false;
    controls.forEach(b => b.disabled = false);
  }
}
