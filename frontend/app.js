'use strict';

const apiUrl = new URL('/predict', location.protocol === 'file:' ? 'http://localhost' : location.origin);
apiUrl.port = '5000';

const detector = document.querySelector('.detector');
const dropZone = document.querySelector('#dropZone');
const input = document.querySelector('#fileInput');
const workspace = document.querySelector('#workspace');
const preview = document.querySelector('#previewImg');
const statusBadge = document.querySelector('#statusBadge');
const description = document.querySelector('#description');
const analyze = document.querySelector('#detectBtn');
const reset = document.querySelector('#resetBtn');
const scores = document.querySelector('#scores');
const errorMessage = document.querySelector('#error');
const entries = document.querySelector('#entries');
const historyDialog = document.querySelector('#history');
const menuButton = document.querySelector('#menuButton');
const navigation = document.querySelector('#navigation');

let selectedFile = null;
let activeRequest = null;
let selectionId = 0;

function showError(message = '') {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function clearSelection() {
  selectionId++;
  activeRequest?.abort();
  activeRequest = null;
  selectedFile = null;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.removeAttribute('src');
  workspace.hidden = true;
  dropZone.hidden = false;
  scores.hidden = true;
  analyze.hidden = false;
  analyze.disabled = false;
  analyze.textContent = 'Analyze image';
  reset.textContent = 'Remove';
  showError();
}

async function selectImage(file) {
  clearSelection();
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file?.type)) {
    showError('Choose a JPG, PNG or WebP image.');
    return;
  }

  const id = selectionId;
  preview.src = URL.createObjectURL(file);
  try {
    await preview.decode();
  } catch {
    if (id === selectionId) {
      clearSelection();
      showError('This image could not be opened. Try a different file.');
    }
    return;
  }
  if (id !== selectionId) return;
  selectedFile = file;
  document.querySelector('#previewName').textContent = file.name;
  document.querySelector('#fileDetails').textContent = preview.naturalWidth + ' × ' + preview.naturalHeight;
  statusBadge.textContent = 'Ready to analyze';
  description.textContent = 'Analyze this image to compare the two model scores.';
  dropZone.hidden = true;
  workspace.hidden = false;
  analyze.focus({ preventScroll: true });
  if (analyze.getBoundingClientRect().bottom > innerHeight) {
    analyze.scrollIntoView({ block: 'center' });
  }
}

dropZone.addEventListener('click', event => {
  if (!event.target.closest('#pasteButton')) input.click();
});
input.addEventListener('change', () => {
  const file = input.files[0];
  input.value = '';
  if (file) selectImage(file);
});
reset.addEventListener('click', () => {
  clearSelection();
  document.querySelector('#uploadButton').focus();
  if (dropZone.getBoundingClientRect().top < 70) detector.scrollIntoView({ block: 'start' });
});

document.addEventListener('dragover', event => {
  if (event.dataTransfer.types.includes('Files')) event.preventDefault();
});
detector.addEventListener('dragover', () => detector.classList.add('dragging'));
detector.addEventListener('dragleave', event => {
  if (!detector.contains(event.relatedTarget)) detector.classList.remove('dragging');
});
document.addEventListener('drop', event => {
  detector.classList.remove('dragging');
  const file = event.dataTransfer.files[0];
  if (!file) return;
  event.preventDefault();
  if (detector.contains(event.target) && !historyDialog.open) selectImage(file);
});

document.addEventListener('paste', event => {
  const file = event.clipboardData.files[0];
  if (!file || historyDialog.open) return;
  event.preventDefault();
  selectImage(file);
  detector.scrollIntoView({ block: 'nearest' });
});
document.querySelector('#pasteButton').addEventListener('click', async () => {
  const id = ++selectionId;
  let image;
  try {
    const items = await navigator.clipboard.read();
    for (const item of items) {
      const type = item.types.find(type => type.startsWith('image/'));
      if (type) {
        image = await item.getType(type);
        break;
      }
    }
  } catch {
    const shortcut = navigator.platform.includes('Mac') ? '⌘+V' : 'Ctrl+V';
    if (id === selectionId) showError('Clipboard access is unavailable. Use ' + shortcut + ' or upload an image.');
    return;
  }
  if (id !== selectionId) return;
  if (!image) {
    showError('Copy an image first, then paste it here.');
    return;
  }
  selectImage(new File([image], 'Pasted image', { type: image.type }));
});

for (const button of document.querySelectorAll('.examples button')) {
  button.addEventListener('click', async () => {
    clearSelection();
    const id = selectionId;
    const url = new URL(button.querySelector('img').src);
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (id === selectionId) {
        selectImage(new File([blob], url.pathname.split('/').pop(), { type: blob.type }));
      }
    } catch {
      if (id === selectionId) showError('Could not load this example. Try another image.');
    }
  });
}

function displayScores(ai, real) {
  const label = ai === real ? 'Equal scores' : ai > real ? 'Likely AI-generated' : 'Likely a real photo';
  statusBadge.textContent = label;
  description.textContent = 'These scores reflect the model’s estimate. It can make mistakes, even with a high score.';
  document.querySelector('#aiPct').textContent = ai + '%';
  document.querySelector('#realPct').textContent = real + '%';
  document.querySelector('#aiBar').value = ai;
  document.querySelector('#realBar').value = real;
  scores.hidden = false;
  analyze.hidden = true;
  reset.textContent = 'Analyze another image';
  statusBadge.focus({ preventScroll: true });
  if (reset.getBoundingClientRect().bottom > innerHeight) {
    scores.scrollIntoView({ block: 'center' });
  }

  const row = document.createElement('li');
  const name = document.createElement('strong');
  name.textContent = selectedFile.name;
  const summary = document.createElement('span');
  summary.textContent = 'AI-generated ' + ai + '% · Real photo ' + real + '%';
  row.append(name, summary);
  entries.prepend(row);
}

analyze.addEventListener('click', async () => {
  if (!selectedFile || activeRequest) return;
  const request = new AbortController();
  activeRequest = request;
  const timeout = setTimeout(() => request.abort(), 30000);
  const body = new FormData();
  body.append('file', selectedFile);
  showError();
  analyze.disabled = true;
  analyze.textContent = 'Analyzing…';
  reset.textContent = 'Cancel';
  statusBadge.textContent = 'Analyzing image…';
  description.textContent = 'Comparing patterns in your image.';
  try {
    const response = await fetch(apiUrl, { method: 'POST', body, signal: request.signal });
    if (request !== activeRequest) return;
    if (!response.ok) {
      throw new Error(response.status === 413 ? 'This image is too large. Try a smaller file.' :
        'The server could not process this image. Retry or choose another file.');
    }
    const data = await response.json();
    if (request !== activeRequest) return;
    const ai = data.probabilities?.['AI Generated'];
    const real = data.probabilities?.Real;
    if (data.status !== 'success' || ![ai, real].every(score => Number.isFinite(score) && score >= 0 && score <= 100)
        || Math.abs(ai + real - 100) > 0.02) {
      throw new Error('The server returned invalid scores. Please try again.');
    }
    displayScores(ai, real);
  } catch (error) {
    if (request !== activeRequest) return;
    statusBadge.textContent = 'Analysis unavailable';
    description.textContent = error.message;
    if (error.name === 'AbortError') description.textContent = 'The request timed out. Please try again.';
    if (error instanceof TypeError) description.textContent = 'Couldn’t reach the detector. Check that the server is running and try again.';
    if (error instanceof SyntaxError) description.textContent = 'Unexpected server response. Please try again.';
    reset.textContent = 'Remove';
    analyze.textContent = 'Retry';
  } finally {
    clearTimeout(timeout);
    if (request === activeRequest) {
      activeRequest = null;
      analyze.disabled = false;
    }
  }
});

function updateHistory() {
  const empty = !entries.childElementCount;
  document.querySelector('#historyNote').textContent = empty
    ? 'Your completed analyses will appear here until you reload this tab.'
    : 'Filenames and scores are cleared when you reload this tab.';
  document.querySelector('#clearHistory').hidden = empty;
}
document.querySelector('#openHistory').addEventListener('click', () => {
  updateHistory();
  historyDialog.showModal();
});
document.querySelector('#closeHistory').addEventListener('click', () => historyDialog.close());
document.querySelector('#clearHistory').addEventListener('click', () => {
  entries.replaceChildren();
  updateHistory();
});

function toggleMenu(open) {
  navigation.classList.toggle('open', open);
  menuButton.setAttribute('aria-expanded', String(open));
}
menuButton.addEventListener('click', () => toggleMenu(!navigation.classList.contains('open')));
document.addEventListener('click', event => {
  if (!menuButton.contains(event.target)) toggleMenu(false);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && navigation.classList.contains('open')) {
    toggleMenu(false);
    menuButton.focus();
  }
});
document.querySelector('.privacy').addEventListener('click', () => {
  document.querySelector('#privacy').open = true;
});

const links = Array.from(navigation.querySelectorAll('a'));
function highlightSection() {
  const nearBottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  let active = links[0];
  for (const link of links) {
    if (nearBottom || document.querySelector(link.hash).getBoundingClientRect().top <= 110) active = link;
  }
  for (const link of links) {
    if (link === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll', highlightSection, { passive: true });
highlightSection();
