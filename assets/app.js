'use strict';
const $ = (id) => document.getElementById(id);
let scan = null;
let result = null;
let previewUrl = null;
let images = {};
let reportDate = null;
let sampleLoading = false;
const MAX_BYTES = 4_000_000;

function showPage(id) {
  ['upload', 'processing', 'results'].forEach((name) => { $(name).hidden = name !== id; });
  const title = $(id + '-title');
  if (title) title.focus({ preventScroll: true });
  window.scrollTo({ top: 0 });
}
function showError(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}
function selectFile(file) {
  if (!file) return;
  if (file.size > MAX_BYTES) { showError('The file exceeds 4 MB. Choose a smaller scan.'); return; }
  if (!/\.(png|jpe?g|tiff?|bmp|dcm)$/i.test(file.name)) {
    showError('Choose a PNG, JPEG, TIFF, BMP, or uncompressed DICOM image.'); return;
  }
  showError('');
  scan = file;
  result = null;
  images = {};
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  $('dropzone').classList.add('has-file');
  $('selected').hidden = false;
  $('selected-name').textContent = file.name;
  $('selected-info').textContent = (file.size / 1_000_000).toFixed(2) + ' MB';
  $('choose-label').textContent = 'Choose another scan';
  $('analyse').disabled = false;
  $('upload-preview').hidden = true;
  $('preview-note').hidden = false;
  if (!/\.dcm$/i.test(file.name)) {
    previewUrl = URL.createObjectURL(file);
    const preview = $('upload-preview');
    preview.onload = () => { preview.hidden = false; $('preview-note').hidden = true; };
    preview.onerror = () => { preview.hidden = true; $('preview-note').hidden = false; };
    preview.src = previewUrl;
  }
}
$('choose-file').addEventListener('click', () => $('scan-file').click());
$('scan-file').addEventListener('change', (event) => selectFile(event.target.files[0]));
['dragenter', 'dragover'].forEach((name) => $('dropzone').addEventListener(name, (event) => {
  event.preventDefault(); $('dropzone').classList.add('dragging');
}));
['dragleave', 'drop'].forEach((name) => $('dropzone').addEventListener(name, (event) => {
  event.preventDefault(); $('dropzone').classList.remove('dragging');
}));
$('dropzone').addEventListener('drop', (event) => { if (!sampleLoading) selectFile(event.dataTransfer.files[0]); });

function loadImage(source) {
  if (!source) return Promise.resolve(null);
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('The result image could not be displayed. Please re-run the scan.'));
    image.src = source;
  });
}
function drawPanel(id, image, boxes) {
  const canvas = $(id);
  const ctx = canvas.getContext('2d');
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  if (!boxes) return;
  const sx = canvas.width / result.size.width;
  const sy = canvas.height / result.size.height;
  const fontSize = Math.max(12, canvas.width / 42);
  ctx.font = '600 ' + fontSize + 'px "Segoe UI", sans-serif';
  ctx.lineWidth = Math.max(2, canvas.width / 250);
  boxes.forEach((region) => {
    const [x0, y0, x1, y1] = region.box;
    ctx.strokeStyle = region.trace ? '#ffe07a' : '#79ebad';
    ctx.fillStyle = ctx.strokeStyle;
    ctx.setLineDash(region.trace ? [6, 5] : []);
    ctx.strokeRect(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy);
    const label = (region.trace ? 'Candidate ' : 'Region ') + (region.confidence * 100).toFixed(1) + '%';
    const x = Math.max(0, Math.min(x0 * sx, canvas.width - ctx.measureText(label).width - 12));
    const y = Math.max(fontSize + 8, y0 * sy);
    ctx.fillStyle = '#102127';
    ctx.fillRect(x, y - fontSize - 7, ctx.measureText(label).width + 12, fontSize + 7);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(label, x + 6, y - 5);
  });
  ctx.setLineDash([]);
}
function redraw() {
  if (!result || !images.original) return;
  const overlays = $('show-overlays').checked;
  const boxes = $('show-boxes').checked;
  drawPanel('original', images.original, false);
  drawPanel('segmentation', overlays ? images.segmentation : images.original, boxes ? result.boxes : null);
  drawPanel('heatmap', overlays && images.heatmap ? images.heatmap : images.original, boxes ? result.cam_boxes : null);
}
async function displayResult(data) {
  result = data;
  const loaded = await Promise.all([
    loadImage(data.images.original), loadImage(data.images.segmentation), loadImage(data.images.heatmap),
  ]);
  images = { original: loaded[0], segmentation: loaded[1], heatmap: loaded[2] };
  $('result-filename').textContent = scan.name;
  reportDate = new Date();
  $('report-date').textContent = 'Analysed ' + reportDate.toLocaleString();
  $('prediction').textContent = data.label;
  $('prediction').dataset.label = data.label;
  $('confidence').textContent = data.confidence === null ? '—' : (data.confidence * 100).toFixed(1) + '%';
  $('region-count').textContent = String(data.detections.length);
  $('elapsed').textContent = data.elapsed_seconds.toFixed(2) + ' s';
  const none = data.label === 'No Detection';
  $('summary-text').textContent = none
    ? 'No candidate mass exceeded the detection threshold. This does not establish the absence of disease. No classification was forced.'
    : 'The selected region was classified as ' + data.label.toLowerCase() + '. A malignant prediction takes priority when multiple regions are detected.';
  $('segmentation-note').textContent = none
    ? 'No segmentation was generated because no region was classified.'
    : data.segmentation_pixels > 0
      ? 'The red overlay is the predicted segmentation. Boxes show the larger crop regions.'
      : 'No pixels exceeded the segmentation threshold. Boxes show crop regions only.';
  $('heatmap-unavailable').hidden = data.cam_available;
  $('heatmap-unavailable').textContent = none
    ? 'No region was classified. There is no activation map.'
    : 'Grad-CAM++ was unavailable for this scan.';
  $('heatmap-note').textContent = data.cam_available
    ? 'Original-preprocessing malignant-class activation. It explains a separate input from the classification shown.'
    : 'No substitute heatmap is shown.';
  $('show-boxes').checked = true;
  $('show-overlays').checked = true;
  redraw();
  showPage('results');
}
async function analyse() {
  if (!scan) return;
  showError('');
  $('processing-file').textContent = scan.name;
  showPage('processing');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 295_000);
  try {
    const response = await fetch('/api/analyze', {
      method: 'POST', headers: { 'Content-Type': scan.type || 'application/octet-stream' },
      body: scan, signal: controller.signal, cache: 'no-store',
    });
    let data;
    try { data = await response.json(); }
    catch { throw new Error('The service could not return a result. Try again in a moment.'); }
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Analysis could not finish. Please try again.');
    await displayResult(data);
  } catch (error) {
    showPage('upload');
    showError(error.name === 'AbortError'
      ? 'Analysis timed out. Try again in a moment or choose a smaller scan.'
      : error instanceof TypeError ? 'The service could not be reached. Check your connection and try again.' : error.message);
  } finally {
    clearTimeout(timeout);
  }
}
$('analyse').addEventListener('click', analyse);
$('rerun').addEventListener('click', analyse);
['show-boxes', 'show-overlays'].forEach((id) => $(id).addEventListener('change', redraw));
$('new-scan').addEventListener('click', () => {
  scan = null; result = null; images = {};
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $('scan-file').value = '';
  $('upload-preview').removeAttribute('src');
  $('upload-preview').hidden = true;
  $('selected').hidden = true;
  $('dropzone').classList.remove('has-file');
  $('choose-label').textContent = 'Choose a scan';
  $('analyse').disabled = true;
  showError('');
  showPage('upload');
});
$('export').addEventListener('click', async () => {
  if (!result) return;
  const button = $('export');
  button.disabled = true;
  showError('');
  try {
    const payload = {
      file_name: scan.name.slice(0, 240), generated_at: reportDate.toISOString(),
      label: result.label, confidence: result.confidence,
      region_count: result.detections.length, elapsed_seconds: result.elapsed_seconds,
      cam_available: result.cam_available,
      original: $('original').toDataURL('image/jpeg', 0.85),
      segmentation: $('segmentation').toDataURL('image/jpeg', 0.85),
      heatmap: $('heatmap').toDataURL('image/jpeg', 0.85),
    };
    const response = await fetch('/api/report', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload), cache: 'no-store',
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || 'Report export failed. Try again.');
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url; link.download = 'breast-tumour-analysis.pdf';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  } catch (error) {
    showError(error.message || 'Report export failed. Try again.');
    $('error').scrollIntoView({ block: 'center' });
  } finally {
    button.disabled = false;
  }
});


document.querySelectorAll('[data-sample]').forEach((button) => {
  button.addEventListener('click', async () => {
    if (sampleLoading) return;
    sampleLoading = true;
    showError('');
    const sampleButtons = document.querySelectorAll('[data-sample]');
    sampleButtons.forEach((item) => { item.disabled = true; });
    $('choose-file').disabled = true;
    $('scan-file').disabled = true;
    $('analyse').disabled = true;
    $('sample-status').hidden = false;
    try {
      const response = await fetch(button.dataset.sample);
      if (!response.ok) throw new Error('The sample could not load. Try another sample or upload your own scan.');
      const blob = await response.blob();
      selectFile(new File([blob], button.dataset.filename, { type: 'image/png' }));
      await analyse();
    } catch (error) {
      showError(error.message || 'The sample could not load. Please try again.');
    } finally {
      sampleLoading = false;
      sampleButtons.forEach((item) => { item.disabled = false; });
      $('choose-file').disabled = false;
      $('scan-file').disabled = false;
      $('analyse').disabled = !scan;
      $('sample-status').hidden = true;
    }
  });
});
