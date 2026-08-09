const STRATEGY_LABELS = {
  density: 'Attention per token',
  mass: 'Total attention',
};
const state = {
  result: null,
  samples: [],
  activeHead: 0,
  strategy: 'density',   // measured default, see tuning/REPORT.md
  topPercent: 20,
  order: 'paragraph_first',
  resumeMinWords: 30,
  jdMinWords: 40,
};
const $ = (id) => document.getElementById(id);

function setRuntime(text, type = '') {
  const el = $('runtime-status');
  el.querySelector('span:last-child').textContent = text;
  el.querySelector('.status-dot').className = `status-dot ${type}`;
}

function updateCount(textId, countId) {
  const n = $(textId).value.length;
  $(countId).textContent = `${n.toLocaleString()} chars`;
}

function wireInput(textId, countId, fileId, fileNameId) {
  $(textId).addEventListener('input', () => updateCount(textId, countId));
  $(fileId).addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (file) $(fileNameId).textContent = file.name;
  });
}

function fillSample(sample) {
  $('jd-text').value = sample.jd;
  $('resume-text').value = sample.resume;
  $('jd-file').value = '';
  $('resume-file').value = '';
  $('jd-file-name').textContent = 'or paste text above';
  $('resume-file-name').textContent = 'or paste text above';
  updateCount('jd-text', 'jd-count');
  updateCount('resume-text', 'resume-count');
  $('input-note').textContent = `${sample.label} fixture loaded · edit either document before evaluating.`;
}

function sampleOption(sample) {
  const label = sample.position ? `${sample.position} · ${sample.label}` : sample.label;
  return `<option value="${sample.id}">${escapeHtml(label)}</option>`;
}

function populateSamples(samples) {
  state.samples = samples;
  const fitSamples = samples.filter((sample) => sample.category === 'fit');
  const unfitSamples = samples.filter((sample) => sample.category === 'unfit');
  $('fit-sample-select').innerHTML = '<option value="">Choose fit case</option>' + fitSamples.map(sampleOption).join('');
  $('unfit-sample-select').innerHTML = '<option value="">Choose unfit case</option>' + unfitSamples.map(sampleOption).join('');
}

function selectSample(id, otherSelectId) {
  const sample = state.samples.find((item) => item.id === id);
  if (!sample) return;
  $(otherSelectId).value = '';
  fillSample(sample);
}

function segmentSummary(head, side) {
  const segments = head[side];
  const seen = segments.filter((segment) => segment.seen);
  const stats = head.stats?.[side];
  let text = `${segments.length.toLocaleString()} spans`;
  const cut = segments.length - seen.length;
  if (cut) text += ` · ${cut} past the token limit`;
  if (stats?.nonzero_tokens != null) text += ` · ${stats.nonzero_tokens} weighted tokens`;
  return text;
}

function renderScores() {
  const { heads, average, meta } = state.result;
  $('average-panel').classList.remove('empty-state');
  $('average-score').textContent = average.toFixed(2);
  $('average-fill').style.width = `${(average / 5) * 100}%`;
  $('average-caption').textContent = `${meta.token_count.resume.toLocaleString()} resume tokens · ${meta.token_count.jd.toLocaleString()} JD tokens considered after truncation.`;
  $('head-list').innerHTML = heads.map((head, index) => `
    <button class="score-row ${index === state.activeHead ? 'active' : ''}" data-head="${index}">
      <span class="score-name">${head.label}</span><span class="score-value">${head.score.toFixed(2)}</span>
      <span class="score-track"><span style="width:${(head.score / 5) * 100}%"></span></span>
    </button>`).join('');
  document.querySelectorAll('.score-row').forEach((button) => button.addEventListener('click', () => {
    state.activeHead = Number(button.dataset.head);
    $('head-select').value = String(state.activeHead);
    renderScores();
    renderSegments();
  }));
  $('runtime-note').innerHTML = `<span class="status-dot ready"></span><span>Inference ran on ${meta.gpu || meta.device} · ${meta.max_len.toLocaleString()} max tokens.</span>`;
  $('footer-meta').textContent = `Phase 5 checkpoint · seed 42 · ${meta.device}`;
}

function renderStream(id, segments, side) {
  const node = $(id);
  if (!segments.length) {
    node.className = 'token-stream';
    node.textContent = 'No text was available for this side.';
    return;
  }
  const strategy = state.strategy;
  const scores = segments.map((segment) => (segment.seen ? segment[strategy] : 0));
  const max = Math.max(...scores);
  // Rank only the spans the encoder actually saw. A truncated span scores 0 and
  // would otherwise pad out the top-k with spans the model never read.
  const ranked = segments
    .map((segment, index) => ({ index, score: scores[index], seen: segment.seen }))
    .filter((item) => item.seen && item.score > 0)
    .sort((a, b) => (b.score - a.score) || (a.index - b.index));
  // Percentage of the spans the encoder actually READ. Basing it on all spans
  // would make the slider mean different things on a truncated document, where
  // a third of the segments can never be ranked.
  const seenCount = segments.filter((segment) => segment.seen).length;
  const topK = Math.max(1, Math.ceil(seenCount * state.topPercent / 100));
  const topIndexes = new Set(ranked.slice(0, topK).map((item) => item.index));
  const rankOf = new Map(ranked.map((item, position) => [item.index, position + 1]));

  node.className = `token-stream ${side === 'resume' ? 'resume-stream' : ''}`;
  node.innerHTML = segments.map((segment, index) => {
    const weight = max > 0 ? scores[index] / max : 0;
    const top = topIndexes.has(index);
    const classes = ['segment', top ? 'is-top' : '', segment.seen ? '' : 'is-truncated']
      .filter(Boolean).join(' ');
    const alpha = top ? 0.12 + (weight * 0.4) : 0;
    const title = segment.seen
      ? [
        `#${rankOf.get(index) ?? '—'} by ${STRATEGY_LABELS[strategy].toLowerCase()}`,
        `total attention ${segment.mass.toFixed(4)}`,
        `per token ${segment.density.toFixed(5)}`,
        `${segment.words} words · ${segment.tokens} tokens`,
        segment.top_tokens.length ? `strongest: ${segment.top_tokens.join(', ')}` : '',
      ].filter(Boolean).join('\n')
      : 'Cut off by the model max-length truncation — never scored.';
    return `<span class="${classes}" style="--alpha:${alpha.toFixed(4)}" title="${escapeHtml(title)}">${escapeHtml(segment.text)}</span>`;
  }).join('');
}

function renderSegments() {
  if (!state.result) return;
  const head = state.result.heads[state.activeHead];
  $('head-select').value = String(state.activeHead);
  $('active-jd-title').textContent = head.label;
  $('active-resume-title').textContent = head.label;
  $('jd-token-total').textContent = segmentSummary(head, 'jd');
  $('resume-token-total').textContent = segmentSummary(head, 'resume');
  renderStream('jd-tokens', head.jd, 'jd');
  renderStream('resume-tokens', head.resume, 'resume');
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' }[char]));
}

async function evaluate(options = {}) {
  const preserveHead = Boolean(options.preserveHead);
  const keepScroll = Boolean(options.keepScroll);
  const previousHead = state.activeHead;
  const button = $('evaluate-button');
  const error = $('error-panel');
  error.hidden = true;
  if (!$('jd-text').value.trim() && !$('jd-file').files[0]) return showError('Add a job description as text or PDF.');
  if (!$('resume-text').value.trim() && !$('resume-file').files[0]) return showError('Add a resume as text or PDF.');
  const form = new FormData();
  form.append('jd_text', $('jd-text').value);
  form.append('resume_text', $('resume-text').value);
  form.append('resume_min_words', String(state.resumeMinWords));
  form.append('jd_min_words', String(state.jdMinWords));
  form.append('order', state.order);
  if ($('jd-file').files[0]) form.append('jd_file', $('jd-file').files[0]);
  if ($('resume-file').files[0]) form.append('resume_file', $('resume-file').files[0]);
  button.disabled = true;
  button.querySelector('span:first-child').textContent = 'Running forward pass';
  setRuntime('Running pooler attention', 'warn');
  try {
    const response = await fetch('/api/evaluate', { method: 'POST', body: form });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || 'Evaluation failed');
    state.result = body;
    state.activeHead = preserveHead ? Math.min(previousHead, body.heads.length - 1) : 0;
    $('head-select').innerHTML = body.heads.map((head, index) => `<option value="${index}">${head.label}</option>`).join('');
    $('explain-section').hidden = false;
    renderScores();
    renderSegments();
    if (!keepScroll) $('explain-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
    setRuntime(`GPU ready · ${body.meta.gpu || body.meta.device}`, 'ready');
  } catch (err) {
    showError(err.message);
    setRuntime('Runtime needs attention', 'warn');
  } finally {
    button.disabled = false;
    button.querySelector('span:first-child').textContent = 'Evaluate fit';
  }
}

function showError(message) {
  $('error-panel').textContent = message;
  $('error-panel').hidden = false;
}

// The word thresholds change the segmentation, which happens server side, so
// they need a round trip. Debounced so dragging the slider does not fire one
// forward pass per pixel.
function wireThreshold(inputId, outputId, key) {
  let timer = null;
  $(inputId).addEventListener('input', (event) => {
    state[key] = Number(event.target.value);
    $(outputId).textContent = String(state[key]);
    if (!state.result) return;
    clearTimeout(timer);
    timer = setTimeout(() => evaluate({ preserveHead: true, keepScroll: true }), 350);
  });
}

async function boot() {
  wireInput('jd-text', 'jd-count', 'jd-file', 'jd-file-name');
  wireInput('resume-text', 'resume-count', 'resume-file', 'resume-file-name');
  $('evaluate-button').addEventListener('click', evaluate);
  $('head-select').addEventListener('change', (event) => { state.activeHead = Number(event.target.value); renderScores(); renderSegments(); });
  // Ranking and top-% are pure client-side re-ranking of data already returned.
  $('strategy-select').addEventListener('change', (event) => { state.strategy = event.target.value; renderSegments(); });
  $('top-range').addEventListener('input', (event) => { state.topPercent = Number(event.target.value); $('top-output').textContent = `${state.topPercent}%`; renderSegments(); });
  wireThreshold('resume-words', 'resume-words-output', 'resumeMinWords');
  wireThreshold('jd-words', 'jd-words-output', 'jdMinWords');
  // Split order also changes segmentation, so it needs a round trip too.
  $('order-select').addEventListener('change', (event) => {
    state.order = event.target.value;
    if (state.result) evaluate({ preserveHead: true, keepScroll: true });
  });
  $('fit-sample-select').addEventListener('change', (event) => selectSample(event.target.value, 'unfit-sample-select'));
  $('unfit-sample-select').addEventListener('change', (event) => selectSample(event.target.value, 'fit-sample-select'));
  fetch('/api/samples')
    .then((response) => response.json())
    .then(populateSamples)
    .catch(() => { $('input-note').textContent = 'Sample templates are unavailable.'; });
  try {
    const health = await fetch('/api/health').then((response) => response.json());
    // The server owns the measured defaults; the UI mirrors whatever it reports.
    if (health.defaults) {
      state.resumeMinWords = health.defaults.resume_min_words;
      state.jdMinWords = health.defaults.jd_min_words;
      state.order = health.defaults.order;
      $('resume-words').value = String(state.resumeMinWords);
      $('jd-words').value = String(state.jdMinWords);
      $('resume-words-output').textContent = String(state.resumeMinWords);
      $('jd-words-output').textContent = String(state.jdMinWords);
      $('order-select').value = state.order;
    }
    if (health.cuda_available) setRuntime(`GPU available · ${health.gpu}`, 'ready');
    else setRuntime('CUDA unavailable', 'warn');
  } catch { setRuntime('API unavailable', 'warn'); }
}

boot();
