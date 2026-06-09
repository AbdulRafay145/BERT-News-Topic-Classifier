/**
 * script.js
 * =========
 * Frontend logic for the BERT News Classifier dashboard.
 *
 * Features
 * --------
 * - Single-click prediction with confidence animation
 * - Probability bars for all 4 categories
 * - Prediction history (stored in memory + fetched from API)
 * - Example headlines chip bar
 * - Export history as JSON
 * - Model health check on load
 * - Keyboard shortcut: Ctrl/Cmd + Enter to predict
 */

'use strict';

/* ── State ─────────────────────────────────────────────────── */
const state = {
  predicting:  false,
  historyList: [],
};

/* ── DOM refs (resolved lazily to avoid null refs on early calls) */
const $ = id => document.getElementById(id);

/* ── Init ──────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  checkModelHealth();
  loadExamples();
  setupCharCounter();
  setupKeyboardShortcut();
  loadHistoryFromServer();
});

/* ── Health check ──────────────────────────────────────────── */
async function checkModelHealth() {
  const badge = $('modelBadge');
  try {
    const res  = await fetch('/health');
    const data = await res.json();
    if (data.model_available) {
      badge.className = 'badge badge-status model-ready';
      badge.innerHTML = '<span class="status-dot"></span> Model Ready';
    } else {
      badge.className = 'badge badge-status model-missing';
      badge.innerHTML = '<span class="status-dot"></span> Run train.py first';
    }
  } catch {
    badge.className = 'badge badge-status model-missing';
    badge.innerHTML = '<span class="status-dot"></span> Server offline';
  }
}

/* ── Example headlines ─────────────────────────────────────── */
async function loadExamples() {
  try {
    const res  = await fetch('/examples');
    const data = await res.json();
    renderExampleChips(data.examples || []);
  } catch {
    // fallback inline examples if API unavailable
    renderExampleChips([
      'Tesla unveils new electric car model with 500-mile range',
      'Olympic champion breaks world record in 100m sprint',
      'Federal Reserve raises interest rates by 0.5 percent',
      'NASA discovers water ice near the Moon\'s south pole',
    ]);
  }
}

function renderExampleChips(examples) {
  const container = $('exampleChips');
  if (!container) return;
  container.innerHTML = '';
  // Show max 5 chips to keep UI clean
  examples.slice(0, 5).forEach(text => {
    const chip = document.createElement('span');
    chip.className   = 'example-chip';
    chip.textContent = text.length > 45 ? text.slice(0, 43) + '…' : text;
    chip.title       = text;
    chip.onclick     = () => setInputText(text);
    container.appendChild(chip);
  });
}

function setInputText(text) {
  const ta = $('newsInput');
  ta.value = text;
  ta.dispatchEvent(new Event('input'));
  ta.focus();
}

/* ── Char counter ──────────────────────────────────────────── */
function setupCharCounter() {
  const ta      = $('newsInput');
  const counter = $('charCounter');
  if (!ta || !counter) return;
  ta.addEventListener('input', () => {
    const len = ta.value.length;
    counter.textContent = `${len} / 2048`;
    counter.style.color = len > 1800 ? '#fca5a5' : '';
  });
}

/* ── Keyboard shortcut ─────────────────────────────────────── */
function setupKeyboardShortcut() {
  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      predict();
    }
  });
}

/* ── Clear input ───────────────────────────────────────────── */
function clearInput() {
  $('newsInput').value = '';
  $('newsInput').dispatchEvent(new Event('input'));
  $('resultCard').classList.add('d-none');
  $('errorAlert').classList.add('d-none');
  $('newsInput').focus();
}

/* ── Main predict ──────────────────────────────────────────── */
async function predict() {
  if (state.predicting) return;

  const text = ($('newsInput').value || '').trim();
  if (!text) {
    showError('Please enter a news headline before classifying.');
    return;
  }

  setLoading(true);
  hideError();
  $('resultCard').classList.add('d-none');

  try {
    const res  = await fetch('/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ text }),
    });
    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.error || `Server error ${res.status}`);
    }

    renderResult(data);
    addToHistoryUI(data);
  } catch (err) {
    showError(err.message || 'Prediction failed. Is the Flask server running?');
  } finally {
    setLoading(false);
  }
}

/* ── Loading state ─────────────────────────────────────────── */
function setLoading(on) {
  state.predicting = on;
  const btn = $('predictBtn');
  const sk  = $('loadingSkeleton');

  if (on) {
    btn.disabled = true;
    btn.innerHTML = `
      <span class="spinner-border spinner-border-sm me-2" role="status"></span>
      Classifying…
    `;
    sk.classList.remove('d-none');
  } else {
    btn.disabled = false;
    btn.innerHTML = '<i class="bi bi-magic me-2"></i>Classify News';
    sk.classList.add('d-none');
  }
}

/* ── Render result ─────────────────────────────────────────── */
function renderResult(data) {
  // Primary info
  $('resultEmoji').textContent    = data.emoji    || '📰';
  $('resultCategory').textContent = data.category || '—';
  $('confidenceValue').textContent = (data.confidence || 0).toFixed(1) + '%';
  $('inferenceTime').textContent  = data.inference_time_ms || '—';

  // Confidence bar with delayed animation
  const bar = $('confidenceBar');
  bar.style.width = '0%';
  setTimeout(() => {
    bar.style.width = (data.confidence || 0) + '%';
  }, 60);

  // Probability bars
  renderProbBars(data.probabilities || {});

  // Show card
  $('resultCard').classList.remove('d-none');
  $('resultCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ── Probability bars ──────────────────────────────────────── */
const PROB_CLASS_MAP = {
  'Sci/Tech': 'SciTech',
  'World':    'World',
  'Sports':   'Sports',
  'Business': 'Business',
};

function renderProbBars(probs) {
  const container = $('probBars');
  container.innerHTML = '';

  // Sort by probability descending
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);

  entries.forEach(([label, pct]) => {
    const cssClass = PROB_CLASS_MAP[label] || label;
    const item = document.createElement('div');
    item.className = 'prob-item';
    item.innerHTML = `
      <div class="prob-label">${label}</div>
      <div class="prob-track">
        <div class="prob-fill ${cssClass}" style="width:0%" data-target="${pct}"></div>
      </div>
      <div class="prob-pct">${pct.toFixed(1)}%</div>
    `;
    container.appendChild(item);
  });

  // Animate fills
  setTimeout(() => {
    container.querySelectorAll('.prob-fill').forEach(el => {
      el.style.width = el.dataset.target + '%';
    });
  }, 80);
}

/* ── History ───────────────────────────────────────────────── */
async function loadHistoryFromServer() {
  try {
    const res  = await fetch('/history?limit=20');
    const data = await res.json();
    if (data.success && data.history.length) {
      data.history.forEach(item => addToHistoryUI(item, false));
    }
  } catch { /* server may not be running */ }
}

function addToHistoryUI(result, prepend = true) {
  const list  = $('historyList');
  const empty = list.querySelector('.history-empty');
  if (empty) empty.remove();

  const badgeClass = (PROB_CLASS_MAP[result.category] || result.category);
  const item = document.createElement('div');
  item.className = 'history-item';
  item.title     = result.text;
  item.innerHTML = `
    <div class="history-emoji">${result.emoji || '📰'}</div>
    <div class="history-text">
      <div class="history-headline">${escapeHtml(truncate(result.text, 60))}</div>
      <div class="history-meta">${result.confidence?.toFixed(1)}% confidence · ${result.inference_time_ms || '?'} ms</div>
    </div>
    <span class="history-badge badge-${badgeClass}">${result.category}</span>
  `;
  item.onclick = () => {
    $('newsInput').value = result.text;
    $('newsInput').dispatchEvent(new Event('input'));
    renderResult(result);
  };

  if (prepend) {
    list.insertBefore(item, list.firstChild);
  } else {
    list.appendChild(item);
  }

  // Update count
  const count = list.querySelectorAll('.history-item').length;
  $('historyCount').textContent = count;
}

async function clearHistory() {
  try {
    await fetch('/clear-history', { method: 'DELETE' });
  } catch { /* ignore */ }
  $('historyList').innerHTML = `
    <div class="history-empty">
      <i class="bi bi-inbox display-6 opacity-50"></i>
      <p class="mt-2 text-muted">No predictions yet. Try classifying a headline!</p>
    </div>
  `;
  $('historyCount').textContent = '0';
}

function exportHistory() {
  const items = [...$('historyList').querySelectorAll('.history-item')].map(el => ({
    text:     el.title,
    category: el.querySelector('.history-badge')?.textContent,
  }));
  if (!items.length) {
    alert('No history to export.');
    return;
  }
  const blob = new Blob([JSON.stringify(items, null, 2)], { type: 'application/json' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = `news_predictions_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

/* ── Error handling ────────────────────────────────────────── */
function showError(msg) {
  $('errorMsg').textContent = msg;
  $('errorAlert').classList.remove('d-none');
}

function hideError() {
  $('errorAlert').classList.add('d-none');
}

/* ── Utils ─────────────────────────────────────────────────── */
function truncate(str, len) {
  return str.length > len ? str.slice(0, len) + '…' : str;
}

function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
