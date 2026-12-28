// ui_html.h - built-in web UI served by `nyala serve` at GET /.
// One self-contained page (no external assets): chat with streaming, image
// generation/editing with async jobs, and system/plan/model status.
#pragma once

static const char kNyalaUiHtml[] = R"NYALA_UI(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nyala</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%231f6f5c'/%3E%3Cpath d='M8 23V9h4l8 10V9h4v14h-4L12 13v10z' fill='white'/%3E%3C/svg%3E">
<style>
:root{--bg:#f6f7f5;--card:#fff;--ink:#1c2320;--muted:#62706a;--line:#dfe4e1;--accent:#1f6f5c;--accent-ink:#fff;--soft:#edf4f1;--err:#b42318;--radius:12px}
@media (prefers-color-scheme:dark){:root{--bg:#121715;--card:#1a211e;--ink:#e8eeeb;--muted:#95a49e;--line:#2c3733;--accent:#3aa88b;--accent-ink:#08120f;--soft:#1f2c27;--err:#f97066}}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:16px;padding:10px 20px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
.brand{font-weight:700;font-size:18px;letter-spacing:-.2px;display:flex;align-items:center;gap:8px}
.brand .dot{width:10px;height:10px;border-radius:50%;background:var(--accent)}
.brand small{font-weight:500;color:var(--muted);font-size:12px}
nav{display:flex;gap:4px}
nav button{border:0;background:transparent;color:var(--muted);padding:7px 14px;border-radius:8px;font:inherit;font-weight:600;cursor:pointer}
nav button:hover{background:var(--soft);color:var(--ink)}
nav button.active{background:var(--accent);color:var(--accent-ink)}
.status{margin-left:auto;color:var(--muted);font-size:13px;text-align:right;max-width:45%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
main{flex:1;display:flex;justify-content:center;padding:18px;min-height:0}
.panel{display:none;width:100%;max-width:920px;min-height:0;flex-direction:column}
.panel.active{display:flex}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:16px}
.muted{color:var(--muted)}
h2{font-size:15px;margin:0 0 10px;font-weight:700}
h3{font-size:13px;margin:18px 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
label{display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--muted)}
input,select,textarea{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 10px;outline:none;width:100%}
input:focus,select:focus,textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 18%,transparent)}
button{font:inherit;cursor:pointer}
button.primary{background:var(--accent);color:var(--accent-ink);border:1px solid var(--accent);border-radius:8px;padding:8px 16px;font-weight:600}
button.primary:disabled{opacity:.5;cursor:not-allowed}
button.ghost{background:transparent;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 14px}
button.ghost:hover{background:var(--soft)}
button.small{padding:5px 10px;font-size:13px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end}
.row > *{flex:1 1 160px;min-width:0}
.row > .fit{flex:0 0 auto}
/* chat */
#tab-chat{height:100%;gap:12px}
#messages{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding:4px 2px;min-height:200px}
.msg{max-width:86%;padding:10px 14px;border-radius:14px;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere}
.msg.user{align-self:flex-end;background:var(--accent);color:var(--accent-ink);border-bottom-right-radius:4px}
.msg.assistant{align-self:flex-start;background:var(--card);border:1px solid var(--line);border-bottom-left-radius:4px}
.msg .role{font-size:11px;font-weight:700;opacity:.65;margin-bottom:2px;text-transform:uppercase;letter-spacing:.05em}
.msg .content{white-space:pre-wrap}
.empty{text-align:center;color:var(--muted);padding:36px 12px}
.composer{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:12px;display:flex;flex-direction:column;gap:10px}
.composer textarea{resize:none;min-height:58px;max-height:180px}
.controls{display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap}
.controls label{flex:0 1 auto}
.controls input[type=range]{width:110px;padding:0;border:0;background:transparent;box-shadow:none}
.controls input[type=number]{width:86px}
.controls .spacer{flex:1}
/* image */
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}
@media (max-width:760px){.grid{grid-template-columns:1fr}.status{display:none}}
.result{min-height:220px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;text-align:center}
.result img{max-width:100%;height:auto;border-radius:10px;border:1px solid var(--line)}
.result a{color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:5px 12px;font-size:13px;text-decoration:none}
.result a:hover{background:var(--soft)}
.hint{background:var(--soft);border-radius:8px;padding:10px 12px;font-size:13px}
.hint code{font-family:ui-monospace,Consolas,monospace;font-size:12px}
.err{color:var(--err);font-size:13px;white-space:pre-wrap}
.spinner{width:22px;height:22px;border:3px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
/* system */
.kv{display:grid;grid-template-columns:130px 1fr;gap:6px 12px;font-size:14px}
.kv dt{color:var(--muted)}
.kv dd{margin:0;overflow-wrap:anywhere}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;background:var(--soft);color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}
td code,code{font-family:ui-monospace,Consolas,monospace;font-size:12px}
pre{background:var(--soft);border-radius:8px;padding:10px;overflow:auto;font-size:12px;margin:0}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>Nyala <small id="ver"></small></div>
  <nav>
    <button class="tab active" data-tab="chat">Chat</button>
    <button class="tab" data-tab="image">Image</button>
    <button class="tab" data-tab="system">System</button>
  </nav>
  <div class="status" id="status">connecting…</div>
</header>
<main>
  <section id="tab-chat" class="panel active">
    <div id="messages"><div class="empty">Start a conversation. The model runs locally on this machine.</div></div>
    <div class="composer">
      <textarea id="chat-input" placeholder="Type a message. Enter sends, Shift+Enter adds a new line."></textarea>
      <div class="controls">
        <label>System prompt<input id="chat-system" placeholder="optional" style="width:150px"></label>
        <label>Temperature <span id="chat-temp-v">0.7</span><input type="range" id="chat-temp" min="0" max="1.5" step="0.1" value="0.7"></label>
        <label>Max tokens<input type="number" id="chat-max" value="512" min="1" max="4096"></label>
        <span class="spacer"></span>
        <button class="ghost small" id="chat-clear">Clear</button>
        <button class="ghost small" id="chat-stop" hidden>Stop</button>
        <button class="primary" id="chat-send">Send</button>
      </div>
    </div>
  </section>

  <section id="tab-image" class="panel">
    <div class="grid">
      <div class="card">
        <h2>Generate an image</h2>
        <div id="img-no-recipe" class="hint" hidden>No image model is installed yet. In a terminal run <code>nyala pull flux2-klein-4b</code>, then reload this page.</div>
        <div id="img-form" style="display:flex;flex-direction:column;gap:10px">
          <label>Prompt<textarea id="img-prompt" rows="3" placeholder="A red fox walking through fresh snow at sunrise"></textarea></label>
          <label>Negative prompt (optional)<input id="img-negative" placeholder="blurry, low quality"></label>
          <div class="row">
            <label>Model<select id="img-recipe"></select></label>
            <label>Size<select id="img-size">
              <option value="512x512">512 × 512 (fast)</option>
              <option value="768x768">768 × 768</option>
              <option value="1024x1024" selected>1024 × 1024</option>
              <option value="1536x1536">1536 × 1536</option>
              <option value="2048x2048">2048 × 2048 (tiled, high memory)</option>
            </select></label>
          </div>
          <div class="row">
            <label>Steps<input type="number" id="img-steps" placeholder="auto" min="1" max="100"></label>
            <label>Seed<input type="number" id="img-seed" placeholder="random"></label>
            <label>Reference image (optional)<input type="file" id="img-ref" accept="image/*"></label>
          </div>
          <div class="row" style="align-items:center">
            <button class="primary" id="img-go" style="flex:0 0 auto">Generate</button>
            <button class="ghost" id="img-cancel" hidden style="flex:0 0 auto">Cancel</button>
            <span class="muted" id="img-note" style="flex:1;font-size:13px"></span>
          </div>
        </div>
      </div>
      <div class="card result" id="img-result">
        <div class="muted">Your image will appear here.</div>
      </div>
    </div>
  </section>

  <section id="tab-system" class="panel">
    <div class="card">
      <div class="row" style="align-items:center;margin-bottom:8px">
        <h2 style="margin:0">System status</h2>
        <span class="spacer" style="flex:1"></span>
        <button class="ghost small fit" id="sys-refresh">Refresh</button>
      </div>
      <div id="sys-body" class="muted">Loading…</div>
    </div>
  </section>
</main>

<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let sysInfo = null;

// ---- tabs ----
document.querySelectorAll('nav .tab').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('nav .tab').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + btn.dataset.tab));
  if (btn.dataset.tab === 'system') loadSystem();
}));

// ---- chat ----
let messages = [];
let chatBusy = false;
let chatAbort = null;

$('chat-temp').addEventListener('input', () => { $('chat-temp-v').textContent = Number($('chat-temp').value).toFixed(1); });
$('chat-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
$('chat-send').addEventListener('click', sendChat);
$('chat-stop').addEventListener('click', () => { if (chatAbort) chatAbort.abort(); });
$('chat-clear').addEventListener('click', () => {
  if (chatBusy) return;
  messages = [];
  $('messages').innerHTML = '<div class="empty">Start a conversation. The model runs locally on this machine.</div>';
});

function renderChat() {
  const box = $('messages');
  box.innerHTML = '';
  if (!messages.length) { box.innerHTML = '<div class="empty">Start a conversation. The model runs locally on this machine.</div>'; return; }
  for (const m of messages) {
    const d = document.createElement('div');
    d.className = 'msg ' + m.role;
    const r = document.createElement('div'); r.className = 'role'; r.textContent = m.role === 'user' ? 'You' : 'Assistant';
    const c = document.createElement('div'); c.className = 'content'; c.textContent = m.content || (chatBusy && m === messages[messages.length - 1] ? '…' : '');
    d.appendChild(r); d.appendChild(c); box.appendChild(d);
  }
  box.scrollTop = box.scrollHeight;
}

async function sendChat() {
  const ta = $('chat-input');
  const content = ta.value.trim();
  if (!content || chatBusy) return;
  ta.value = '';
  messages.push({ role: 'user', content });
  const assistant = { role: 'assistant', content: '' };
  messages.push(assistant);
  chatBusy = true; chatAbort = new AbortController();
  $('chat-send').disabled = true; $('chat-stop').hidden = false;
  renderChat();
  const box = $('messages');
  const contentEl = box.querySelector('.msg:last-child .content');
  const sys = $('chat-system').value.trim();
  const body = {
    messages: (sys ? [{ role: 'system', content: sys }] : []).concat(messages.slice(0, -1)),
    max_tokens: Math.max(1, parseInt($('chat-max').value) || 512),
    temperature: parseFloat($('chat-temp').value),
    stream: true,
  };
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body), signal: chatAbort.signal,
    });
    if (!res.ok) {
      const t = await res.text();
      let msg = t;
      try { msg = JSON.parse(t).error.message || t; } catch (e) {}
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const evt = buf.slice(0, idx); buf = buf.slice(idx + 2);
        for (const line of evt.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          let j;
          try { j = JSON.parse(data); } catch (e) { continue; }
          if (j.error) throw new Error(j.error.message || 'generation error');
          const ch = j.choices && j.choices[0];
          if (ch && ch.delta && ch.delta.content) {
            assistant.content += ch.delta.content;
            contentEl.textContent = assistant.content;
            box.scrollTop = box.scrollHeight;
          }
        }
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') {
      assistant.content += (assistant.content ? '\n\n' : '') + 'Error: ' + e.message;
      contentEl.textContent = assistant.content;
    }
  } finally {
    chatBusy = false; chatAbort = null;
    $('chat-send').disabled = false; $('chat-stop').hidden = true;
    $('chat-input').focus();
  }
}

// ---- image ----
let imgBusy = false;
let imgPoll = 0;
let imgJobId = '';

function setImageNote(text) { $('img-note').textContent = text || ''; }

function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error('cannot read the file'));
    r.readAsDataURL(file);
  });
}

function findImages(obj, out) {
  out = out || [];
  if (Array.isArray(obj)) { for (const v of obj) findImages(v, out); return out; }
  if (obj && typeof obj === 'object') {
    if (typeof obj.b64_json === 'string') out.push(obj.b64_json);
    for (const k in obj) findImages(obj[k], out);
  }
  return out;
}

$('img-go').addEventListener('click', async () => {
  if (imgBusy) return;
  const prompt = $('img-prompt').value.trim();
  if (!prompt) { setImageNote('Enter a prompt first.'); $('img-prompt').focus(); return; }
  const payload = { prompt, async: true };
  const neg = $('img-negative').value.trim();
  if (neg) payload.negative_prompt = neg;
  const recipe = $('img-recipe').value;
  if (recipe) payload.model = recipe;
  const size = $('img-size').value.split('x').map(Number);
  payload.width = size[0]; payload.height = size[1];
  const steps = parseInt($('img-steps').value);
  if (steps > 0) payload.steps = steps;
  const seedRaw = $('img-seed').value.trim();
  if (seedRaw !== '') payload.seed = parseInt(seedRaw);
  let endpoint = '/v1/images/generations';
  const ref = $('img-ref').files[0];
  if (ref) { payload.image = await fileToDataURL(ref); endpoint = '/v1/images/edits'; }

  imgBusy = true;
  const seq = ++imgPoll;
  $('img-go').disabled = true; $('img-cancel').hidden = false;
  $('img-result').innerHTML = '<div class="spinner"></div><div class="muted" id="img-stage">Starting…</div>';
  const result = $('img-result');
  const t0 = performance.now();
  try {
    const res = await fetch(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const body = await res.json().catch(() => ({}));
    if (!res.ok && res.status !== 202) throw new Error((body.error && body.error.message) || ('HTTP ' + res.status));
    imgJobId = body.id || '';
    if (!imgJobId) throw new Error('image server returned no job id');
    setImageNote('Generating…');
    for (;;) {
      if (seq !== imgPoll) return;
      await new Promise(r => setTimeout(r, 400));
      if (seq !== imgPoll) return;
      const jr = await fetch('/v1/jobs/' + encodeURIComponent(imgJobId));
      const job = await jr.json().catch(() => ({}));
      if (!jr.ok) throw new Error((job.error && job.error.message) || ('job lookup failed (HTTP ' + jr.status + ')'));
      const stage = $('img-stage');
      if (stage) stage.textContent = 'Status: ' + (job.status || 'working') + ' · ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s';
      if (job.status === 'failed' || job.status === 'cancelled') {
        let msg = job.error;
        if (!msg) msg = job.error && job.error.message;
        if (!msg) msg = 'image job ' + job.status;
        throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
      }
      if (job.status === 'completed') {
        const imgs = findImages(job);
        if (!imgs.length) throw new Error('job completed but returned no image');
        const secs = ((performance.now() - t0) / 1000).toFixed(1);
        result.innerHTML = '';
        imgs.forEach((b64, i) => {
          const raw = b64.replace(/^data:[^,]*,/, '');
          const img = document.createElement('img');
          img.src = 'data:image/png;base64,' + raw;
          img.alt = prompt;
          result.appendChild(img);
          const a = document.createElement('a');
          a.href = img.src; a.download = 'nyala-' + Date.now() + (i ? '-' + i : '') + '.png';
          a.className = 'ghost small'; a.textContent = 'Download'; a.style.textDecoration = 'none';
          result.appendChild(a);
        });
        const meta = document.createElement('div');
        meta.className = 'muted'; meta.style.fontSize = '13px';
        meta.textContent = (job.model || recipe || 'image') + ' · ' + size[0] + '×' + size[1] + ' · ' + secs + ' s';
        result.appendChild(meta);
        setImageNote('Done in ' + secs + ' s.');
        break;
      }
    }
  } catch (e) {
    if (seq === imgPoll) {
      result.innerHTML = '';
      const d = document.createElement('div'); d.className = 'err'; d.textContent = 'Error: ' + e.message;
      result.appendChild(d);
      setImageNote('');
    }
  } finally {
    if (seq === imgPoll) { imgBusy = false; imgJobId = ''; $('img-go').disabled = false; $('img-cancel').hidden = true; }
  }
});

$('img-cancel').addEventListener('click', async () => {
  if (!imgBusy) return;
  const id = imgJobId;
  imgPoll++;
  imgBusy = false; imgJobId = '';
  $('img-go').disabled = false; $('img-cancel').hidden = true;
  setImageNote('Cancelled.');
  if (id) { try { await fetch('/v1/jobs/' + encodeURIComponent(id) + '/cancel', { method: 'POST' }); } catch (e) {} }
  $('img-result').innerHTML = '<div class="muted">Cancelled.</div>';
});

// ---- system ----
function fmtSize(bytes) {
  if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(2) + ' GiB';
  return (bytes / 1048576).toFixed(0) + ' MiB';
}

async function loadSystem() {
  const body = $('sys-body');
  try {
    const [sRes, mRes] = await Promise.all([fetch('/v1/system'), fetch('/v1/models/local')]);
    if (!sRes.ok) throw new Error('system endpoint returned HTTP ' + sRes.status);
    sysInfo = await sRes.json();
    const local = mRes.ok ? await mRes.json() : { models: [], image_recipes: [] };
    $('ver').textContent = sysInfo.version || '';
    const p = sysInfo.plan || {};
    const img = sysInfo.image || {};
    const threads = sysInfo.threads || 0;
    const imgs = img.recipes || [];
    const models = (local.models || []).filter(m => !/[\\/]sd[\\/]/.test(m.path));
    let html = '<dl class="kv">';
    html += '<dt>Text model</dt><dd>' + esc(sysInfo.text_model) + '</dd>';
    const es = sysInfo.engine_selection || {};
    const extOllama = sysInfo.text_backend === 'ollama';
    html += '<dt>Engine</dt><dd>' + (sysInfo.text_backend === 'llama.cpp' ? 'llama.cpp (' + esc(sysInfo.fallback_reason || '') + ')' : extOllama ? 'Ollama external engine' + (sysInfo.ollama && sysInfo.ollama.url ? ' (' + esc(sysInfo.ollama.url) + ', model ' + esc(sysInfo.ollama.model || '') + ')' : '') : 'Nyala built-in') + '</dd>';
    if (es.engine) {
      const sc = (es.nyala && es.nyala.ok ? 'built-in ' + Number(es.nyala.prefill_tps).toFixed(0) + '/' + Number(es.nyala.decode_tps).toFixed(1) + ' tok/s' : '') +
                 (es.llama && es.llama.ok ? ' · llama.cpp ' + Number(es.llama.prefill_tps).toFixed(0) + '/' + Number(es.llama.decode_tps).toFixed(1) + ' tok/s' : '') +
                 (es.ollama && es.ollama.ok ? ' · ollama ' + Number(es.ollama.prefill_tps).toFixed(0) + '/' + Number(es.ollama.decode_tps).toFixed(1) + ' tok/s' : '');
      html += '<dt>Engine choice</dt><dd><span class="badge">' + esc(es.engine) + '</span> ' + esc(es.source + '/' + es.basis + ', workload ' + es.workload) +
              (sc ? ' · ' + esc(sc) : '') + (es.reason ? '<br><span class="muted">' + esc(es.reason) + '</span>' : '') + '</dd>';
    }
    html += '<dt>Device</dt><dd>' + esc(sysInfo.device) + '</dd>';
    html += '<dt>Context</dt><dd>' + (extOllama ? 'managed by Ollama' : esc(sysInfo.context) + ' tokens') + '</dd>';
    if (!extOllama) {
      html += '<dt>KV cache</dt><dd>' + esc((p.kv_k || 'f16') + ' / ' + (p.kv_v || 'f16')) + '</dd>';
      html += '<dt>Plan</dt><dd><span class="badge">' + esc(p.mode || 'manual') + '</span> ' + esc(p.reason || '') + '</dd>';
    } else {
      html += '<dt>Plan</dt><dd><span class="badge">external</span> model, context and sampling are managed by Ollama</dd>';
    }
    if (p.gpu) {
      html += '<dt>Placement</dt><dd>' + esc(p.gpu_layers + '/' + p.units + ' layer units on GPU, ' + p.n_cpu_moe + '/' + p.layers + ' expert layers on CPU') + '</dd>';
      html += '<dt>Memory estimate</dt><dd>' + esc('weights ' + (p.weights_mib || 0).toFixed(0) + ' MiB; GPU weights ' + (p.est_gpu_weights_mib || 0).toFixed(0) + ' MiB + KV ' + (p.est_gpu_kv_mib || 0).toFixed(0) + ' MiB; spare ' + (p.spare_mib || 0).toFixed(0) + ' MiB') + '</dd>';
    }
    html += '<dt>Runtime</dt><dd>' + esc('threads ' + threads + ', batch ' + (sysInfo.batch || 0) + ', prefix cache on') + '</dd>';
    const sp = sysInfo.speculation || {};
    html += '<dt>Greedy speculation</dt><dd>' + (sp.enabled ? esc(sp.kind + ' drafter, ' + sp.draft_tokens + ' draft tokens') + (sp.automatic ? ' · automatic (--spec 0 disables)' : '') : 'off') + '</dd>';
    const isel = sysInfo.image_selection || {};
    html += '<dt>Image</dt><dd>' + (imgs.length ? esc(imgs.length + ' model(s) ready') : 'no image model installed yet') + '</dd>';
    if (imgs.length) {
      const fail = (isel.failed_attn || []).length ? ' · failed kernels: ' + esc((isel.failed_attn || []).join(', ')) : '';
      const tile = isel.tiling_learned && isel.tiling_over_px > 0 ? ' · tiling learned above ' + esc((isel.tiling_over_px / 1e6).toFixed(2)) + ' MP' : ' · tiling above 2.5 MP';
      html += '<dt>Image attention</dt><dd><span class="badge">' + esc(isel.active || 'auto') + '</span> ' + esc(isel.source || 'default') + (isel.tuned ? ' (tuned)' : '') + esc(tile + fail) +
              (isel.reason ? '<br><span class="muted">' + esc(isel.reason) + '</span>' : '') + '</dd>';
      const optName = isel.opt_name || 'baseline';
      const optCache = isel.cache_mode ? (isel.cache_mode + (isel.cache_option ? '(' + isel.cache_option + ')' : '')) : 'off';
      const optDiff = isel.opt_diff ? ' · mean diff ' + esc(Number(isel.opt_diff).toFixed(1)) + '/255' : '';
      const optMs = isel.opt_ms ? ' · ' + esc(Number(isel.opt_ms).toFixed(0)) + ' ms' : '';
      const optFail = (isel.opt_failed || []).length ? ' · failed options: ' + esc((isel.opt_failed || []).join(', ')) : '';
      html += '<dt>Image execution</dt><dd><span class="badge">' + esc(optName) + '</span> ' + esc(isel.opt_source || 'baseline') +
              ' · linear ' + esc(isel.linear || 'raw') + ' · cache ' + esc(optCache) + esc(optDiff + optMs + optFail) + '</dd>';
    }
    html += '<dt>Auto tuning</dt><dd class="muted">Text: <code>nyala tune -m MODEL</code> · Image: <code>nyala tune --tune-image</code> · Engines: <code>nyala engines</code></dd>';
    html += '</dl>';
    html += '<h3>Image models</h3>';
    if (imgs.length) {
      html += '<table><tr><th>Model</th><th>Default size</th><th>Steps</th></tr>';
      for (const r of imgs) html += '<tr><td>' + esc(r.name || r.id) + ' <span class="muted">(' + esc(r.id) + ')</span></td><td>' + esc(r.default_size || '') + '</td><td>' + esc(r.default_steps || '') + '</td></tr>';
      html += '</table>';
    }
    const allRecipes = local.image_recipes || [];
    const missing = allRecipes.filter(r => !r.ready);
    if (missing.length) {
      html += '<div class="hint" style="margin-top:10px">Install in a terminal: ' + missing.map(r => '<code>nyala pull ' + esc(r.id) + '</code>').join(' or ') + '</div>';
    }
    html += '<h3>Local text models</h3>';
    if (models.length) {
      html += '<table><tr><th>Path</th><th>Size</th></tr>';
      for (const m of models) html += '<tr><td><code>' + esc(m.path) + '</code></td><td>' + esc(fmtSize(m.bytes)) + '</td></tr>';
      html += '</table>';
    } else {
      html += '<div class="muted">No GGUF text models found under the models folder.</div>';
    }
    const catalog = local.catalog || [];
    if (catalog.length) {
      html += '<h3>Download models</h3><div class="hint">In a terminal run <code>nyala pull NAME</code>: ' +
              catalog.map(c => '<code>' + esc(c.id) + '</code> (' + esc(c.size) + ')').join(' · ') + '</div>';
    }
    html += '<h3>Developer API</h3><div class="hint">OpenAI-compatible at <code>' + esc(location.origin) + '/v1</code>: ' +
            '<code>POST /v1/chat/completions</code>, <code>POST /v1/completions</code> (set <code>"stream": true</code> for SSE), ' +
            '<code>POST /v1/images/generations</code>, <code>POST /v1/images/edits</code>, <code>GET /v1/jobs/{id}</code>, ' +
            '<code>GET /v1/system</code>, <code>GET /v1/models</code>.</div>';
    body.innerHTML = html;
    body.className = '';
  } catch (e) {
    body.innerHTML = '<div class="err">Error: ' + esc(e.message) + '</div>';
    body.className = '';
  }
}
$('sys-refresh').addEventListener('click', loadSystem);

// ---- init ----
async function init() {
  try {
    const r = await fetch('/v1/system');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    sysInfo = await r.json();
    $('ver').textContent = sysInfo.version || '';
    const dev = sysInfo.text_backend === 'llama.cpp' ? ' · llama.cpp fallback' : sysInfo.text_backend === 'ollama' ? ' · Ollama external' : (sysInfo.plan && sysInfo.plan.reason ? (' · ' + sysInfo.plan.mode) : '');
    $('status').textContent = sysInfo.text_model + ' · ' + sysInfo.device + dev;
    $('status').title = (sysInfo.plan && sysInfo.plan.reason) || '';
    const recipes = (sysInfo.image && sysInfo.image.recipes) || [];
    const sel = $('img-recipe');
    sel.innerHTML = '';
    for (const r of recipes) {
      const o = document.createElement('option');
      o.value = r.id; o.textContent = r.name || r.id;
      sel.appendChild(o);
    }
    if (!recipes.length) {
      $('img-no-recipe').hidden = false;
      $('img-go').disabled = true;
    }
  } catch (e) {
    $('status').textContent = 'server not reachable';
  }
  $('chat-input').focus();
}
init();
</script>
</body>
</html>
)NYALA_UI";
