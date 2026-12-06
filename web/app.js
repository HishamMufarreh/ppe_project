// GearScan website. Pictures and events arrive over one WebSocket (/live), everything else
// goes through /api. Each screen is a function that fills <main> and may return
// {frame, event, state, close}, which are called while it is open.
'use strict';

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const I = n => `<svg class="i" aria-hidden="true"><use href="#i-${n}"/></svg>`;
const G = n => `<svg class="g" aria-hidden="true"><use href="#i-${n}"/></svg>`;
const NAME = { helmet: 'Hard hat', vest: 'Safety vest', boots: 'Safety boots', gloves: 'Gloves' };
const ITEMS = Object.keys(NAME);
const main = $('main');

let state = { cameras: [], settings: {}, alerts: 0, today: '' };
let screen = {};
const camera = id => state.cameras.find(c => c.id === id);

// ---------------------------------------------------------------- words
const join = a => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
const cap = s => s[0].toUpperCase() + s.slice(1);
const low = keys => join(keys.map(k => NAME[k].toLowerCase()));
const withArticle = keys => join(keys.map(k => (k === 'helmet' || k === 'vest' ? 'a ' : '') + NAME[k].toLowerCase()));
const why = e => e.ok ? 'Everything worn' : cap(low(e.missing)) + ' missing';
const clock = t => t.slice(11, 16);
const dayName = d => d === state.today ? 'Today' : new Date(d + 'T12:00').toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'long' });
const who = e => e.kind === 'gate' ? `Worker ${e.worker}` : e.place || e.camera;
const count = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;

// ---------------------------------------------------------------- server
async function api(method, path, body) {
  let r, data;
  try {
    r = await fetch('/api/' + path, { method, body: body && JSON.stringify(body) });
    data = await r.json();
  } catch { throw new Error('GearScan does not answer. Is the server still running?'); }
  if (!r.ok) throw new Error(data.error || 'Something went wrong. Try again.');
  return data;
}
const tryTo = f => async (...a) => { try { return await f(...a); } catch (e) { say(e.message, true); } };

let socket, watching = {};
function watch(w) { watching = w; if (socket?.readyState === 1) socket.send(JSON.stringify({ watch: w })); }
function connect() {
  socket = new WebSocket(`ws://${location.host}/live`);
  socket.binaryType = 'arraybuffer';
  socket.onopen = async () => { watch(watching); try { setState(await api('GET', 'state')); } catch { /* retried on close */ } };
  socket.onclose = () => { screen.lost?.(); setTimeout(connect, 1500); };
  socket.onmessage = async m => {
    if (typeof m.data !== 'string') {
      const n = new DataView(m.data).getUint32(0), h = JSON.parse(new TextDecoder().decode(new Uint8Array(m.data, 4, n)));
      try {
        const bitmap = await createImageBitmap(new Blob([new Uint8Array(m.data, 4 + n)], { type: 'image/jpeg' }));
        screen.frame?.(h, bitmap); bitmap.close();
      } finally { if (socket.readyState === 1) socket.send(JSON.stringify({ got: h.id })); }
      return;
    }
    const d = JSON.parse(m.data);
    if (d.state) setState(d.state);
    if (d.event) newEvent(d.event);
  };
}
function setState(s) { state = s; nav(); screen.state?.(); }
function newEvent(e) {
  beep(e.ok);
  if (e.kind === 'zone') {
    state.alerts++; nav();
    if (!location.hash.startsWith('#alerts')) say(`${why(e)}, ${e.place || e.camera}`, true, `#alerts`);
  }
  screen.event?.(e);
}

// ---------------------------------------------------------------- messages and sound
let toastTimer;
function say(text, bad, link) {
  const t = $('toast');
  t.className = bad ? 'no' : ''; t.textContent = text; t.hidden = false;
  if (link) t.insertAdjacentHTML('beforeend', `<a href="${link}">Open</a>`);
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 4500);
}
let audio, sound = localStorage.sound === '1';
addEventListener('pointerdown', () => { if (sound) { audio ??= new AudioContext(); audio.resume(); } });
function beep(ok) {
  if (!sound || !audio) return;
  (ok ? [660, 990] : [220, 220]).forEach((f, i) => {
    const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime + i * .17;
    o.type = ok ? 'sine' : 'square'; o.frequency.value = f;
    g.gain.setValueAtTime(ok ? .16 : .06, t); g.gain.exponentialRampToValueAtTime(.001, t + .15);
    o.connect(g).connect(audio.destination); o.start(t); o.stop(t + .16);
  });
}
const soundButton = () => `<button class="b sq" data-sound aria-label="Alert sound" aria-pressed="${sound}" title="Alert sound is ${sound ? 'on' : 'off'}">${I(sound ? 'son' : 'soff')}</button>`;
function toggleSound(b) {
  sound = !sound; localStorage.sound = sound ? '1' : '0';
  if (sound) { audio ??= new AudioContext(); audio.resume(); beep(true); }
  b.outerHTML = soundButton(); main.querySelector('[data-sound]').focus();
  say(`Alert sound is ${sound ? 'on' : 'off'}.`);
}

// ---------------------------------------------------------------- picture with boxes
const at = b => `left:${b[0]}%;top:${b[1]}%;width:${b[2]}%;height:${b[3]}%`;
const SIGN = { ok: 'ok', no: 'no', unclear: 'ask' };

function draw(box, h, bitmap) {
  const c = box.querySelector('canvas');
  if (c.width !== bitmap.width || c.height !== bitmap.height) { c.width = bitmap.width; c.height = bitmap.height; }
  c.getContext('2d').drawImage(bitmap, 0, 0);
  box.classList.remove('blank');
}
// People keep their element between pictures, so that the brackets glide along with them.
function brackets(ov, people, label) {
  const old = new Map([...ov.querySelectorAll('.trk')].map(e => [+e.dataset.id, e]));
  const room = 34 / ov.clientHeight * 100;         // height of a tag, in % of the picture
  for (const p of people) {
    let e = old.get(p.id);
    if (!e) { e = document.createElement('div'); e.dataset.id = p.id; e.innerHTML = '<i></i><i></i><i></i><i></i><span></span>'; ov.append(e); }
    old.delete(p.id);
    e.className = 'trk ' + p.state; e.style.cssText = at(p.box);
    const text = label(p), inside = p.box[1] < room, key = p.state + text + inside + (p.box[0] > 60), s = e.lastChild;
    if (s.dataset.k !== key) {
      s.dataset.k = key;
      s.className = p.state === 'scan' ? 'beam' : text ? `tag ${inside ? 'in' : p.box[0] > 60 ? 'rt' : ''}` : '';
      s.innerHTML = p.state === 'scan' || !text ? '' : I(SIGN[p.state] || 'scan') + text;
    }
  }
  old.forEach(e => e.remove());
}
const lacks = p => p.missing.map(G).join('');
const noText = keys => 'No ' + low(keys).replace(' and ', ' or ');
// Boxes around the items that were found, and a dashed box where a hard hat should be.
function gearBoxes(p, required) {
  let h = '';
  for (const k of required) {
    if (p.gear[k] && !p.missing.includes(k)) h += `<span class="ibox ok" style="${at(p.gear[k])}"></span>`;
    else if (k === 'helmet' && p.missing.includes(k)) h += `<span class="zone no" style="${at([p.box[0] + p.box[2] * .28, p.box[1], p.box[2] * .44, p.box[3] * .16])}"></span>`;
  }
  return h;
}
function blank(box, c) {
  const icon = c.status === 'connecting' ? 'scan' : 'live';
  const text = { off: 'The camera is off', connecting: 'Connecting to the camera', error: c.message }[c.status] || 'Waiting for the first picture';
  box.classList.add('blank');
  box.querySelector('.ov').innerHTML = `<div class="none">${I(icon)}<span>${esc(text)}</span></div>`;
}

// ---------------------------------------------------------------- what is going on at a camera
function summary(c, h) {
  if (c.kind === 'gate') {
    const g = h.gate;
    return { idle: { s: 'idle', t: 'No one at the gate' }, far: { s: 'idle', t: 'Someone is coming' }, scan: { s: 'scan', t: 'Checking' }, ok: { s: 'ok', t: 'Access granted' }, no: { s: 'no', t: noText(g.missing || []) } }[g.phase];
  }
  const n = h.people.length, bad = h.people.filter(p => p.state === 'no'), clear = h.people.filter(p => p.state === 'ok').length;
  if (!n) return { s: 'idle', t: 'No one in view' };
  if (bad.length) return { s: 'no', t: bad.length === 1 ? noText(bad[0].missing) : `${bad.length} workers without gear` };
  if (clear === n) return { s: 'ok', t: `${count(n, 'worker')}, all clear` };
  return { s: 'idle', t: `${count(n, 'worker')} in view` };
}
// Text that follows live pictures changes only when the new state lasts a moment.
function steady(show, ms = 500) {
  let shown, next, since;
  return (key, data) => {
    const now = performance.now();
    if (key !== next) { next = key; since = now; }
    if (shown === undefined || key === shown || now - since >= ms) { shown = key; show(data); }
  };
}

// ---------------------------------------------------------------- event cards
const photo = e => e.photo ? `<img src="/photos/${e.photo}" alt="" loading="lazy">` : `<span class="np">${I('man')}</span>`;
const card = (e, isNew) => `<button class="per S${+e.ok} ${isNew ? 'new' : ''}" data-event="${e.id}"><div class="ph">${photo(e)}<span class="bdg">${I(e.ok ? 'ok' : 'no')}</span></div><div><b style="color:var(--s)">${why(e)}</b><span class="cut" dir="auto">${esc(who(e))}</span><small class="mut num">${clock(e.time)}</small></div></button>`;
// A list of events that new ones are added to, and that opens the detail sheet.
let listed = [];
main.addEventListener('click', e => {
  const b = e.target.closest('[data-event]');
  if (b) openDetail(listed, listed.findIndex(x => x.id === +b.dataset.event));
  const s = e.target.closest('[data-sound]');
  if (s) toggleSound(s);
});

// ================================================================ screen: all cameras
async function camerasScreen() {
  main.innerHTML = `<section class="scr"><header class="top"><div class="ti"><h1 class="cd">Cameras</h1></div>${soundButton()}<button class="b pri keep" id="add">${I('plus')}Add camera</button></header>
    <div id="tiles"></div><div class="scr" id="under" style="width:100%"></div></section>`;
  $('add').onclick = () => editCamera();
  const tiles = {};
  let order = '';

  function build() {
    const key = JSON.stringify(state.cameras.map(c => [c.id, c.name, c.place, c.kind, c.source]));
    if (key !== order) {
      order = key;
      for (const k in tiles) delete tiles[k];
      $('tiles').className = state.cameras.length ? 'tiles' : '';
      $('tiles').innerHTML = state.cameras.map(c => `<a class="tile" href="#camera/${c.id}" data-c="${c.id}"><div class="pic blank"><div class="fit"><canvas></canvas><div class="ov"></div></div></div><div class="ft">${I(c.kind === 'gate' ? 'door' : 'area')}<div><b class="cut" dir="auto">${esc(c.name)}</b><small class="cut" dir="auto">${esc(c.place) || (c.kind === 'gate' ? 'Gate' : 'Work zone')}</small></div><span></span></div></a>`).join('')
        || `<div class="start">${I('live')}<h2 class="cd">Add your first camera</h2><p>Connect a camera at a gate to check workers as they come in, or one in a work zone to get an alert when someone takes their gear off.</p><button class="b pri keep" id="first">${I('plus')}Add camera</button></div>`;
      if ($('first')) $('first').onclick = () => editCamera();
      for (const el of main.querySelectorAll('.tile')) {
        const status = el.querySelector('.ft span');
        tiles[el.dataset.c] = { el, pic: el.querySelector('.pic'), ov: el.querySelector('.ov'), fit: el.querySelector('.fit'),
          set: steady(v => { el.dataset.s = v.s; status.innerHTML = (SIGN[v.s] ? I(SIGN[v.s]) : '') + v.t; }) };
      }
      watch(Object.fromEntries(state.cameras.map(c => [c.id, 'small'])));
    }
    for (const c of state.cameras) if (c.status !== 'live') {
      const t = tiles[c.id];
      blank(t.pic, c); t.el.dataset.s = c.status;
      t.set(c.status, { s: c.status, t: { off: 'Off', error: 'No picture', connecting: 'Connecting' }[c.status] });
    }
  }
  function latest(isNew) {
    $('under').innerHTML = !state.cameras.length ? '' : `<div class="hd"><h2>Latest alerts</h2>${state.alerts ? `<a href="#alerts">${count(state.alerts, 'open alert')}</a>` : ''}</div><div class="ppl">${listed.slice(0, 8).map((e, i) => card(e, isNew && !i)).join('') || '<p class="empty">No alerts. When someone in a work zone is clearly missing gear, it shows up here.</p>'}</div>`;
  }
  build();
  screen = {
    state() { build(); refresh(); },
    frame(h, bitmap) {
      const t = tiles[h.id], c = camera(h.id);
      if (!t || !c) return;
      if (t.pic.classList.contains('blank')) t.ov.innerHTML = '';
      t.fit.style.setProperty('--r', h.ratio); t.fit.classList.toggle('wide', h.ratio >= 16 / 9 - .01);
      draw(t.pic, h, bitmap);
      brackets(t.ov, h.people, p => p.state === 'no' ? lacks(p) : '');
      const v = summary(c, h); t.set(v.t, v);
    },
    event(e) { if (e.kind === 'zone') { listed.unshift(e); latest(true); } },
  };
  async function refresh() { try { listed = (await api('GET', 'events?kind=zone')).events.filter(e => !e.handled); if ($('under')) latest(); } catch { /* socket reconnects */ } }
  listed = []; latest(); refresh();
}

// ================================================================ screen: one camera
function consoleHtml(extra = '') {
  return `<div class="con"><div class="cam"><div class="pic blank"><canvas></canvas><div class="ov"></div><div class="bx"></div>${extra}</div></div><div class="side"><div class="ver" aria-live="polite"><div class="ring"><svg viewBox="0 0 72 72" aria-hidden="true"><circle cx="36" cy="36" r="30"/><circle cx="36" cy="36" r="30"/></svg><span></span></div><h2 class="cd"></h2><p></p></div><ul class="eq"></ul></div></div>`;
}
const strip = marks => marks.map(m => `<u class="${m === 1 || m === 'worn' ? 'a' : m === 0 || m === 'missing' ? 'x' : m === undefined ? '' : 'q'}"></u>`).join('');
const rows = list => list.map(r => `<li class="${r.c}">${G(r.k)}<div class="${r.run ? 'run' : ''}"><div class="eqh">${NAME[r.k]}<span class="num">${r.t}</span></div><div class="tks">${strip(r.m)}</div></div></li>`).join('');

function cameraScreen(id) {
  const c0 = camera(id);
  if (!c0) { main.innerHTML = `<section class="scr"><div class="start">${I('live')}<h2 class="cd">This camera was removed</h2><a class="b keep" href="#cameras">All cameras</a></div></section>`; screen = { state() { if (camera(id)) cameraScreen(id); } }; return; }
  const gate = c0.kind === 'gate';
  main.innerHTML = `<section class="scr one"><header class="top"><a class="b sq" href="#cameras" aria-label="All cameras" title="All cameras">${I('bk')}</a><div class="ti" style="padding-left:8px"><h1 class="cd cut" dir="auto" id="nm"></h1><p class="cut" id="pl"></p></div>
    <div class="wrap"><button class="b req" aria-expanded="false" aria-controls="pReq" id="bReq"></button><div class="pop" id="pReq" hidden><h2>Required equipment</h2><p>${gate ? 'Workers need all of these to get in.' : 'An alert is raised when one of these is missing.'}</p><div class="gear" id="gear"></div></div></div>
    ${soundButton()}
    ${gate ? `<div class="wrap"><button class="b sq" aria-expanded="false" aria-controls="pSet" aria-label="Scan settings" title="Scan settings">${I('tune')}</button><div class="pop" id="pSet" hidden><h2>Scan settings</h2>
      ${slider('scan_frames', 'Frames per scan', c0.scan_frames, 5, 40, 1, '', 'More frames give a steadier decision, but the worker waits longer.')}
      ${slider('min_height', 'Distance to start', Math.round(c0.min_height * 100), 15, 80, 5, '%', 'How much of the picture height a worker fills before the scan starts.')}</div></div>
      <button class="b sq" id="bFull" aria-label="Gate display" title="Gate display, for a screen facing the worker">${I('full')}</button>` : ''}
    <button class="b sq" id="bEdit" aria-label="Edit camera" title="Edit camera">${I('pen')}</button>
    <button class="b keep pw" id="bPow"></button></header>
    ${consoleHtml('<div class="hud" hidden><i></i><span class="num"></span></div>')}
    <div class="hd under"><h2>${gate ? 'Today at this gate' : 'Alerts today'}</h2><span class="num" id="counts"></span></div><div class="ppl under" id="ppl"></div></section>`;
  const q = s => main.querySelector(s), con = q('.con'), pic = q('.pic'), ov = q('.ov'), bx = q('.bx'), hud = q('.hud');
  const arc = q('.ring circle:last-child'), icon = q('.ring span'), head = q('.ver h2'), sub = q('.ver p'), eq = q('.eq');

  function verdict(v) {
    con.dataset.s = v.s;
    const pic = { scan: 'scan', ok: 'ok', no: 'no', off: 'live', error: 'live', unclear: 'ask' }[v.s] || 'man';
    if (icon.dataset.k !== pic) { icon.dataset.k = pic; icon.innerHTML = I(pic); }
    if (head.textContent !== v.head) head.textContent = v.head;
    if (sub.textContent !== v.sub) sub.textContent = v.sub;
    arc.style.strokeDashoffset = 188.5 * (1 - (v.part ?? 1));
    const html = rows(v.rows);
    if (eq.innerHTML !== html && eq.dataset.k !== html) { eq.dataset.k = html; eq.innerHTML = html; }
  }
  const idleRows = c => c.required.map(k => ({ k, c: '', t: 'Required', m: gate ? Array(c.scan_frames).fill(undefined) : [undefined] }));

  function gateVerdict(c, g) {
    const w = `Worker ${g.worker}`, done = g.phase === 'ok' || g.phase === 'no';
    const v = {
      idle: { s: 'idle', head: 'Ready', sub: 'Waiting for the next worker.', part: 0 },
      far: { s: 'idle', head: 'Come closer', sub: 'Walk up until your whole body is in view.', part: 0 },
      scan: { s: 'scan', head: 'Hold still', sub: `Checking worker ${g.worker}. This takes a second or two.`, part: g.n / g.total },
      ok: { s: 'ok', head: 'Access granted', sub: `${w} has everything on. The gate is open.` },
      no: { s: 'no', head: 'Access denied', sub: `${w} needs ${withArticle(g.missing || [])}. The gate stays locked.` },
    }[g.phase];
    v.rows = !done && g.phase !== 'scan' ? idleRows(c) : c.required.map(k => {
      const seen = g.seen[k] || [], n = seen.filter(Boolean).length;
      return { k, run: !done, c: done ? (g.missing.includes(k) ? 'n' : 'y') : '', t: `${n} of ${seen.length} frames`, m: done ? seen : Array.from({ length: g.total }, (_, i) => seen[i]) };
    });
    return v;
  }
  function zoneVerdict(c, people) {
    const n = people.length, by = s => people.filter(p => p.state === s);
    const bad = by('no'), ok = by('ok').length, dim = by('unclear').length;
    let v;
    if (!n) v = { s: 'idle', head: 'No one in view', sub: 'The camera keeps watching.', part: 0 };
    else if (bad.length) {
      const lack = c.required.map(k => [k, bad.filter(p => p.missing.includes(k)).length]).filter(x => x[1]);
      v = { s: 'no', head: bad.length === 1 ? noText(bad[0].missing) : `${bad.length} workers without gear`, sub: `${count(n, 'worker')} in view. Missing: ${join(lack.map(([k, m]) => `${NAME[k].toLowerCase()} (${m})`))}.` };
    } else if (ok === n) v = { s: 'ok', head: 'All clear', sub: n === 1 ? 'The worker in view has everything on.' : `All ${n} workers in view have everything on.` };
    else if (dim) v = { s: 'unclear', head: ok ? 'No violations seen' : 'Not clear enough', sub: `${dim} of ${count(n, 'worker')} cannot be judged: too far away, turned away or partly hidden.`, part: 0 };
    else v = { s: 'idle', head: 'Checking', sub: `${count(n, 'worker')} in view.`, part: 0 };
    v.rows = !n ? idleRows(c) : c.required.map(k => {
      const m = people.map(p => p.items[k]).sort((a, b) => 'mwuc'.indexOf(a[0]) - 'mwuc'.indexOf(b[0])), f = s => m.filter(x => x === s).length;
      const parts = [[f('missing'), 'missing'], [f('worn'), 'worn'], [f('unclear') + f('checking'), 'unclear']].filter(x => x[0]);
      return { k, c: f('missing') ? 'n' : f('worn') === n ? 'y' : '', t: parts.map(x => x.join(' ')).join(', '), m };
    });
    return v;
  }
  const setZone = steady(verdict, 600);

  function update() {
    const c = camera(id);
    if (!c) return route();
    $('nm').textContent = c.name; $('pl').innerHTML = (c.place ? `<bdi>${esc(c.place)}</bdi>, ` : '') + (gate ? 'Gate' : 'Work zone');
    $('bPow').innerHTML = c.enabled ? I('stop') + 'Stop' : I('tri') + 'Start'; $('bPow').className = 'b keep pw ' + (c.enabled ? 'ink' : 'pri');
    $('bReq').innerHTML = `<span class="gs">${c.required.map(G).join('')}</span><span class="lbl">Required</span>${I('ch').replace('"i"', '"i ch"')}`;
    $('bReq').setAttribute('aria-label', 'Required equipment: ' + c.required.map(k => NAME[k]).join(', '));
    main.querySelectorAll('#gear button').forEach(b => b.setAttribute('aria-pressed', c.required.includes(b.dataset.k)));
    if (c.status !== 'live') {
      blank(pic, c); bx.innerHTML = ''; hud.hidden = true;
      verdict({ part: 0, rows: idleRows(c), ...{
        off: { s: 'off', head: 'Camera is off', sub: gate ? 'Start the camera to check workers.' : 'Start the camera to watch this area.' },
        error: { s: 'error', head: 'No picture', sub: 'GearScan keeps trying to connect.' },
        connecting: { s: 'idle', head: 'Connecting', sub: 'Waiting for the first picture.' },
      }[c.status] });
    }
  }
  const save = tryTo(async change => { await api('PUT', 'cameras/' + id, change); });
  $('gear').innerHTML = gearButtons(c0.required);
  $('gear').onclick = e => {
    const b = e.target.closest('button'); if (!b) return;
    const now = camera(id).required, next = now.includes(b.dataset.k) ? now.filter(k => k !== b.dataset.k) : [...now, b.dataset.k];
    if (!next.length) return say('Keep at least one item required.');
    save({ required: next });
  };
  $('bPow').onclick = () => save({ enabled: !camera(id).enabled });
  $('bEdit').onclick = () => editCamera(camera(id));
  if (gate) {
    $('bFull').onclick = () => kiosk(true);
    sliders($('pSet'), (k, v) => save({ [k]: k === 'min_height' ? v / 100 : v }));
  }
  popovers();

  function people(isNew) {
    const g = listed.filter(e => e.ok).length, n = listed.length;
    $('counts').innerHTML = !n ? '' : gate ? `<span class="key" style="--c:var(--ok)"><i></i>${g} granted</span> &nbsp; <span class="key" style="--c:var(--no)"><i></i>${n - g} denied</span>` : count(n, 'alert');
    $('ppl').innerHTML = listed.map((e, i) => card(e, isNew && !i)).join('') || `<p class="empty">${gate ? 'Workers appear here as they pass the gate.' : 'No alerts from this camera today.'}</p>`;
  }
  async function refresh() { try { listed = (await api('GET', `events?day=${state.today}&camera=${id}`)).events; if ($('ppl')) people(); } catch { /* socket reconnects */ } }
  listed = []; people(); refresh();

  screen = {
    state() { update(); refresh(); },
    event(e) { if (e.camera_id === id) { listed.unshift(e); people(true); } },
    frame(h, bitmap) {
      const c = camera(id);
      if (h.id !== id || !c) return;
      if (pic.classList.contains('blank')) ov.innerHTML = '';
      con.querySelector('.cam').style.setProperty('--r', h.ratio);
      draw(pic, h, bitmap);
      brackets(ov, h.people, p => p.state === 'no' ? lacks(p) : p.state === 'unclear' ? ' ' : '');
      bx.innerHTML = gate ? h.people.filter(p => p.main && (p.state === 'ok' || p.state === 'no')).map(p => gearBoxes(p, c.required)).join('') : '';
      hud.hidden = false;
      hud.lastChild.textContent = c.source.type !== 'video' ? 'Live' : h.again ? 'Video, playing again. Nothing new is saved' : 'Video';
      if (gate) verdict(gateVerdict(c, h.gate));
      else { const v = zoneVerdict(c, h.people); setZone(v.head + v.sub + v.rows.map(r => r.t), v); }
    },
    close() { kiosk(false); },
  };
  update();
  watch({ [id]: 'full' });
}
function kiosk(v) {
  if (document.body.classList.contains('kiosk') === v) return;
  document.body.classList.toggle('kiosk', v); $('exit').hidden = !v; scrollTo(0, 0);
  if (v) $('exit').focus(); else $('bFull')?.focus();
}
$('exit').onclick = () => kiosk(false);

// ================================================================ screen: alerts
function alertsScreen() {
  let filter = 'open';
  main.innerHTML = `<section class="scr"><header class="top"><div class="ti"><h1 class="cd">Alerts</h1></div>${soundButton()}</header><div class="seg" id="seg" style="align-self:flex-start"></div><div class="alerts" id="list"></div></section>`;
  let all = [];
  function show(isNew) {
    const open = all.filter(e => !e.handled), lists = { open, done: all.filter(e => e.handled), all };
    listed = lists[filter];
    $('seg').innerHTML = [['open', 'Open'], ['done', 'Handled'], ['all', 'All']].map(([k, t]) => `<button data-f="${k}" aria-pressed="${k === filter}">${t}<span class="num">${lists[k].length}</span></button>`).join('');
    $('list').innerHTML = listed.map((e, i) => `<article class="al ${e.handled ? 'done' : ''} ${isNew && !i ? 'new' : ''}"><button data-event="${e.id}" aria-label="Open alert: ${why(e)}">${photo(e)}</button><div class="tx"><b>${e.missing.map(G).join('')}${why(e)}</b><p class="cut" dir="auto">${esc([e.camera, e.place].filter(Boolean).join(', '))}</p><p class="mut num">${dayName(e.time.slice(0, 10))}, ${clock(e.time)}</p></div><button class="b keep" data-h="${e.id}">${e.handled ? 'Open again' : I('ok') + 'Mark as handled'}</button></article>`).join('')
      || `<p class="empty">${filter === 'open' ? 'No open alerts. Every violation in a work zone has been handled.' : 'Nothing here yet.'}</p>`;
  }
  $('seg').onclick = e => { const b = e.target.closest('[data-f]'); if (b) { filter = b.dataset.f; show(); $('seg').querySelector(`[data-f=${filter}]`).focus(); } };
  $('list').onclick = e => { const b = e.target.closest('[data-h]'); if (b) handle(all.find(x => x.id === +b.dataset.h)); };
  const refresh = async () => { try { all = (await api('GET', 'events?kind=zone')).events; if ($('list')) show(); } catch { /* socket reconnects */ } };
  screen = { state: refresh, event(e) { if (e.kind === 'zone') { all.unshift(e); show(true); } } };
  watch({}); listed = []; show(); refresh();
}
const handle = tryTo(async e => { e.handled = (await api('PUT', 'events/' + e.id, { handled: !e.handled })).handled; say(e.handled ? 'Marked as handled.' : 'The alert is open again.'); });

// ================================================================ screen: records
function recordsScreen() {
  let day = state.today, cam = 0, filter = 'all', all = [], days = [];
  main.innerHTML = `<section class="scr"><header class="top"><div class="ti"><h1 class="cd">Records</h1></div>
    <div class="wrap"><button class="b req" aria-expanded="false" aria-controls="pDay" id="bDay"></button><div class="pop" id="pDay" style="width:280px" hidden></div></div>
    <div class="wrap"><button class="b" aria-expanded="false" aria-controls="pCam" id="bCam"></button><div class="pop" id="pCam" hidden></div></div>
    <a class="b" id="csv" download aria-label="Export log">${I('down')}<span class="lbl">Export log</span></a></header>
    <div class="sum" id="sum"></div><div class="hd"><h2>Log</h2><div class="seg" id="seg"></div></div><ul class="log" id="log"></ul></section>`;
  const option = (on, value, icon, title) => `<button class="opt" role="radio" aria-checked="${on}" data-v="${esc(value)}"><span class="ic">${I(icon)}</span><div><b class="cut" dir="auto">${esc(title)}</b></div><span class="tk">${I('ok')}</span></button>`;
  const type = e => e.kind === 'zone' ? 'alert' : e.ok ? 'granted' : 'denied';
  const label = { granted: 'Granted', denied: 'Denied', alert: 'Alert' };

  function show() {
    const cams = new Map(state.cameras.map(c => [c.id, c.name]));
    all.forEach(e => { if (!cams.has(e.camera_id)) cams.set(e.camera_id, e.camera); });
    const list = all.filter(e => !cam || e.camera_id === cam), gates = list.filter(e => e.kind === 'gate').reverse(), g = gates.filter(e => e.ok).length, alerts = list.filter(e => e.kind === 'zone');
    $('bDay').innerHTML = I('cal') + dayName(day) + I('ch').replace('"i"', '"i ch"');
    $('pDay').innerHTML = [...new Set([state.today, ...days])].map(d => option(d === day, d, 'cal', dayName(d))).join('');
    $('bCam').innerHTML = `${I('live')}<span class="lbl cut" style="max-width:180px" dir="auto">${esc(cam ? cams.get(cam) : 'All cameras')}</span>${I('ch').replace('"i"', '"i ch"')}`;
    $('bCam').setAttribute('aria-label', 'Camera: ' + (cam ? cams.get(cam) : 'all cameras'));
    $('pCam').innerHTML = option(!cam, 0, 'live', 'All cameras') + [...cams].map(([i, n]) => option(i === cam, i, 'live', n)).join('');
    $('csv').href = '/api/events.csv?day=' + day;

    const bad = list.filter(e => !e.ok), items = ITEMS.filter(k => list.some(e => k in e.items));
    const byCam = [...cams].map(([i, n]) => [n, bad.filter(e => e.camera_id === i).length]).filter(x => x[1]).sort((a, b) => b[1] - a[1]);
    $('sum').hidden = !list.length;
    $('sum').innerHTML = !list.length ? '' : `<div class="dk"><h2 class="cd">${gates.length ? `${g} of ${count(gates.length, 'worker')} had everything on at the gate` : count(alerts.length, 'alert') + ' in the work zones'}</h2>${gates.length ? `<p>${count(alerts.length, 'alert')} in the work zones</p><div class="row6" role="img" aria-label="${g} granted, ${gates.length - g} denied, in order of arrival">${gates.slice(-80).map(e => `<i style="--c:var(--${e.ok ? 'okd' : 'nod'})"></i>`).join('')}</div><p>In order of arrival. <span class="key" style="--c:var(--okd)"><i></i>Granted</span> &nbsp;<span class="key" style="--c:var(--nod)"><i></i>Denied</span></p>` : ''}</div>
      <div><h3>Times missing</h3><ul class="mis">${items.map(k => { const n = bad.filter(e => e.missing.includes(k)).length; return `<li style="color:${n ? 'var(--no)' : 'var(--ink)'}">${G(k)}<b style="color:var(--ink)">${NAME[k]}</b><span class="cd num">${n}</span></li>`; }).join('')}</ul></div>
      <div><h3>Violations by camera</h3>${byCam.length ? `<ul class="bars">${byCam.slice(0, 5).map(([n, v]) => `<li><span><span class="cut" dir="auto">${esc(n)}</span><span class="num">${v}</span></span><u style="--p:${100 * v / byCam[0][1]}%"></u></li>`).join('')}</ul>` : '<p class="mut">None on this day.</p>'}</div>`;

    const kinds = ['granted', 'denied', 'alert'];
    $('seg').innerHTML = [['all', 'All', list.length], ...kinds.map(k => [k, k === 'alert' ? 'Alerts' : label[k], list.filter(e => type(e) === k).length])].map(([k, t, n]) => `<button data-f="${k}" aria-pressed="${k === filter}">${t}<span class="num">${n}</span></button>`).join('');
    listed = list.filter(e => filter === 'all' || type(e) === filter);
    $('log').innerHTML = listed.map(e => `<li><button data-event="${e.id}"><div class="ph">${photo(e)}</div><div><b class="cut" dir="auto">${e.kind === 'gate' ? who(e) : esc(e.camera)}</b><small class="cut" dir="auto">${esc(e.kind === 'gate' ? e.camera : e.place)}</small></div><span class="chip S${+e.ok}">${I(e.ok ? 'ok' : 'no')}${label[type(e)]}</span><span class="why mut">${why(e)}</span><span class="its">${Object.entries(e.items).map(([k, v]) => { const c = e.missing.includes(k) ? 'n' : v.status === 'worn' ? 'y' : 'q'; return `<span class="${c}" title="${NAME[k]} ${{ n: 'missing', y: 'worn', q: 'unclear' }[c]}">${G(k)}</span>`; }).join('')}</span><span class="num mut tm">${clock(e.time)}</span><span class="go mut">${I('go')}</span></button></li>`).join('')
      || `<li class="empty">${list.length ? 'Nothing matches this filter.' : 'No records on this day. Decisions and alerts are saved here while a camera is on.'}</li>`;
  }
  const refresh = async () => { try { const r = await api('GET', 'events?day=' + day); all = r.events; days = r.days; if ($('log')) show(); } catch (e) { say(e.message, true); } };
  $('pDay').onclick = e => { const b = e.target.closest('[data-v]'); if (b) { day = b.dataset.v; shut(); refresh(); $('bDay').focus(); } };
  $('pCam').onclick = e => { const b = e.target.closest('[data-v]'); if (b) { cam = +b.dataset.v; shut(); show(); $('bCam').focus(); } };
  $('seg').onclick = e => { const b = e.target.closest('[data-f]'); if (b) { filter = b.dataset.f; show(); $('seg').querySelector(`[data-f=${filter}]`).focus(); } };
  popovers();
  screen = { state: refresh, event(e) { if (day === e.time.slice(0, 10)) { all.unshift(e); show(); } } };
  watch({}); listed = []; show(); refresh();
}

// ================================================================ screen: settings
function settingsScreen() {
  const s = state.settings;
  main.innerHTML = `<section class="scr"><header class="top"><div class="ti"><h1 class="cd">Settings</h1></div></header><div class="set">
    <section><h2>Detection</h2>${slider('conf', 'Minimum confidence', Math.round(s.conf * 100), 10, 90, 5, '%', 'Hard hats, vests and other items below this are ignored. Applies to every camera.')}
      ${slider('cooldown', 'Repeat an alert after', s.cooldown, 10, 600, 10, ' s', 'The same violation in the same spot counts as one alert until this much time has passed.')}</section>
    <section><h2>Photos</h2><div class="line"><div><b>Save photos of</b><small>Gate decisions and alerts are always written to the log.</small></div><div class="seg" id="ph">${[['violations', 'Violations'], ['all', 'Everyone'], ['none', 'No one']].map(([k, t]) => `<button data-v="${k}" aria-pressed="${s.photos === k}">${t}</button>`).join('')}</div></div>
      <div class="line"><div style="flex-basis:200px"><b id="bl">Hide faces</b><small>Faces in saved photos are pixelated. The live picture is not changed.</small></div><button class="sw" id="blur" role="switch" aria-checked="${s.blur}" aria-labelledby="bl"></button></div>
      ${slider('keep_days', 'Delete photos after', s.keep_days, 1, 60, 1, ' days', 'The log entries stay, without the photo.')}</section>
    <section><h2>Saved data</h2><div class="line"><div><b>Delete photos and log</b><small>Removes every saved photo, gate decision and alert. Cameras stay.</small></div><button class="b keep" id="del" style="color:var(--no)">${I('bin')}Delete</button></div></section></div></section>`;
  const save = tryTo(async change => { state.settings = await api('PUT', 'settings', change); });
  sliders(main, (k, v) => save({ [k]: k === 'conf' ? v / 100 : v }));
  $('ph').onclick = e => { const b = e.target.closest('[data-v]'); if (!b) return; save({ photos: b.dataset.v }); $('ph').querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); };
  $('blur').onclick = e => { const v = e.target.getAttribute('aria-checked') !== 'true'; e.target.setAttribute('aria-checked', v); save({ blur: v }); };
  $('del').onclick = () => ask('Delete all photos and the log?', 'Every saved photo, gate decision and alert is removed. This cannot be undone.', 'Delete everything', async () => { await api('DELETE', 'events'); say('Photos and log deleted. A new log starts now.'); });
  screen = {}; watch({});
}

// ================================================================ sheet: one event
let sheetList = [], sheetAt = 0;
function openDetail(list, i) { if (i < 0) return; sheetList = [...list]; sheetAt = i; detail(); if (!$('detail').open) $('detail').showModal(); }
function detail() {
  const e = sheetList[sheetAt], d = $('detail'), gate = e.kind === 'gate', req = Object.keys(e.items);
  const secs = Math.round((new Date(e.until) - new Date(e.time)) / 1000);
  d.setAttribute('aria-label', why(e));
  d.innerHTML = `<div class="bar"><h2 class="cd cut" dir="auto">${esc(who(e))}</h2><button data-go="-1" aria-label="Previous" ${sheetAt ? '' : 'disabled'}>${I('bk')}</button><button data-go="1" aria-label="Next" ${sheetAt < sheetList.length - 1 ? '' : 'disabled'}>${I('go')}</button><button data-x aria-label="Close">${I('no')}</button></div>${consoleHtml()}`;
  const con = d.querySelector('.con'), pic = d.querySelector('.pic');
  con.dataset.s = e.ok ? 'ok' : 'no'; d.querySelector('.cam').style.setProperty('--r', e.photo ? e.ratio : 2.4);
  if (e.photo) {
    pic.querySelector('canvas').outerHTML = `<img src="/photos/${e.photo}" alt="Photo of the worker">`;
    const p = { box: e.boxes.person, gear: e.boxes, missing: e.missing };
    pic.querySelector('.ov').innerHTML = `<div class="trk ${e.ok ? 'ok' : 'no'}" style="${at(p.box)}"><i></i><i></i><i></i><i></i></div>` + gearBoxes(p, req);
  } else pic.querySelector('.ov').innerHTML = `<div class="none">${I('man')}<span>No photo is kept</span></div>`;
  d.querySelector('.ver h2').textContent = gate ? (e.ok ? 'Access granted' : 'Access denied') : noText(e.missing);
  d.querySelector('.ver p').textContent = [gate && !e.ok ? why(e) : '', [e.camera, e.place].filter(Boolean).join(', '), `${dayName(e.time.slice(0, 10))}, ${e.time.slice(11)}`, !gate && secs > 5 ? `Seen for ${secs} seconds` : ''].filter(Boolean).join('. ') + '.';
  d.querySelector('.eq').innerHTML = rows(req.map(k => { const s = e.items[k].seen, clear = s.filter(x => x !== null), n = clear.filter(Boolean).length, miss = e.missing.includes(k); return { k, c: miss ? 'n' : e.items[k].status === 'worn' ? 'y' : '', t: e.items[k].status === 'unclear' ? 'Unclear' : `Seen in ${n} of ${clear.length} frames`, m: s }; }));
  if (!gate) con.insertAdjacentHTML('beforeend', `<div class="act"><button class="b keep ${e.handled ? '' : 'pri'}" data-h>${e.handled ? 'Open again' : I('ok') + 'Mark as handled'}</button></div>`);
}
$('detail').onclick = async ev => {
  const go = ev.target.closest('[data-go]');
  if (go) { sheetAt += +go.dataset.go; detail(); $('detail').querySelector(`[data-go="${go.dataset.go}"]:not(:disabled), [data-x]`).focus(); }
  if (ev.target.closest('[data-h]')) { await handle(sheetList[sheetAt]); detail(); }
  if (ev.target === $('detail') || ev.target.closest('[data-x]')) $('detail').close();
};

// ================================================================ sheet: add or edit a camera
async function editCamera(c) {
  const d = $('sheet'), isNew = !c, form = { kind: c?.kind || 'zone', required: [...(c?.required || ['helmet', 'vest'])], source: null, pick: null };
  let upload = null, devices = [];
  d.setAttribute('aria-label', isNew ? 'Add camera' : 'Edit camera');
  const radio = (group, value, on, icon, title, text) => `<label class="opt"><input type="radio" name="${group}" value="${esc(value)}" ${on ? 'checked' : ''}><span class="ic">${I(icon)}</span><div><b class="cut" dir="auto">${esc(title)}</b><small>${esc(text)}</small></div><span class="tk">${I('ok')}</span></label>`;
  d.innerHTML = `<div class="bar"><h2 class="cd">${isNew ? 'Add camera' : 'Edit camera'}</h2><button data-x aria-label="Close">${I('no')}</button></div><form novalidate><div class="body">
    <div role="radiogroup" aria-labelledby="h1"><h3 id="h1">What does it watch?</h3><div class="opts">${radio('kind', 'gate', form.kind === 'gate', 'door', 'A gate', 'One decision for each worker who wants to come in')}${radio('kind', 'zone', form.kind === 'zone', 'area', 'A work zone', 'Watches all the time, alerts when gear is missing')}</div></div>
    <div role="radiogroup" aria-labelledby="h2"><h3 id="h2">Where does the picture come from?</h3><div class="opts" id="src"></div></div>
    <div class="two"><label class="fld"><span>Name</span><input id="fName" maxlength="60" dir="auto" autocomplete="off" placeholder="Main gate" value="${esc(c?.name)}"></label><label class="fld"><span>Location</span><input id="fPlace" maxlength="60" dir="auto" autocomplete="off" placeholder="Building A" value="${esc(c?.place)}"></label></div>
    <div><h3>Required equipment</h3><div class="gear" id="fGear">${gearButtons(form.required)}</div></div></div>
    <div class="foot">${isNew ? '' : `<button type="button" class="b keep" id="fDel" style="color:var(--no)">${I('bin')}Remove</button>`}<span class="err" id="fErr" role="alert"></span><button class="b pri keep" id="fSave">${isNew ? 'Add camera' : 'Save'}</button></div></form>`;
  d.showModal();
  const error = t => { $('fErr').textContent = t || ''; };

  function sources() {
    const now = c && { device: 'Camera of this computer', stream: 'Network camera', video: 'Video file' }[c.source.type];
    $('src').innerHTML = (c ? radio('src', 'keep', form.pick === 'keep', c.source.type === 'video' ? 'film' : 'live', c.source.name, `${now}, in use now`) : '')
      + devices.filter(x => c?.source.id !== x.id).map(x => radio('src', 'dev:' + x.id, form.pick === 'dev:' + x.id, x.phone ? 'phone' : 'lap', x.name, x.phone ? 'iPhone, without a cable' : 'Connected to this computer')).join('')
      + radio('src', 'net', form.pick === 'net', 'net', 'Network camera', 'Surveillance camera with an RTSP or HTTP address')
      + `<div class="upl" id="net" ${form.pick === 'net' ? '' : 'hidden'}><label class="fld"><span>Stream address</span><input id="fUrl" inputmode="url" autocomplete="off" spellcheck="false" placeholder="rtsp://user:password@192.168.1.20/stream"></label></div>`
      + radio('src', 'file', form.pick === 'file', 'film', upload ? upload.name : 'Video file', upload ? 'Ready. Plays in a loop like a live camera' : 'A recording that plays like a live camera')
      + `<div class="upl" id="file" ${form.pick === 'file' ? '' : 'hidden'}><button type="button" class="b keep" id="fPick" style="justify-content:center">${I('plus')}${upload ? 'Choose another video' : 'Choose a video'}</button><progress id="fBar" max="1" value="0" hidden aria-label="Upload"></progress><input type="file" id="fFile" accept="video/*,.mkv,.avi" hidden></div>`;
    $('fPick').onclick = () => $('fFile').click();
    $('fFile').onchange = e => { if (e.target.files[0]) send(e.target.files[0]); };
  }
  function send(file) {
    error();
    if (file.size > 500 * 1024 * 1024) return error('This video is larger than 500 MB.');
    const x = new XMLHttpRequest(), bar = $('fBar');
    bar.hidden = false; $('fPick').disabled = $('fSave').disabled = true;
    x.open('POST', '/api/videos?name=' + encodeURIComponent(file.name));
    x.upload.onprogress = e => { bar.value = e.loaded / e.total; };
    x.onloadend = () => {
      $('fSave').disabled = false;
      let r = {}; try { r = JSON.parse(x.responseText); } catch { /* shown below */ }
      if (x.status === 200) upload = r; else error(r.error || 'The video could not be uploaded.');
      sources();
    };
    x.send(file);
  }
  form.pick = c ? 'keep' : null;
  sources();
  d.onchange = e => {
    if (e.target.name === 'kind') form.kind = e.target.value;
    if (e.target.name === 'src') { form.pick = e.target.value; error(); $('net').hidden = form.pick !== 'net'; $('file').hidden = form.pick !== 'file'; if (form.pick === 'net') $('fUrl').focus(); }
  };
  $('fGear').onclick = e => {
    const b = e.target.closest('button'); if (!b) return;
    form.required = form.required.includes(b.dataset.k) ? form.required.filter(k => k !== b.dataset.k) : [...form.required, b.dataset.k];
    b.setAttribute('aria-pressed', form.required.includes(b.dataset.k));
  };
  d.onclick = e => { if (e.target === d || e.target.closest('[data-x]')) d.close(); };
  if (c) $('fDel').onclick = () => ask(`Remove ${c.name}?`, 'GearScan stops watching this camera. Its records stay in the log.', 'Remove camera', async () => { await api('DELETE', 'cameras/' + c.id); d.close(); location.hash = '#cameras'; say('Camera removed.'); });
  d.querySelector('form').onsubmit = async e => {
    e.preventDefault(); error();
    const body = { name: $('fName').value, place: $('fPlace').value, kind: form.kind, required: form.required };
    if (form.pick === 'net') body.source = { type: 'stream', url: $('fUrl').value };
    else if (form.pick === 'file') { if (!upload) return error('Choose a video first.'); body.source = upload; }
    else if (form.pick?.startsWith('dev:')) body.source = { type: 'device', ...devices.find(x => 'dev:' + x.id === form.pick) };
    if (isNew) body.enabled = true;
    $('fSave').disabled = true;
    try {
      const r = await api(isNew ? 'POST' : 'PUT', isNew ? 'cameras' : 'cameras/' + c.id, body);
      d.close(); setState(await api('GET', 'state'));
      if (isNew) location.hash = '#camera/' + r.id; else route();
    } catch (x) { error(x.message); $('fSave').disabled = false; }
  };
  try { devices = await api('GET', 'devices'); if (d.open) { const url = $('fUrl').value; sources(); $('fUrl').value = url; } } catch { /* the other sources still work */ }
}

// ================================================================ shared controls
const gearButtons = on => ITEMS.map(k => `<button type="button" data-k="${k}" aria-pressed="${on.includes(k)}">${G(k)}<span>${NAME[k]}</span><span class="tk">${I('ok')}</span></button>`).join('');
const slider = (key, title, value, min, max, step, unit, text) => `<label class="sl"><span>${title} <output class="num"></output></span><input type="range" data-k="${key}" data-u="${unit}" min="${min}" max="${max}" step="${step}" value="${value}"><small>${text}</small></label>`;
function sliders(root, save) {
  root.querySelectorAll('.sl input').forEach(i => {
    const paint = () => { i.style.setProperty('--p', (i.value - i.min) / (i.max - i.min) * 100 + '%'); i.parentNode.querySelector('output').textContent = i.value + i.dataset.u; };
    i.oninput = paint; i.onchange = () => save(i.dataset.k, +i.value); paint();
  });
}
const openers = () => [...main.querySelectorAll('[aria-controls]')];
const shut = keep => openers().forEach(b => { if (b !== keep) { b.setAttribute('aria-expanded', 'false'); $(b.getAttribute('aria-controls')).hidden = true; } });
function popovers() { openers().forEach(b => { b.onclick = () => { const p = $(b.getAttribute('aria-controls')), open = p.hidden; shut(b); p.hidden = !open; b.setAttribute('aria-expanded', open); }; }); }
addEventListener('pointerdown', e => { if (!e.target.closest('.wrap') || e.target.classList.contains('wrap')) shut(); });
addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  const open = openers().find(b => b.getAttribute('aria-expanded') === 'true');
  shut(); if (open) open.focus(); else kiosk(false);
});
function ask(title, text, yes, then) {
  $('cT').textContent = title; $('cP').textContent = text; $('cY').textContent = yes;
  $('cY').onclick = tryTo(async () => { $('confirm').close(); await then(); }); $('cN').onclick = () => $('confirm').close();
  $('confirm').showModal();
}

// ================================================================ navigation
const SCREENS = [['cameras', 'Cameras', 'live', camerasScreen], ['alerts', 'Alerts', 'bell', alertsScreen], ['records', 'Records', 'list', recordsScreen], ['settings', 'Settings', 'tune', settingsScreen]];
function nav() {
  const at = location.hash.slice(1).split('/')[0], here = at === 'camera' || !SCREENS.some(s => s[0] === at) ? 'cameras' : at;
  $('nav').innerHTML = SCREENS.map(s => `<a href="#${s[0]}" ${s[0] === here ? 'aria-current="page"' : ''}>${I(s[2])}${s[1]}${s[0] === 'alerts' && state.alerts ? `<em aria-label="${count(state.alerts, 'open alert')}">${Math.min(state.alerts, 99)}</em>` : ''}</a>`).join('');
  document.title = (state.alerts ? `(${state.alerts}) ` : '') + 'GearScan';
}
function route() {
  screen.close?.(); screen = {};
  const [at, id] = location.hash.slice(1).split('/');
  $('detail').close(); nav();
  if (at === 'camera') cameraScreen(+id); else (SCREENS.find(s => s[0] === at) || SCREENS[0])[3]();
  scrollTo(0, 0);
}
addEventListener('hashchange', route);
api('GET', 'state').then(s => { state = s; }).catch(e => say(e.message, true)).finally(() => { route(); connect(); });
