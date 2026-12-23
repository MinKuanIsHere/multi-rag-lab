// multi-rag-lab single-page app. Two data sources with one interface: the live API (fetch + SSE) and the
// read-only showcase (window.SHOWCASE, embedded by eval.showcase). Rendering never talks to the server directly.
const METHODS = [["text", "Text RAG"], ["image", "Image RAG"], ["mix", "Mixed RAG"]];
const STATIC = window.SHOWCASE || null;
const $ = (sel) => document.querySelector(sel);

// live source start
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || res.statusText);
  }
  return res.json();
}

const liveSource = {
  readOnly: false,
  listCases: () => api("/cases"),
  getCase: (id) => api(`/cases/${id}`),
  getFiles: (id) => api(`/cases/${id}/files`),
  overview: async () => (await fetch("/overview")).text(),
  report: async (lang) => {
    const res = await fetch(lang === "zh-TW" ? "/report.zh-TW" : "/report");
    return res.ok ? res.text() : null;
  },
  createCase: () => api("/cases", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }),
  upload: (id, form) => api(`/cases/${id}/files`, { method: "POST", body: form }),
  deleteFile: (id, fileId) => api(`/cases/${id}/files/${fileId}`, { method: "DELETE" }),
  ask: (id, form) => api(`/cases/${id}/turns`, { method: "POST", body: form }),
  follow: (turnId, after, onEvent) => {
    const es = new EventSource(`/turns/${turnId}/events?after=${after}`);
    es.onmessage = (msg) => onEvent(JSON.parse(msg.data), es);
    return es;
  },
};
// live source end

const showcaseSource = STATIC && {
  readOnly: true,
  listCases: async () => STATIC.cases.map((c) => c.case),
  getCase: async (id) => {  // thumbnails are stored once in STATIC.thumbs; events carry their keys
    const detail = STATIC.cases.find((c) => c.case.id === id);
    for (const t of detail?.turns || []) {
      for (const e of t.events) for (const p of e.pages || []) p.thumb = STATIC.thumbs[p.thumb] || p.thumb;
    }
    return detail;
  },
  getFiles: async (id) => STATIC.files[id] || [],
  overview: async () => STATIC.overview,
  report: async (lang) => STATIC.report[lang] || null,
};
const source = STATIC ? showcaseSource : liveSource;

// ---------------------------------------------------------------- helpers
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}
const fmtMs = (ms) => (ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`);
function fmtSize(file) {
  if (file.kind === "url") return "web page";
  const b = file.size_bytes;
  if (b == null) return "size unknown";
  return b < 1048576 ? `${(b / 1024).toFixed(0)} KB` : `${(b / 1048576).toFixed(1)} MB`;
}
const pad = (n) => String(n).padStart(2, "0");
function fmtTime(seconds) {
  const d = new Date(seconds * 1000);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function renderMarkdown(el, text) {
  el.innerHTML = DOMPurify.sanitize(marked.parse(text || ""));
}
function lightbox(src) {
  $("#lightbox img").src = src;
  $("#lightbox").hidden = false;
}

// ---------------------------------------------------------------- layout state
const state = { caseId: null, timers: [], streams: [], filePoll: null };

function setPanel(side, open) {
  if (side === "left") {
    $("#left").classList.toggle("collapsed", !open);
    $("#open-left").hidden = open;
  } else {
    $("#right").hidden = !open || !state.caseId;
    $("#open-right").hidden = open || !state.caseId;
  }
  localStorage.setItem(`panel-${side}`, open ? "open" : "closed");
}
const panelOpen = (side) => localStorage.getItem(`panel-${side}`) !== "closed";

function stopActivity() {
  state.timers.forEach(clearTimeout);
  state.timers = [];
  state.streams.forEach((s) => s.close());
  state.streams = [];
  clearTimeout(state.filePoll);
}

function showView(name, title) {
  for (const v of ["project", "report", "case"]) $(`#view-${v}`).hidden = v !== name;
  $("#view-title").textContent = title;
  $("#report-langs").hidden = name !== "report";
  $("#replay-controls").hidden = true;
  document.querySelectorAll(".nav-item").forEach((a) => a.classList.toggle("active", a.dataset.view === name));
  if (name !== "case") {
    state.caseId = null;
    setPanel("right", panelOpen("right"));
  }
}

// ---------------------------------------------------------------- history
async function loadHistory() {
  const cases = await source.listCases();
  $("#history").replaceChildren(...cases.map((c) => h("li", {
    class: c.id === state.caseId ? "active" : "", title: c.title,
    onclick: () => { location.hash = `case=${c.id}`; },
  }, c.title, c.source === "eval" ? h("span", { class: "tag" }, "eval") : null)));
}

// ---------------------------------------------------------------- project and report
async function openProject() {
  stopActivity();
  showView("project", "multi-rag-lab");
  const el = $("#view-project");
  el.innerHTML = DOMPurify.sanitize(await source.overview(), { USE_PROFILES: { html: true, svg: true } });
}

async function openReport(lang = "en") {
  stopActivity();
  showView("report", "Report");
  const html = await source.report(lang);
  $("#report-frame").hidden = !html;
  $("#no-report").hidden = !!html;
  if (!html) {
    $("#no-report").textContent = "No report yet — run the evaluation (see Quick start).";
    return;
  }
  const frame = $("#report-frame");
  frame.onload = () => {
    const doc = frame.contentDocument;
    // srcdoc resolves "#ref-x" against the app's URL, so citation and section links would leave the report
    for (const a of doc.querySelectorAll('a[href^="#"]')) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        doc.getElementById(a.getAttribute("href").slice(1))?.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    }
    // The report's own language link points at a sibling file; inside the app switch languages here instead.
    for (const a of doc.querySelectorAll('a[href$="report.zh-TW.html"], a[href$="report.html"]')) {
      a.addEventListener("click", (e) => { e.preventDefault(); openReport(a.getAttribute("href").includes("zh-TW") ? "zh-TW" : "en"); });
    }
  };
  frame.srcdoc = html;
}

// ---------------------------------------------------------------- one question: three columns
function turnView(turn) {
  const ev = turn.eval || null;
  const cols = {};
  const columns = METHODS.map(([m, label]) => {
    const col = {
      steps: h("ul", { class: "steps" }), outcome: h("div", { class: "outcome" }), thumbs: h("div", { class: "thumbs" }),
      answer: h("div", { class: "answer" }), score: h("div", { class: "score" }), totals: h("div", { class: "totals" }),
      stepEls: {}, text: "", pending: null,
    };
    cols[m] = col;
    return h("div", { class: "col", "data-method": m }, h("h3", {}, label), col.steps, col.outcome, col.thumbs,
             col.answer, col.score, col.totals);
  });
  const inputType = turn.query_text && turn.query_image_url ? "text-image" : turn.query_image_url ? "image" : "text";
  const img = turn.query_image_url
    ? h("img", { src: turn.query_image_url, alt: "query image", onclick: () => lightbox(turn.query_image_url) }) : null;
  const gt = ev ? h("div", { class: "gt" }, h("b", {}, "Ground truth: "),
                    `page ${ev.gold_pages.map((p) => `p.${p}`).join(", ")}`,
                    ev.reference != null ? ` · answer “${ev.reference}”` : " · image-only question (no reference answer)")
    : null;
  const el = h("div", { class: "turn" },
    h("div", { class: "question" }, h("span", { class: "when" }, fmtTime(turn.created_at)),
      turn.query_text ? h("span", { class: "q" }, turn.query_text) : null, img, h("span", { class: "tag" }, inputType)),
    gt, h("div", { class: "cols" }, columns));

  if (ev) {
    for (const [m] of METHODS) {
      const r = ev.methods[m];
      if (!r) continue;
      cols[m].outcome.className = `outcome ${r.rank ? "good" : "bad"}`;
      const before = r.retrieval_rank !== undefined && r.retrieval_rank !== r.rank
        ? ` (retrieval: ${r.retrieval_rank ?? "not in top 5"})` : "";
      cols[m].outcome.textContent = (r.rank ? `✓ gold at rank ${r.rank}` : "× gold not in top 5") + before;
      if (r.score != null) cols[m].score.textContent = `answer score ${r.score.toFixed(2)} · extracted: ${r.pred ?? "—"}`;
    }
  }

  function flush(col) {
    col.pending = null;
    renderMarkdown(col.answer, col.text);
  }

  function apply(e) {
    const col = cols[e.method];
    if (!col) return;
    if (e.type === "step_start") {
      const li = h("li", {}, h("span", {}, `… ${e.step}`), h("span", {}, ""));
      col.stepEls[e.step] = li;
      col.steps.append(li);
      if (e.step === "generate") col.answer.classList.add("streaming");
    } else if (e.type === "step_end") {
      const li = col.stepEls[e.step];
      li.firstChild.textContent = `✓ ${e.step}`;
      li.lastChild.textContent = fmtMs(e.ms);
    } else if (e.type === "retrieval") {  // one event per stage; the latest stage is what the method uses
      const gold = ev ? ev.gold_pages : [];
      if (e.refs) col.refs = new Set(e.refs);
      col.thumbs.replaceChildren(...e.pages.map((p) =>
        h("div", { class: `thumb${gold.includes(p.page_no) ? " gold" : ""}`,
                   title: p.score != null ? `score ${p.score}` : `p.${p.page_no}`, onclick: () => lightbox(p.thumb) },
          h("img", { src: p.thumb, alt: `p.${p.page_no}`, loading: "lazy" }), `p.${p.page_no}`,
          col.refs && col.refs.has(p.page_id) ? h("span", { class: "ref" }, "page ref") : null)));
    } else if (e.type === "rerank_fallback") {
      col.steps.append(h("li", { class: "muted" }, h("span", {}, "rerank fell back to retrieval order"), h("span", {}, "")));
    } else if (e.type === "token") {
      col.text += e.delta;
      if (!col.pending) col.pending = setTimeout(() => flush(col), 100);
    } else if (e.type === "error") {
      col.steps.append(h("li", { class: "error" }, h("span", {}, `× ${e.step || ""}`), h("span", {}, "")));
      col.text += `${col.text ? "\n\n" : ""}**Error:** ${e.message}`;
      flush(col);
    } else if (e.type === "done") {
      clearTimeout(col.pending);
      flush(col);
      col.answer.classList.remove("streaming");
      col.totals.textContent = `${e.tokens.in}↑ ${e.tokens.out}↓ tok · ${fmtMs(e.total_ms)} · ${e.llm_calls} calls`;
    }
  }
  return { el, apply };
}

// ---------------------------------------------------------------- a session
async function openCase(id) {
  stopActivity();
  state.caseId = id;
  showView("case", "");
  state.caseId = id;
  setPanel("right", panelOpen("right"));
  const detail = await source.getCase(id);
  if (id !== state.caseId) return;  // another session was opened while this one loaded
  if (!detail) return openProject();
  $("#view-title").textContent = detail.case.title;
  const views = detail.turns.map((t) => ({ view: turnView(t.turn), events: t.events, turn: t.turn }));
  $("#turns").replaceChildren(...views.map((v) => v.view.el));
  if (!views.length) $("#turns").append(h("p", { class: "empty" }, "Upload a PDF on the right, then ask a question."));

  if (source.readOnly) {
    let offset = 0;  // replay turns one after another with their recorded timing
    for (const { view, events } of views) {
      for (const e of events) state.timers.push(setTimeout(() => view.apply(e), offset + e.t_ms));
      offset += (events.length ? events[events.length - 1].t_ms : 0) + 600;
    }
    $("#replay-controls").hidden = !views.length;
    $("#show-all").onclick = () => {
      stopActivity();
      $("#turns").replaceChildren(...views.map(({ turn, events }) => {
        const v = turnView(turn);
        events.forEach(v.apply);
        return v.el;
      }));
    };
  } else {
    for (const { view, events, turn } of views) {
      events.forEach(view.apply);
      // a turn still running (page refreshed mid-answer) continues from its last stored event
      if (events.filter((e) => e.type === "done").length < METHODS.length) {
        followTurn(turn.id, view, events.length ? events[events.length - 1].seq : 0);
      }
    }
  }
  await Promise.all([loadFiles(), loadHistory()]);
}

function followTurn(turnId, view, after = 0) {
  let done = 0;
  state.streams.push(source.follow(turnId, after, (e, stream) => {
    view.apply(e);
    if (e.type === "done" && ++done === METHODS.length) {
      stream.close();
      loadHistory();
    }
  }));
}

async function loadFiles() {
  if (!state.caseId) return;
  const id = state.caseId;
  const files = await source.getFiles(id);
  if (id !== state.caseId) return;
  $("#files").replaceChildren(...files.map((f) => {
    const status = f.status === "ingesting" ? `… ${f.progress || "queued"}`
      : f.status === "failed" ? `failed: ${f.error || "unknown error"}` : `ready · ${fmtMs(f.ingest_ms || 0)}`;
    return h("li", {},
      h("div", { class: "fname" }, h("span", {}, f.name),
        h("button", { class: "icon", title: "Delete", onclick: source.readOnly ? demoOnly : () => deleteFile(f.id) }, "×")),
      h("div", { class: "fmeta" }, `${fmtSize(f)} · ${f.pages ?? "?"} pages`),
      h("div", { class: `fmeta fstatus ${f.status}` }, status));
  }));
  if (!files.length) $("#files").append(h("li", { class: "fmeta" }, "No files yet."));
  if (files.some((f) => f.status === "ingesting")) state.filePoll = setTimeout(loadFiles, 1000);
}

// ---------------------------------------------------------------- live actions
function demoOnly(e) {
  e.preventDefault();  // also stops a label from opening the file picker
  $("#demo-only").showModal();
}

async function newChat() {
  const { id } = await source.createCase();
  location.hash = `case=${id}`;
}

async function uploadFiles(list) {
  const id = state.caseId;  // every file goes to the session it was dropped on, even if the user switches
  if (!id) return;
  for (const file of list) {
    const form = new FormData();
    form.append("file", file);
    try {
      await source.upload(id, form);
    } catch (err) {
      alert(`${file.name}: ${err.message}`);
    }
  }
  clearTimeout(state.filePoll);
  await Promise.all([loadFiles(), loadHistory()]);
}

async function addUrl() {
  const url = prompt("URL (http:// or https://)");
  if (!url) return;
  const form = new FormData();
  form.append("url", url);
  try {
    await source.upload(state.caseId, form);
  } catch (err) {
    alert(err.message);
  }
  clearTimeout(state.filePoll);
  await loadFiles();
}

async function deleteFile(fileId) {
  if (!confirm("Delete this file?")) return;
  await source.deleteFile(state.caseId, fileId);
  await loadFiles();
}

async function ask(ev) {
  ev.preventDefault();
  const text = $("#q-text").value.trim();
  const image = $("#q-image").files[0];
  if (!text && !image) return;
  const form = new FormData();
  if (text) form.append("text", text);
  if (image) form.append("image", image);
  const id = state.caseId;
  let turnId;
  try {
    ({ turn_id: turnId } = await source.ask(id, form));
  } catch (err) {
    alert(err.message);
    return;
  }
  loadHistory();
  if (id !== state.caseId) return;  // the user left this session; the turn still runs and shows when they return
  $("#q-text").value = "";
  $("#q-image").value = "";
  $("#q-image-name").textContent = "";
  const view = turnView({ query_text: text, created_at: Date.now() / 1000,
                          query_image_url: image ? URL.createObjectURL(image) : null });
  $("#turns .empty")?.remove();
  $("#turns").append(view.el);
  view.el.scrollIntoView({ behavior: "smooth" });
  followTurn(turnId, view);
}

// ---------------------------------------------------------------- wiring
function route() {
  const m = location.hash.match(/case=(\d+)/);
  if (m) openCase(Number(m[1]));
  else if (location.hash === "#report") openReport();
  else openProject();
}

function showTheme() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("#theme-toggle").textContent = dark ? "☀" : "◐";
  $("#theme-toggle").title = dark ? "Switch to light theme" : "Switch to dark theme";
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) { /* storage blocked: the choice lasts this page view */ }
  showTheme();
}

function init() {
  showTheme();
  $("#theme-toggle").onclick = toggleTheme;
  $("#collapse-left").onclick = () => setPanel("left", false);
  $("#open-left").onclick = () => setPanel("left", true);
  $("#collapse-right").onclick = () => setPanel("right", false);
  $("#open-right").onclick = () => setPanel("right", true);
  setPanel("left", panelOpen("left"));
  $("#lightbox").onclick = () => { $("#lightbox").hidden = true; };
  document.querySelectorAll("#report-langs button").forEach((b) => { b.onclick = () => openReport(b.dataset.lang); });

  if (source.readOnly) {
    document.body.classList.add("showcase");
    $("#banner").hidden = false;
    // controls stay visible and clickable; each click explains that it needs the local service
    for (const el of [$("#new-chat"), $("#add-url"), $("#q-image").closest("label"), $("#upload").closest("label")]) {
      el.classList.add("local-only");
      el.title = "Local only — needs the local service";
      el.onclick = demoOnly;
    }
    $("#composer").onsubmit = demoOnly;
    $("#dropzone").ondragover = (e) => e.preventDefault();
    $("#dropzone").ondrop = demoOnly;
    $("#q-text").placeholder = "Demo: type a question and press Send (answers need the local service)";
  } else {
    $("#new-chat").onclick = newChat;
    $("#composer").onsubmit = ask;
    $("#q-image").onchange = (e) => { $("#q-image-name").textContent = e.target.files[0]?.name || ""; };
    $("#upload").onchange = (e) => { uploadFiles([...e.target.files]); e.target.value = ""; };
    $("#add-url").onclick = addUrl;
    const zone = $("#dropzone");
    zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
    zone.ondragleave = () => zone.classList.remove("over");
    zone.ondrop = (e) => {
      e.preventDefault();
      zone.classList.remove("over");
      uploadFiles([...e.dataTransfer.files].filter((f) => /\.(pdf|html?)$/i.test(f.name)));
    };
  }
  window.addEventListener("hashchange", route);
  loadHistory();
  route();
}

init();
