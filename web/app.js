// One renderer for both modes: live (API + SSE) and offline (case data embedded by the export).
const METHODS = [["text", "Text RAG"], ["image", "Image RAG"], ["mix", "Mixed RAG"]];
const OFFLINE = document.getElementById("case-data");
const $ = (sel) => document.querySelector(sel);
let currentCase = null;
let replayTimers = [];
let liveSources = [];  // open EventSources; closed whenever the case view is redrawn

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}

const fmtMs = (ms) => (ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`);

function lightbox(src) {
  const box = $("#lightbox");
  box.querySelector("img").src = src;
  box.hidden = false;
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || res.statusText);
  }
  return res.json();
}

// ---- one turn: question + three columns, updated by events ----
function turnView(turn) {
  const cols = {};
  const columns = METHODS.map(([m, label]) => {
    const col = {
      steps: h("ul", { class: "steps" }), thumbs: h("div", { class: "thumbs" }),
      answer: h("div", { class: "answer" }), totals: h("div", { class: "totals" }), stepEls: {},
    };
    cols[m] = col;
    return h("div", { class: "col", "data-method": m }, h("h3", {}, label), col.steps, col.thumbs, col.answer, col.totals);
  });
  const img = turn.query_image_url
    ? h("img", { src: turn.query_image_url, alt: "query image", onclick: () => lightbox(turn.query_image_url) }) : null;
  const el = h("div", { class: "turn" },
    h("div", { class: "question" }, `Q${turn.idx || ""}: `, turn.query_text || "", img), h("div", { class: "cols" }, columns));

  function apply(e) {
    const col = cols[e.method];
    if (!col) return;
    if (e.type === "step_start") {
      const li = h("li", {}, h("span", {}, `⟳ ${e.step}`), h("span", {}, ""));
      col.stepEls[e.step] = li;
      col.steps.append(li);
      if (e.step === "generate") col.answer.classList.add("streaming");
    } else if (e.type === "step_end") {
      const li = col.stepEls[e.step];
      li.firstChild.textContent = `✓ ${e.step}`;
      li.lastChild.textContent = fmtMs(e.ms);
    } else if (e.type === "retrieval") {
      col.thumbs.replaceChildren(...e.pages.map((p) =>
        h("div", { class: "thumb", title: `score ${p.score}`, onclick: () => lightbox(p.thumb) },
          h("img", { src: p.thumb, alt: `p.${p.page_no}`, loading: "lazy" }), `p.${p.page_no}`)));
    } else if (e.type === "token") {
      col.answer.append(e.delta);
    } else if (e.type === "error") {
      col.steps.append(h("li", { class: "error" }, h("span", {}, `✗ ${e.step || ""}`), h("span", {}, "")));
      col.answer.classList.remove("streaming");
      col.answer.append(e.message);
    } else if (e.type === "done") {
      col.answer.classList.remove("streaming");
      col.totals.textContent = `${e.tokens.in}↑ ${e.tokens.out}↓ tok · ${fmtMs(e.total_ms)} · ${e.llm_calls} calls`;
    }
  }
  return { el, apply };
}

// ---- case rendering (history, offline replay) ----
function clearReplay() {
  replayTimers.forEach(clearTimeout);
  replayTimers = [];
  liveSources.forEach((s) => s.close());
  liveSources = [];
}

// Stream a turn's events after `after` into its view until all three methods are done.
function follow(turnId, view, after = 0) {
  const source = new EventSource(`/turns/${turnId}/events?after=${after}`);
  liveSources.push(source);
  let done = 0;
  source.onmessage = (msg) => {
    const e = JSON.parse(msg.data);
    view.apply(e);
    if (e.type === "done" && ++done === METHODS.length) source.close();
  };
  return source;
}

function renderCase(detail, mode) {
  clearReplay();
  const { case: c, files, turns } = detail;
  $("#case-head").hidden = false;
  $("#case-title").textContent = c.source === "eval" ? `eval · ${c.title}` : c.title;
  $("#files").replaceChildren(...files.map((f) => h("span", { class: "file" }, f.name,
    OFFLINE ? null : h("button", { title: "Delete", onclick: () => deleteFile(f.id) }, "×"))));
  if (!OFFLINE) $("#export").href = `/cases/${c.id}/export`;
  $("#ask").hidden = !!OFFLINE;
  const views = turns.map((t) => ({ view: turnView(t.turn), events: t.events }));
  $("#turns").replaceChildren(...views.map((v) => v.view.el));
  if (mode === "timed") {
    let offset = 0;  // play turns one after another, each with its recorded timing
    for (const { view, events } of views) {
      for (const e of events) replayTimers.push(setTimeout(() => view.apply(e), offset + e.t_ms));
      offset += (events.length ? events[events.length - 1].t_ms : 0) + 800;
    }
  } else {
    views.forEach(({ view, events }) => events.forEach(view.apply));
  }
  if (!OFFLINE) {
    // A turn still running (page refreshed or redrawn mid-answer) continues from its last stored event.
    turns.forEach((t, i) => {
      const finished = t.events.filter((e) => e.type === "done").length;
      if (finished < METHODS.length) {
        const last = t.events.length ? t.events[t.events.length - 1].seq : 0;
        follow(t.turn.id, views[i].view, last);
      }
    });
  }
}

// ---- live mode ----
async function loadCases() {
  const cases = await api("/cases");
  $("#case-list").replaceChildren(...cases.map((c) => h("li", {
    class: c.id === currentCase ? "active" : "", onclick: () => { location.hash = `case=${c.id}`; },
  }, c.source === "eval" ? h("span", { class: "tag" }, "eval") : null, `#${c.id} ${c.title}`)));
}

async function openCase(id) {
  currentCase = id;
  $("#upload-status").textContent = "";
  renderCase(await api(`/cases/${id}`), "instant");
  await loadCases();
}

async function sendFile(form) {
  $("#upload-status").textContent = "Ingesting…";
  try {
    const r = await api(`/cases/${currentCase}/files`, { method: "POST", body: form });
    await openCase(currentCase);
    $("#upload-status").textContent = `Done: ${r.pages} pages in ${fmtMs(r.ingest_ms)}`;
  } catch (err) {
    $("#upload-status").textContent = `Failed: ${err.message}`;
  }
}

async function deleteFile(fileId) {
  if (!confirm("Delete this file?")) return;
  await api(`/cases/${currentCase}/files/${fileId}`, { method: "DELETE" });
  await openCase(currentCase);
}

async function ask(ev) {
  ev.preventDefault();
  const text = $("#q-text").value.trim();
  const image = $("#q-image").files[0];
  if (!text && !image) return;
  const form = new FormData();
  if (text) form.append("text", text);
  if (image) form.append("image", image);
  let turnId;
  try {
    ({ turn_id: turnId } = await api(`/cases/${currentCase}/turns`, { method: "POST", body: form }));
  } catch (err) {
    alert(err.message);
    return;
  }
  $("#q-text").value = "";
  $("#q-image").value = "";
  $("#q-image-name").textContent = "";
  const view = turnView({ query_text: text, query_image_url: image ? URL.createObjectURL(image) : null });
  $("#empty-hint")?.remove();
  $("#turns").append(view.el);
  view.el.scrollIntoView({ behavior: "smooth" });
  follow(turnId, view);
}

function initLive() {
  $("#new-case").onclick = async () => {
    const title = prompt("Case name");
    if (!title) return;
    const { id } = await api("/cases", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }),
    });
    location.hash = `case=${id}`;
  };
  $("#upload").onchange = (e) => {
    const form = new FormData();
    form.append("file", e.target.files[0]);
    e.target.value = "";
    sendFile(form);
  };
  $("#add-url").onclick = () => {
    const url = prompt("URL (http:// or https://)");
    if (!url) return;
    const form = new FormData();
    form.append("url", url);
    sendFile(form);
  };
  $("#q-image").onchange = (e) => { $("#q-image-name").textContent = e.target.files[0]?.name || ""; };
  $("#ask").onsubmit = ask;
  const route = () => {
    const m = location.hash.match(/case=(\d+)/);
    if (m) openCase(Number(m[1]));
    else loadCases();
  };
  window.addEventListener("hashchange", route);
  route();
}

function initOffline() {
  const detail = JSON.parse(OFFLINE.textContent);
  document.body.classList.add("offline");
  $("#new-case").hidden = true;
  $("#case-list").replaceChildren(h("li", { class: "active" }, `#${detail.case.id} ${detail.case.title}`));
  $("#replay-controls").hidden = false;
  $("#replay-all").onclick = () => renderCase(detail, "instant");
  renderCase(detail, "timed");
}

$("#lightbox").onclick = () => { $("#lightbox").hidden = true; };
if (OFFLINE) initOffline(); else initLive();
