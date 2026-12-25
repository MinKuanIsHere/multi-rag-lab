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
  getMap: () => null,  // question vectors exist only for the evaluation cases, prepared by eval.embedding_map
  getTexts: () => null,  // the page texts are embedded only in the showcase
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
  getMap: (id) => {
    const { cases, accuracy, models, thumbs } = STATIC.maps || { cases: {} };
    return cases[id] ? { indexes: cases[id], accuracy, models,
                         pageImage: (pageId) => STATIC.thumbs[`p${pageId}`] || thumbs[`p${pageId}`] } : null;
  },
  getTexts: (id) => ({ ...STATIC.texts, noTextLayer: STATIC.texts.no_text_layer.includes(id) }),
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
const state = { caseId: null, timers: [], streams: [], filePoll: null, map: null };
// On a narrow screen the side panels lie over the content, so they start closed and the choice is not remembered.
const narrow = () => matchMedia("(max-width: 720px)").matches;

function setPanel(side, open) {
  if (side === "left") {
    $("#left").classList.toggle("collapsed", !open);
    $("#open-left").hidden = open;
  } else {
    $("#right").hidden = !open || !state.caseId;
    $("#open-right").hidden = open || !state.caseId;
  }
  if (!narrow()) localStorage.setItem(`panel-${side}`, open ? "open" : "closed");
}
const panelOpen = (side) => !narrow() && localStorage.getItem(`panel-${side}`) !== "closed";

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
/** What the model read of the pages when it answered. Page texts are only ever added as text nodes, never parsed. */
function givenText(method, ranking, gold, turn, texts) {
  const pages = ranking.slice(0, texts.pages), mixed = method === "mix";
  if (texts.noTextLayer) {
    return h("p", { class: "given-note" }, `This PDF has no text layer, so the model got no page text, only the page images (${pages.length} pages).`);
  }
  const notes = [
    mixed ? `The model also got the images of these pages${turn.query_image_url ? " and the question's image" : ""}.` : null,
    !mixed && turn.query_image_url
      ? "The model also got a caption of the question's image. The evaluation did not record that caption, so it is not shown." : null,
  ].filter(Boolean);
  return h("details", { class: "given" },
    h("summary", {}, `Page text given to the model (${pages.length} pages)`),
    notes.map((note) => h("p", { class: "given-note" }, note)),
    h("div", { class: "given-pages", tabindex: 0, role: "region", "aria-label": "Page text given to the model" },
      pages.map((p, i) => {
        const key = `p${p.page_id}`, text = texts[method][key], correct = gold.includes(p.page_no);
        return h("section", { class: correct ? "gold" : null },
          h("h4", {}, `${i + 1}. p.${p.page_no}${correct ? " ✓ correct page" : ""}`),
          text.trim() === `[p.${p.page_no}]`
            ? h("p", { class: "given-note" }, "This page has no text. The model got only its page number"
                + `${mixed ? " and its image" : ""}:`) : null,
          mixed && texts.cut.includes(key)
            ? h("p", { class: "given-note" }, `This page was cut: the model got only its first ${texts.mix_chars.toLocaleString("en-US")} characters.`) : null,
          h("pre", {}, text));
      })));
}

function turnView(turn, texts = null) {
  const ev = turn.eval || null;
  const cols = {};
  const columns = METHODS.map(([m, label]) => {
    const col = {
      steps: h("ul", { class: "steps" }), outcome: h("div", { class: "outcome" }), thumbs: h("div", { class: "thumbs" }),
      given: h("div"), answer: h("div", { class: "answer" }), score: h("div", { class: "score" }), totals: h("div", { class: "totals" }),
      stepEls: {}, text: "", pending: null, ranking: [],
    };
    cols[m] = col;
    return h("div", { class: "col", "data-method": m }, h("h3", {}, label), col.steps, col.outcome, col.thumbs,
             col.given, col.answer, col.score, col.totals);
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
      if (e.step === "generate") {
        col.answer.classList.add("streaming");
        if (texts && e.method !== "image") {
          col.given.append(givenText(e.method, col.ranking, ev ? ev.gold_pages : [], turn, texts));
        }
      }
    } else if (e.type === "step_end") {
      const li = col.stepEls[e.step];
      li.firstChild.textContent = `✓ ${e.step}`;
      li.lastChild.textContent = fmtMs(e.ms);
    } else if (e.type === "retrieval") {  // one event per stage; the latest stage is what the method uses
      const gold = ev ? ev.gold_pages : [];
      col.ranking = e.pages;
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
      if (texts?.noTextLayer && e.method === "text") {
        col.given.append(h("p", { class: "given-note" }, "This PDF has no text layer, so there was no page text to give the model."));
      }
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

// ---------------------------------------------------------------- embedding map: one case's vectors in 2D
function svg(tag, attrs = {}, ...kids) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) el.setAttribute(k, v);
  el.append(...kids);
  return el;
}
function starPath(x, y, r) {
  const points = Array.from({ length: 10 }, (_, i) => {
    const angle = -Math.PI / 2 + (i * Math.PI) / 5, reach = i % 2 ? r * 0.42 : r;
    return `${(x + reach * Math.cos(angle)).toFixed(1)} ${(y + reach * Math.sin(angle)).toFixed(1)}`;
  });
  return `M${points.join("L")}Z`;
}
const percent = (share) => `${(share * 100).toFixed(1)}%`;
const typeOf = (turn) => turn.eval.input_type;
const questionText = (turn) => turn.query_text || "Which page shows this image? (image only)";

const MAP_INDEXES = [["text", "Text index", "Text RAG", "chunk"], ["image", "Image index", "Image RAG", "page"]];
const MAP_PAD = 30, MAP_REACH = 24;  // px: margin inside a plot; how far the pointer may be from a mark

function mapView(detail, map) {
  let current = detail.turns[0];

  function recorded(item, method) {  // ranks and similarities come from the evaluation's own events
    const stage = (name) => item.events.find((e) => e.type === "retrieval" && e.method === method && e.stage === name)?.pages || [];
    return { top: stage("retrieve"), reranked: stage("rerank") };
  }

  function legend() {
    const entry = (label, ...marks) => h("span", {}, svg("svg", { width: 20, height: 20, "aria-hidden": "true" }, ...marks), label);
    const at = { cx: 10, cy: 10 };
    return h("div", { class: "map-legend" },
      entry("a stored vector (chunk or page)", svg("circle", { ...at, r: 4, class: "dot" })),
      entry("selected question", svg("path", { d: starPath(10, 10, 9), class: "star current" })),
      entry("other questions", svg("path", { d: starPath(10, 10, 7), class: "star" })),
      entry("retrieved top 5, numbered by rank",
            svg("circle", { cx: 6, cy: 10, r: 5, class: "hit text" }), svg("circle", { cx: 14, cy: 10, r: 5, class: "hit image" })),
      entry("correct page", svg("circle", { ...at, r: 8, class: "gold-ring" })));
  }

  const picker = h("select", { id: "map-question", onchange: () => pick(detail.turns[picker.value]) },
    detail.turns.map((t, i) => h("option", { value: i }, `${i + 1}. [${typeOf(t.turn)}] ${questionText(t.turn)}`)));
  const about = h("div", { class: "map-question" });
  const panels = MAP_INDEXES.map(([name, title, method, unit]) => {
    const index = map.indexes[name];
    const panel = { name, unit, index, plot: h("div", { class: "plot" }), below: h("div") };
    panel.el = h("section", { class: "map-panel", "data-index": name, "aria-label": title },
      h("h3", {}, title, h("span", { class: "method" }, method)),
      index ? h("p", { class: "map-sub" }, `${index.dots.length} ${unit}s · ${map.models[name]} vectors`) : null,
      index ? panel.plot
        : h("p", { class: "map-none" }, "This PDF has no text layer, so its text index is empty and text RAG cannot answer."),
      panel.below);
    return panel;
  });
  const { text, image } = map.accuracy;
  $("#map").replaceChildren(
    h("p", { class: "map-note" }, h("b", {}, "2D distance is not similarity. "),
      "Each map squeezes 1024 dimensions into two, so positions are approximate. A star stands where the dots around it best match "
      + "its most similar ones, and still, of the 5 dots nearest to a star, on average only ",
      h("b", {}, percent(text.share)), ` (text index, ${text.questions} questions) and `,
      h("b", {}, percent(image.share)), ` (image index, ${image.questions} questions) are among its 5 most similar. `,
      "Go by the rank numbers and similarities, not by distance."),
    h("div", { class: "map-pick" }, h("label", { for: "map-question" }, "Question"), picker), about, legend(),
    h("div", { class: "map-panels" }, panels.map((p) => p.el)),
    h("p", { class: "map-sub" }, "Click a page dot to enlarge the page, or a star to select that question. Keyboard: Tab to a map, "
      + "arrow keys to move between marks, Enter to open or select."));

  function pick(item, refocus = null) {
    current = item;
    draw();
    refocus?.plot.querySelector(".star.current").focus();
  }

  function drawPlot(panel) {
    const { index, plot, name, unit } = panel;
    const side = plot.clientWidth, span = side - 2 * MAP_PAD;
    const place = ([x, y]) => ({ x: MAP_PAD + x * span, y: MAP_PAD + y * span });
    const { top } = recorded(current, name), entry = index.questions[current.turn.id];
    const gold = current.turn.eval.gold_pages;
    const rankOfRow = new Map(entry.hits.map((row, i) => [row, i]));
    const rankOfPage = new Map(top.map((p, i) => [p.page_id, i]));
    const closest = (no) => index.dots.reduce((best, d, i) => (d.no === no && (best < 0 || entry.sims[i] > entry.sims[best]) ? i : best), -1);
    const missedRows = new Set(entry.missed.filter((m) => m.rank).map((m) => closest(m.no)));
    const dots = index.dots.map((d, row) => ({ ...place([d.x, d.y]), d, row, rank: rankOfRow.get(row),
                                               gold: gold.includes(d.no) && (rankOfRow.has(row) || missedRows.has(row)) }));
    const star = { ...place(entry.xy), item: current };
    const others = detail.turns.filter((t) => t !== current).map((t) => ({ ...place(index.questions[t.turn.id].xy), item: t }));

    const root = svg("svg", { viewBox: `0 0 ${side} ${side}`, role: "group",
                              "aria-label": `Map of ${index.dots.length} ${unit} vectors; the table below lists the retrieved pages` });
    const tip = h("div", { class: "map-tip", hidden: "" });

    function describe(mark) {
      if (mark.item) {
        return { title: questionText(mark.item.turn), lines: [`${typeOf(mark.item.turn)} question${mark === star ? ", selected" : ""}`] };
      }
      const pageRank = rankOfPage.get(mark.d.page), lines = [];
      if (mark.rank !== undefined) {
        lines.push(`retrieval rank ${mark.rank + 1} · similarity ${top[mark.rank].score.toFixed(4)}`);
      } else {
        lines.push(`similarity ${entry.sims[mark.row].toFixed(4)} (recomputed)`);
        if (pageRank !== undefined) lines.push(`page retrieved at rank ${pageRank + 1} through another chunk`);
      }
      if (gold.includes(mark.d.no)) lines.push("correct page");
      return { title: `p.${mark.d.no}`, lines, quote: mark.d.text ? `${mark.d.text}…` : null, image: map.pageImage(mark.d.page) };
    }
    function showTip(mark) {
      const { title, lines, quote, image: src } = describe(mark);
      tip.replaceChildren(...[src ? h("img", { src, alt: "" }) : null,
        h("div", {}, h("b", {}, title), lines.map((l) => h("div", {}, l)), quote ? h("div", { class: "quote" }, quote) : null)].filter(Boolean));
      tip.hidden = false;
      tip.style.left = `${Math.max(4, Math.min(mark.x + 14, side - tip.offsetWidth - 4))}px`;
      tip.style.top = `${mark.y + 16 + tip.offsetHeight > side ? Math.max(4, mark.y - tip.offsetHeight - 14) : mark.y + 16}px`;
    }
    const hideTip = () => { tip.hidden = true; };
    const activate = (mark, byKeyboard) => (mark.item ? pick(mark.item, byKeyboard ? panel : null) : lightbox(map.pageImage(mark.d.page)));

    // drawn back to front: lines, plain dots, other questions, candidates, rings, the selected question, numbers
    for (const m of dots) if (m.rank !== undefined) root.append(svg("line", { x1: star.x, y1: star.y, x2: m.x, y2: m.y, class: "link" }));
    const draw1 = (mark, el) => { mark.el = el; root.append(el); };
    for (const m of dots) if (m.rank === undefined) draw1(m, svg("circle", { cx: m.x, cy: m.y, r: 4, class: "dot" }));
    for (const m of others) draw1(m, svg("path", { d: starPath(m.x, m.y, 8), class: "star" }));
    for (const m of dots) if (m.rank !== undefined) draw1(m, svg("circle", { cx: m.x, cy: m.y, r: 6.5, class: "hit" }));
    for (const m of dots) if (m.gold) root.append(svg("circle", { cx: m.x, cy: m.y, r: 10.5, class: "gold-ring" }));
    draw1(star, svg("path", { d: starPath(star.x, star.y, 11), class: "star current" }));

    const labelled = dots.filter((m) => m.rank !== undefined || m.gold).sort((a, b) => (a.rank ?? 9) - (b.rank ?? 9));
    const taken = [star, ...others];
    for (const m of labelled) {  // each label goes to the side with the most room
      const label = m.rank !== undefined ? String(m.rank + 1) : `p.${m.d.no}`;
      const reach = (m.gold ? 18 : 14) + 3 * (label.length - 1);
      let best = null;
      for (let i = 0; i < 8; i++) {
        const x = m.x + reach * Math.cos((i * Math.PI) / 4), y = m.y + reach * Math.sin((i * Math.PI) / 4);
        if (x < 10 || y < 10 || x > side - 10 || y > side - 10) continue;
        const room = Math.min(40, ...[...labelled.filter((o) => o !== m), ...taken].map((o) => Math.hypot(o.x - x, o.y - y)));
        if (!best || room > best.room) best = { x, y, room };
      }
      if (!best) continue;
      taken.push(best);
      root.append(svg("text", { x: best.x, y: best.y + 4, "text-anchor": "middle", "aria-hidden": "true" }, label));
    }

    // one tab stop per map; the arrow keys walk the questions, then the candidates by rank, then the other dots
    const marks = [star, ...others, ...labelled, ...dots.filter((m) => !labelled.includes(m))];
    marks.forEach((mark, i) => {
      const { title, lines, quote } = describe(mark);
      for (const [k, v] of Object.entries({ role: "button", tabindex: i ? -1 : 0, "aria-label": [title, ...lines, quote].filter(Boolean).join(", ") })) {
        mark.el.setAttribute(k, v);
      }
      mark.el.addEventListener("focus", () => showTip(mark));
      mark.el.addEventListener("blur", hideTip);
      mark.el.addEventListener("keydown", (e) => {
        const to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: marks.length - 1 }[e.key];
        if (to !== undefined) {
          const next = marks[(to + marks.length) % marks.length].el;
          mark.el.setAttribute("tabindex", -1);
          next.setAttribute("tabindex", 0);
          next.focus();
        } else if (e.key === "Enter" || e.key === " ") {
          activate(mark, true);
        } else {
          return;
        }
        e.preventDefault();
      });
    });
    function nearest(e) {  // the closest mark, so small dots need no exact aim
      const box = root.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
      const far = (m) => Math.hypot(m.x - x, m.y - y);
      const mark = marks.reduce((a, b) => (far(b) < far(a) ? b : a));
      return far(mark) <= MAP_REACH ? mark : null;
    }
    root.addEventListener("pointermove", (e) => {
      const mark = nearest(e);
      root.classList.toggle("over", !!mark);
      if (mark) showTip(mark); else hideTip();
    });
    root.addEventListener("pointerleave", hideTip);
    root.addEventListener("click", (e) => {
      const mark = nearest(e);
      if (mark) activate(mark, false);
    });
    plot.replaceChildren(root, tip);
  }

  function drawTable(panel) {
    const { name, index } = panel, { top, reranked } = recorded(current, name);
    const entry = index.questions[current.turn.id], gold = current.turn.eval.gold_pages;
    const after = (no) => { const i = reranked.findIndex((p) => p.page_no === no); return i < 0 ? "not in top 5" : i + 1; };
    const row = (rank, no, sim) => h("tr", { class: gold.includes(no) ? "gold" : null },
      h("td", {}, rank), h("td", {}, `p.${no}${gold.includes(no) ? " ✓ correct" : ""}`), h("td", {}, sim), h("td", {}, after(no)));
    const kids = [h("table", {},
      h("thead", {}, h("tr", {}, ["Rank", "Page", "Similarity", "After rerank"].map((t) => h("th", { scope: "col" }, t)))),
      h("tbody", {}, top.map((p, i) => row(i + 1, p.page_no, p.score.toFixed(4))),
        entry.missed.map((m) => row(m.rank ?? "—", m.no, m.sim === null ? "no text" : m.sim.toFixed(4)))))];
    if (entry.missed.some((m) => m.rank)) {
      kids.push(h("p", { class: "map-sub" }, `The evaluation recorded only the top ${top.length}; the correct page's rank and similarity `
        + "below them are recomputed from the question vector."));
    }
    if (index.dots.length > 5) {
      kids.push(h("p", { class: "map-sub" }, `For this question, ${entry.near} of the 5 dots nearest to the star are among its 5 most similar.`));
    }
    if (entry.caption !== undefined) {
      kids.push(h("p", { class: "map-sub" }, "Text RAG searches with a caption of the question's image. That caption was not recorded, so it "
        + "was generated again for this map and the star may be slightly off: ", h("q", {}, entry.caption)));
    }
    panel.below.replaceChildren(...kids);
  }

  function draw() {
    const { turn } = current;
    picker.value = detail.turns.indexOf(current);
    const url = turn.query_image_url;
    about.replaceChildren(...[
      url ? h("button", { class: "map-image", title: "Enlarge the question's image", onclick: () => lightbox(url) }, h("img", { src: url, alt: "question image" })) : null,
      h("span", {}, h("b", {}, "Correct page: "), turn.eval.gold_pages.map((p) => `p.${p}`).join(", "))].filter(Boolean));
    for (const panel of panels) if (panel.index) { drawPlot(panel); drawTable(panel); }
    width = $("#map").clientWidth;
  }
  let width = 0;
  return { draw, resize: () => { if ($("#map").clientWidth !== width) draw(); } };
}

/** Show the tab named in the URL. The replay keeps running while the map is open. */
function showCaseTab() {
  const tab = state.map && /[#&]tab=map(&|$)/.test(location.hash) ? "map" : "answers";
  $("#case-tabs").hidden = !state.map;
  for (const b of document.querySelectorAll("#case-tabs button")) {
    b.setAttribute("aria-selected", b.dataset.tab === tab);
    b.tabIndex = b.dataset.tab === tab ? 0 : -1;
  }
  $("#turns").hidden = $("#composer").hidden = tab === "map";
  $("#map").hidden = tab !== "map";
  $("#replay-controls").hidden = tab === "map" || !source.readOnly || !$("#turns .turn");
  if (tab === "map") state.map.draw();
}

// ---------------------------------------------------------------- a session
async function openCase(id) {
  stopActivity();
  state.caseId = id;
  state.map = null;
  showView("case", "");
  state.caseId = id;
  setPanel("right", panelOpen("right"));
  const detail = await source.getCase(id);
  if (id !== state.caseId) return;  // another session was opened while this one loaded
  if (!detail) return openProject();
  $("#view-title").textContent = detail.case.title;
  const texts = source.getTexts(id);
  const views = detail.turns.map((t) => ({ view: turnView(t.turn, texts), events: t.events, turn: t.turn }));
  $("#turns").replaceChildren(...views.map((v) => v.view.el));
  if (!views.length) $("#turns").append(h("p", { class: "empty" }, "Upload a PDF on the right, then ask a question."));
  const map = source.getMap(id);
  state.map = map && mapView(detail, map);
  showCaseTab();

  if (source.readOnly) {
    let offset = 0;  // replay turns one after another with their recorded timing
    for (const { view, events } of views) {
      for (const e of events) state.timers.push(setTimeout(() => view.apply(e), offset + e.t_ms));
      offset += (events.length ? events[events.length - 1].t_ms : 0) + 600;
    }
    $("#show-all").onclick = () => {
      stopActivity();
      $("#turns").replaceChildren(...views.map(({ turn, events }) => {
        const v = turnView(turn, texts);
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
  if (narrow()) setPanel("left", false);  // it covers the view that was just chosen
  if (m) {
    const id = Number(m[1]);
    if (id === state.caseId) showCaseTab();  // only the tab changed
    else openCase(id);
  } else if (location.hash === "#report") openReport();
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
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });
  const tabs = [...document.querySelectorAll("#case-tabs button")];
  for (const b of tabs) {
    b.onclick = () => { location.hash = `case=${state.caseId}${b.dataset.tab === "map" ? "&tab=map" : ""}`; };
    b.onkeydown = (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      const other = tabs.find((t) => t !== b);  // two tabs: either arrow goes to the other one
      other.click();
      other.focus();
    };
  }
  new ResizeObserver(() => { if (!$("#map").hidden) state.map?.resize(); }).observe($("#map"));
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
