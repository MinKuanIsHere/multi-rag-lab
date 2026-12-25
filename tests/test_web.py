import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
VENDOR = ("marked.umd.js", "purify.min.js")


THEME_COLOURS = {"light": ("#257de0", "#f47230", "#00b894"), "dark": ("#338ced", "#e76624", "#00a888")}


def test_both_themes_defined():
    css = (WEB / "style.css").read_text()
    for theme, (text_c, image_c, mix_c) in THEME_COLOURS.items():
        block = re.search(r"\[data-theme=" + theme + r"\][^{]*\{([^}]*)\}", css)
        assert block, theme
        body = block.group(1)
        for var in ("--bg:", "--ink:"):
            assert var in body, (theme, var)
        for var, value in (("--text-c", text_c), ("--image-c", image_c), ("--mix-c", mix_c)):
            assert f"{var}: {value}" in body, (theme, var)


def test_theme_persisted():
    index = (WEB / "index.html").read_text()
    head = index.split("</head>")[0]
    assert "localStorage" in head and "prefers-color-scheme" in head
    assert head.index("localStorage") < head.index("prefers-color-scheme")  # a saved choice beats the system
    assert 'localStorage.setItem("theme"' in (WEB / "app.js").read_text()


def test_theme_toggle_present():
    assert 'id="theme-toggle"' in (WEB / "index.html").read_text()


def test_input_type_tag_and_stage_copy():
    app = (WEB / "app.js").read_text()
    for copy in ('"text-image"', "retrieval: ", "page ref", "rerank fell back"):
        assert copy in app, copy


def test_report_anchors_scroll_inside_the_frame():
    # srcdoc frames resolve "#ref-x" against the parent URL, so citations must be handled in the frame
    app = (WEB / "app.js").read_text()
    assert "a[href^=\"#\"]" in app and "scrollIntoView" in app


def test_no_mermaid():
    for name in ("index.html", "app.js"):
        assert "mermaid" not in (WEB / name).read_text(), name
    assert not (WEB / "vendor" / "mermaid.min.js").exists()


def test_ui_copy_is_english():
    for name in ("index.html", "app.js"):
        text = (WEB / name).read_text().replace("繁體中文", "")  # the one deliberate link to the zh-TW report
        cjk = re.findall(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+", text)
        assert not cjk, f"{name}: {cjk}"


def test_vendor_scripts_local():
    index = (WEB / "index.html").read_text()
    for name in VENDOR:
        assert f'src="/static/vendor/{name}"' in index
        assert (WEB / "vendor" / name).stat().st_size > 10_000
    assert not re.search(r'src="https?://', index)
    links = set(re.findall(r'href="(https?://[^"]*)"', index))
    assert links == {"https://github.com/MinKuanIsHere/multi-rag-lab#quick-start"}  # the only outside link


def test_model_output_is_sanitized():
    for line in (WEB / "app.js").read_text().splitlines():
        if ".innerHTML" in line and "=" in line.split(".innerHTML", 1)[1][:3]:
            assert "DOMPurify.sanitize(" in line, line


def test_no_report_copy_present():
    assert "No report yet" in (WEB / "app.js").read_text()


def test_data_access_goes_through_source():
    js = (WEB / "app.js").read_text()
    start, end = js.index("// live source start"), js.index("// live source end")
    assert "fetch(" not in js[:start] + js[end:]
    assert "EventSource(" not in js[:start] + js[end:]


def test_async_views_guard_against_session_switch():
    """After every await that loads a session, the code checks it is still the open session."""
    js = (WEB / "app.js").read_text()
    open_case = js[js.index("async function openCase"):js.index("function followTurn")]
    after_get = open_case[open_case.index("await source.getCase(id)"):]
    assert after_get.index("if (id !== state.caseId) return;") < after_get.index("replaceChildren")
    upload = js[js.index("async function uploadFiles"):js.index("async function addUrl")]
    assert "const id = state.caseId;" in upload and "source.upload(id," in upload
    ask = js[js.index("async function ask"):js.index("// ---------------------------------------------------------------- wiring")]
    assert "const id = state.caseId;" in ask and "if (id !== state.caseId) return;" in ask


def test_ground_truth_copy_present():
    js = (WEB / "app.js").read_text()
    for text in ("Ground truth", "gold at rank", "gold not in top 5"):
        assert text in js


def _section(js, start, end):
    return js[js.index(start):js.index(end, js.index(start))]


def test_embedding_map_tab_only_with_map_data():
    index, js = (WEB / "index.html").read_text(), (WEB / "app.js").read_text()
    assert re.search(r'<div id="case-tabs" role="tablist"[^>]* hidden>', index)
    for tab, label in (("answers", "Answers"), ("map", "Embedding map")):
        assert re.search(rf'<button id="tab-{tab}" role="tab"[^>]*>{label}</button>', index)
    assert "getMap: () => null" in _section(js, "// live source start", "// live source end")  # live mode has no map
    assert '$("#case-tabs").hidden = !state.map;' in js


def test_switching_tabs_does_not_reopen_the_case():
    # reopening would restart the replay
    route = _section((WEB / "app.js").read_text(), "function route()", "function showTheme")
    assert "if (id === state.caseId) showCaseTab();" in route and "else openCase(id);" in route
    show_tab = _section((WEB / "app.js").read_text(), "function showCaseTab()", "\n}\n")
    assert "stopActivity" not in show_tab and "replaceChildren" not in show_tab


def test_embedding_map_says_what_to_trust():
    js = (WEB / "app.js").read_text()
    for copy in ("2D distance is not similarity", "Go by the rank numbers and similarities", "generated again",
                 "no text layer", "not in top 5"):
        assert copy in js, copy


def test_embedding_map_uses_the_method_colours():
    css = (WEB / "style.css").read_text()
    assert '.map-panel[data-index="text"] { --mark: var(--text-c); }' in css
    assert '.map-panel[data-index="image"] { --mark: var(--image-c); }' in css
    assert re.search(r"\.gold-ring \{[^}]*stroke: var\(--good\)", css)


def test_page_text_block_only_in_the_showcase():
    js = (WEB / "app.js").read_text()
    assert "getTexts: () => null" in _section(js, "// live source start", "// live source end")
    assert "function turnView(turn, texts = null)" in js
    assert js.count("turnView(t.turn, texts)") == 1 and js.count("turnView(turn, texts)") == 1  # replay and "Show all"
    assert "turnView({ query_text: text" in js  # a live question passes no texts


def test_page_text_is_plain_text_and_survives_the_streamed_answer():
    js = (WEB / "app.js").read_text()
    block = _section(js, "function givenText(", "\n}\n")
    assert "innerHTML" not in block and "renderMarkdown" not in block and 'h("details"' in block
    assert "open:" not in block  # collapsed by default
    assert "col.given" not in _section(js, "function flush(col)", "\n  }\n")  # streaming redraws only the answer
    assert 'if (e.step === "generate")' in js and "col.given.append(givenText(" in js


def test_page_text_block_says_what_is_missing():
    js = (WEB / "app.js").read_text()
    for copy in ("Page text given to the model", "This page has no text", "was cut", "also got the images of these pages",
                 "did not record that caption", "no text layer, so the model got no page text, only the page images",
                 "no text layer, so there was no page text to give the model"):
        assert copy in js, copy


def test_long_page_text_scrolls_inside_its_block():
    css = (WEB / "style.css").read_text()
    assert re.search(r"\.given-pages \{[^}]*max-height: \d+px[^}]*overflow-y: auto", css)
    assert re.search(r"\.given pre \{[^}]*white-space: pre-wrap[^}]*overflow-wrap: anywhere", css)


def test_showcase_controls_explain_local_only():
    # in the read-only showcase every live control stays clickable and opens the "Demo only" dialog
    index = (WEB / "index.html").read_text()
    app = (WEB / "app.js").read_text()
    assert '<dialog id="demo-only">' in index and "Replay of a recorded run" in index
    readonly = app.split('document.body.classList.add("showcase");')[1].split("} else {")[0]
    for hook in ('"#new-chat"', '"#add-url"', '"#q-image"', '"#upload"', '"#composer"', '"#dropzone"'):
        assert hook in readonly, hook
    assert "disabled = true" not in readonly
    assert "showModal()" in app and "source.readOnly ? demoOnly" in app
