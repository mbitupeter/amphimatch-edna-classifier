"""AmphiMatch Streamlit app — Figma Make "AmphiMatch eDNA Classifier" UI.

The layout, wording, icons, colours and spacing come from the Figma template.
Predictions use this project's saved model (`models/amphimatch_best.joblib`) and
the orientation-invariant 6-mer encoder in `src/predict.py` (see amphimatch_model.py).
"""

from __future__ import annotations

import csv
import io
from html import escape
from pathlib import Path

import streamlit as st

from amphimatch_model import (
    REVIEW_THRESHOLD,
    SPECIES,
    Analysis,
    FastqRead,
    analyze,
    is_fastq_name,
    load_bundle,
    parse_fastq,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
PAGE = 15

st.set_page_config(
    page_title="AmphiMatch — Amphibian eDNA Classifier",
    page_icon=str(ASSETS / "favicon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------------------------
# icons (SVG path strings copied from the template's ICONS table)
# ----------------------------------------------------------------------------------------------
ICONS = {
    "upload": "M12 16V4m0 0L7 9m5-5 5 5M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2",
    "file": "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5",
    "x": "M6 6l12 12M18 6 6 18",
    "search": "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zm9 2-4-4",
    "download": "M12 4v12m0 0 5-5m-5 5-5-5M4 20h16",
    "leaf": "M5 19c0-8 5-14 15-14 0 10-6 15-14 15M5 19c2-4 5-7 9-9",
    "ruler": "M3 8h18v8H3zM7 8v3M11 8v4M15 8v3M19 8v4",
    "gauge": "M4 16a8 8 0 1 1 16 0M12 16l4-5",
    "pin": "M12 21s7-6.2 7-11a7 7 0 1 0-14 0c0 4.8 7 11 7 11zm0-8.5a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5z",
    "frog": "M4 14c0-3 2-5 5-5h6c3 0 5 2 5 5v2H4zM7 9V7a2 2 0 1 1 3 0M17 9V7a2 2 0 1 0-3 0",
    "alert": "M12 9v4m0 4h.01M10.3 4.2 2.8 17.5A2 2 0 0 0 4.5 20.5h15a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0z",
    "check": "M5 12.5l4.5 4.5L19 7.5",
}


def icon(name: str, cls: str = "size-5") -> str:
    return (
        f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
        f'stroke-linejoin="round" class="{cls}" aria-hidden="true"><path d="{ICONS[name]}"/></svg>'
    )


def h(s: str) -> str:
    """Collapse an indented HTML snippet to one line (Markdown ends HTML blocks at blank lines)."""
    return "".join(line.strip() for line in s.strip().splitlines())


def tw(inner: str) -> str:
    return f'<div class="tw">{h(inner)}</div>'


# ----------------------------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------------------------
def _css() -> str:
    util = (ASSETS / "template_utilities.css").read_text()
    over = (ASSETS / "streamlit_overrides.css").read_text()
    fonts = (
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
        "&family=JetBrains+Mono:wght@400;500&display=swap');"
    )
    over = " ".join(over.split())  # one line: no blank lines to confuse the Markdown parser
    return f"<style>{fonts}{util}{over}</style>"


st.markdown(_css(), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _bundle() -> dict:
    return load_bundle()


# ----------------------------------------------------------------------------------------------
# session state
# ----------------------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("entries", [])  # [{"id", "name", "reads": [FastqRead]}]
ss.setdefault("results", [])  # [{"id", "name", "n_reads", "analysis": Analysis}]
ss.setdefault("phase", "idle")  # idle | ready | done
ss.setdefault("error", None)
ss.setdefault("next_id", 1)
ss.setdefault("uploader_n", 0)
ss.setdefault("page", 0)
ss.setdefault("busy", False)


def reset(entries: list) -> None:
    ss.entries = entries
    ss.results = []
    ss.phase = "ready" if entries else "idle"
    ss.page = 0


def remove_entry(eid: int) -> None:
    reset([e for e in ss.entries if e["id"] != eid])


def clear_all() -> None:
    ss.error = None
    reset([])


def add_files(files) -> None:
    valid = [f for f in files if is_fastq_name(f.name)]
    problems: list[str] = []
    if len(valid) < len(files):
        problems.append(f"{len(files) - len(valid)} skipped (not a FASTQ file)")
    added = []
    for f in valid:
        try:
            reads = parse_fastq(f.getvalue(), f.name)
        except Exception:  # corrupt gzip etc.
            problems.append(f"{f.name} could not be read")
            continue
        if not reads:
            problems.append(f"{f.name} has no reads")
            continue
        added.append({"id": ss.next_id, "name": f.name, "reads": reads})
        ss.next_id += 1
    ss.error = " · ".join(problems) if problems else None
    if added:
        reset(ss.entries + added)


def file_status(a: Analysis) -> str:
    return "Needs Review" if a.n_used == 0 or a.top_score < REVIEW_THRESHOLD else "Classified"


# ----------------------------------------------------------------------------------------------
# header + intro (static)
# ----------------------------------------------------------------------------------------------
st.markdown(
    tw(
        f"""
<header class="border-b border-slate-200 bg-white">
<div class="mx-auto flex max-w-6xl items-center gap-3 px-8 py-4">
<div class="flex size-9 items-center justify-center rounded-lg bg-forest-600 text-white">{icon("frog")}</div>
<div class="flex items-baseline gap-3">
<h1 class="text-lg font-semibold tracking-tight text-slate-900">AmphiMatch</h1>
<span class="h-4 w-px self-center bg-slate-200"></span>
<p class="text-sm text-slate-500">Amphibian eDNA Classifier</p>
</div></div></header>"""
    ),
    unsafe_allow_html=True,
)

CARD = "rounded-xl border border-slate-200/80 bg-white shadow-[0_1px_2px_rgba(15,23,42,0.04)]"
STEP = "rounded-lg border border-slate-200 bg-slate-50/60 p-4"
BADGE = "flex size-6 items-center justify-center rounded-full bg-forest-50 text-xs font-semibold text-forest-600 ring-1 ring-forest-100"


def intro_html() -> str:
    steps = [
        ("Sample", "Samples collected across Alberta."),
        ("Sequence", "Environmental DNA is sequenced into FASTQ reads."),
        ("Predict", "Each file is matched to an amphibian species with an accuracy score."),
    ]
    sites = ["Kananaskis", "North of Cochrane", "Big Hill Springs", "Ducks Unlimited wetland, NE Calgary"]
    items = "".join(
        f'<li class="{STEP}"><span class="{BADGE}">{i + 1}</span>'
        f'<p class="mt-2.5 text-sm font-medium text-slate-900">{t}</p>'
        f'<p class="mt-1 text-xs leading-relaxed text-slate-500">{d}</p></li>'
        for i, (t, d) in enumerate(steps)
    )
    site_items = "".join(
        f'<li class="flex gap-1.5">{icon("pin", "mt-0.5 size-3 shrink-0 text-forest-500")}{escape(x)}</li>' for x in sites
    )
    return tw(
        f"""
<section class="{CARD} p-6">
<p class="text-xs font-medium uppercase tracking-wider text-forest-500">About</p>
<h2 class="mt-1.5 text-xl font-semibold tracking-tight text-slate-900">Identify Alberta amphibians from eDNA</h2>
<p class="mt-2 max-w-3xl text-sm leading-relaxed text-slate-600">AmphiMatch predicts which amphibian species are present at a site from the DNA they leave behind, with no need to capture or disturb animals.</p>
<ol class="mt-5 grid grid-cols-4 gap-4">{items}
<li class="{STEP}"><span class="{BADGE}">4</span>
<p class="mt-2.5 text-sm font-medium text-slate-900">Sampling sites</p>
<ul class="mt-1 space-y-1 text-xs leading-relaxed text-slate-500">{site_items}</ul></li>
</ol></section>"""
    )


def stat_card(label: str, ic: str, body: str) -> str:
    return (
        f'<section class="{CARD} flex flex-col p-5">'
        f'<div class="flex items-center gap-2 text-slate-500">{icon(ic, "size-4 text-forest-500")}'
        f'<span class="text-xs font-medium">{label}</span></div>'
        f'<div class="mt-3 flex-1">{body}</div></section>'
    )


def status_pill(status: str) -> str:
    review = status == "Needs Review"
    cls = (
        "bg-amber-50 text-amber-700 ring-1 ring-amber-200" if review else "bg-forest-50 text-forest-700 ring-1 ring-forest-100"
    )
    dot = "bg-amber-500" if review else "bg-forest-500"
    return (
        f'<span class="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium {cls}">'
        f'<span class="size-1.5 rounded-full {dot}"></span>{status}</span>'
    )


def summary_html(a: Analysis) -> str:
    low = a.n_used == 0 or a.top_score < REVIEW_THRESHOLD
    review_badge = (
        '<span class="rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">Needs Review</span>'
        if low
        else ""
    )
    length_range = (
        f'<span class="ml-2 text-xs font-normal tracking-normal text-slate-400" title="Shortest to longest read in this file">'
        f"{a.length_min}–{a.length_max}</span>"
        if a.length_min is not None and a.length_min != a.length_max
        else ""
    )
    bar = "bg-amber-500" if low else "bg-forest-500"
    cls_bg = "bg-amber-50 text-amber-600" if low else "bg-forest-50 text-forest-600"
    cards = [
        stat_card(
            "Predicted Species",
            "leaf",
            f'<p class="text-lg font-semibold leading-snug text-slate-900">{a.top_common}</p>'
            f'<p class="text-sm italic text-slate-500">{a.top_scientific}</p>',
        ),
        stat_card(
            "Strand Length",
            "ruler",
            f'<p class="text-3xl font-semibold tracking-tight text-slate-900">{a.length_mode if a.length_mode is not None else "—"}'
            f'<span class="ml-1 text-base font-medium text-slate-400">bp</span>{length_range}</p>',
        ),
        stat_card(
            "Prediction Accuracy",
            "gauge",
            f'<div class="flex items-center gap-2.5"><p class="text-3xl font-semibold tracking-tight text-slate-900">{a.top_score:.1f}%</p>{review_badge}</div>'
            f'<div class="mt-3 h-1.5 rounded-full bg-slate-100"><div class="h-full rounded-full {bar}" style="width:{a.top_score:.1f}%"></div></div>',
        ),
        stat_card(
            "Classification",
            "check",
            f'<div class="flex items-center gap-2"><span class="flex size-7 items-center justify-center rounded-full {cls_bg}">'
            f'{icon("alert" if low else "check", "size-4")}</span>'
            f'<p class="text-lg font-semibold leading-snug text-slate-900">{"Not classified" if low else "Classified"}</p></div>',
        ),
    ]
    return f'<div class="grid grid-cols-4 gap-4">{"".join(cards)}</div>'


def results_html(results: list[dict]) -> str:
    n = len(results)
    blocks = "".join(
        f'<div class="space-y-2.5"><div class="flex items-center gap-2 text-xs text-slate-500">'
        f'{icon("file", "size-4 text-forest-500")}'
        f'<span class="max-w-xl truncate font-mono text-sm text-slate-800" title="{escape(r["name"])}">{escape(r["name"])}</span>'
        f'<span>· {r["n_reads"]:,} reads · {r["analysis"].n_used:,} used</span></div>{summary_html(r["analysis"])}</div>'
        for r in results
    )
    return tw(
        f"""
<div class="space-y-5"><div class="flex items-end justify-between gap-4">
<h2 class="text-[15px] font-semibold tracking-tight text-slate-900">Results Overview</h2>
<span class="flex items-center gap-1.5 text-xs text-slate-500">{icon("check", "size-4 text-forest-500")}{n} {"file" if n == 1 else "files"} analyzed</span>
</div>{blocks}</div>"""
    )


def processing_html(file_count: int, read_count: int) -> str:
    return tw(
        f"""
<section class="{CARD} p-8"><div class="mx-auto max-w-md text-center">
<div class="mx-auto size-8 animate-spin rounded-full border-2 border-forest-100 border-t-forest-600"></div>
<p class="mt-4 text-sm font-medium text-slate-800">Classifying {read_count:,} reads from {file_count} {"file" if file_count == 1 else "files"}</p>
<p class="mt-1 text-xs text-slate-500">This only takes a moment.</p>
<div class="mt-5 h-1.5 overflow-hidden rounded-full bg-slate-100"><div class="h-full w-full origin-left animate-[fill_1.6s_ease-in-out_forwards] rounded-full bg-forest-500"></div></div>
</div></section>"""
    )


def empty_html() -> str:
    return tw(
        f"""
<section class="{CARD} px-6 py-14"><div class="mx-auto flex max-w-sm flex-col items-center text-center">
<div class="flex size-12 items-center justify-center rounded-full bg-slate-100 text-slate-400">{icon("frog", "size-6")}</div>
<p class="mt-4 text-sm font-medium text-slate-800">No results yet</p>
<p class="mt-1 text-xs text-slate-500">Upload a .fastq file and select Analyze File to see species predictions.</p>
</div></section>"""
    )


def to_csv(results: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    w.writerow(
        ["FASTQ Label", "Predicted Species", "Scientific Name", "Strand Length (bp)", "Prediction Accuracy (%)", "Status"]
        + ["Reads", "Reads Used", "Min Length (bp)", "Max Length (bp)"]
    )
    for r in results:
        a = r["analysis"]
        w.writerow(
            [r["name"], a.top_common, a.top_scientific, "" if a.length_mode is None else a.length_mode, f"{a.top_score:.1f}", file_status(a)]
            + [r["n_reads"], a.n_used, "" if a.length_min is None else a.length_min, "" if a.length_max is None else a.length_max]
        )
    return buf.getvalue().rstrip("\n")


# ----------------------------------------------------------------------------------------------
# page body
# ----------------------------------------------------------------------------------------------
busy = bool(ss.busy)
with st.container(key="main"):
    st.markdown(intro_html(), unsafe_allow_html=True)

    # ---- upload card -------------------------------------------------------------------------
    entries = ss.entries
    total_reads = sum(len(e["reads"]) for e in entries)
    analyze_clicked = False
    with st.container(key="upload_card"):
        st.markdown(
            tw(
                f"""
<div class="flex items-end justify-between gap-4"><h2 class="text-[15px] font-semibold tracking-tight text-slate-900">Upload FASTQ</h2></div>
<div class="am-drop mt-4 flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50/60 px-6 py-9 text-center transition-colors">
<div class="flex size-11 items-center justify-center rounded-full bg-forest-50 text-forest-600 ring-1 ring-forest-100">{icon("upload")}</div>
<p class="mt-3 text-sm font-medium text-slate-800">Drop a FASTQ file to identify the species</p>
<p class="mt-1 text-xs text-slate-400">Accepts .fastq, .fq, .fastq.gz, .fq.gz</p>
<p class="mt-2 text-xs text-slate-500">or <span class="font-medium text-forest-600 am-browse"{' style="opacity:.5"' if busy else ""}>browse files</span></p>
</div>"""
            ),
            unsafe_allow_html=True,
        )
        with st.container(key="uploader_wrap"):
            uploaded = st.file_uploader(
                "Upload FASTQ files",
                accept_multiple_files=True,
                key=f"uploader_{ss.uploader_n}",
                label_visibility="collapsed",
                disabled=busy,
            )
        if uploaded:
            add_files(uploaded)
            ss.uploader_n += 1
            st.rerun()

        if ss.error:
            st.markdown(
                tw(f'<p class="mt-3 flex items-center gap-2 text-xs text-amber-700">{icon("alert", "size-4")}{escape(ss.error)}</p>'),
                unsafe_allow_html=True,
            )

        if entries:
            with st.container(key="file_list"):
                for e in entries:
                    with st.container(key=f"file_{e['id']}"):
                        st.markdown(
                            tw(
                                f'<div class="flex min-w-0 items-center gap-3">{icon("file", "size-5 shrink-0 text-forest-600")}'
                                f'<div class="min-w-0 flex-1"><p class="truncate text-sm font-medium text-slate-800">{escape(e["name"])}</p>'
                                f'<p class="text-xs text-slate-500"><span class="font-medium text-slate-700">{len(e["reads"]):,}</span> reads</p></div></div>'
                            ),
                            unsafe_allow_html=True,
                        )
                        st.button(
                            "Remove", key=f"rm_{e['id']}", on_click=remove_entry, args=(e["id"],), help=f"Remove {e['name']}", disabled=busy
                        )

        with st.container(key="upload_foot"):
            if not entries:
                st.markdown(tw('<p class="text-xs text-slate-400">No files selected</p>'), unsafe_allow_html=True)
            else:
                nfiles = len(entries)
                with st.container(key="foot_left"):
                    st.markdown(
                        tw(
                            f'<p class="text-xs text-slate-500"><span class="font-medium text-slate-700">{nfiles}</span> '
                            f'{"file" if nfiles == 1 else "files"} · <span class="font-medium text-slate-700">{total_reads:,}</span> reads</p>'
                        ),
                        unsafe_allow_html=True,
                    )
                    st.button("Clear all", key="clear_all", on_click=clear_all, disabled=busy)
            analyze_clicked = st.button(
                "Analyzing…" if busy else ("Re-analyze" if ss.phase == "done" else "Analyze File"),
                key="analyze",
                type="primary",
                disabled=(not entries) or busy,
            )

    # ---- state area (processing / empty / results) ------------------------------------------
    area = st.container(key="state_area")
    if analyze_clicked and entries:
        ss.busy = True
        st.rerun()
    if busy:
        with area:
            st.markdown(processing_html(len(entries), total_reads), unsafe_allow_html=True)
            try:
                bundle = _bundle()
                out = []
                for e in entries:
                    a = analyze(e["reads"], bundle)
                    if a is not None:
                        out.append({"id": e["id"], "name": e["name"], "n_reads": len(e["reads"]), "analysis": a})
                ss.results = out
                ss.phase = "done"
                ss.page = 0
                if len(out) < len(entries):
                    ss.error = "Some files had no reads long enough to classify (at least 6 bases are needed)"
            finally:
                ss.busy = False
        st.rerun()

    with area:
        if ss.phase in ("idle", "ready") or not ss.results:
            st.markdown(empty_html(), unsafe_allow_html=True)
        else:
            results = ss.results
            st.markdown(results_html(results), unsafe_allow_html=True)

            # ---- predictions table ---------------------------------------------------------
            with st.container(key="table_card"):
                with st.container(key="table_head"):
                    st.markdown(
                        tw('<h2 class="text-[15px] font-semibold tracking-tight text-slate-900">Predictions</h2>'),
                        unsafe_allow_html=True,
                    )
                    with st.container(key="table_tools"):
                        with st.container(key="search_wrap"):
                            q = st.text_input(
                                "Search", key="q", placeholder="Search label, species, status", label_visibility="collapsed"
                            )
                        st.download_button(
                            "Download CSV",
                            data=to_csv(results),
                            file_name="amphimatch_predictions.csv",
                            mime="text/csv",
                            key="dl",
                            on_click="ignore",
                        )
                t = (q or "").strip().lower()
                rows = [
                    r
                    for r in results
                    if not t
                    or any(
                        t in v.lower()
                        for v in (r["name"], r["analysis"].top_common, r["analysis"].top_scientific, file_status(r["analysis"]))
                    )
                ]
                pages = max(1, -(-len(rows) // PAGE))
                cur = min(ss.page, pages - 1)
                sl = rows[cur * PAGE : cur * PAGE + PAGE]
                review_count = sum(file_status(r["analysis"]) == "Needs Review" for r in results)

                body = ""
                for r in sl:
                    a = r["analysis"]
                    status = file_status(a)
                    review = status == "Needs Review"
                    body += (
                        f'<tr class="hover:bg-slate-50/60"><td class="max-w-64 truncate px-6 py-3 font-mono text-xs text-slate-600" title="{escape(r["name"])}">{escape(r["name"])}</td>'
                        f'<td class="px-3 py-3"><span class="font-medium text-slate-800">{a.top_common}</span>'
                        f'<span class="ml-2 text-xs italic text-slate-400">{a.top_scientific}</span></td>'
                        f'<td class="px-3 py-3 text-right tabular-nums text-slate-700">{a.length_mode if a.length_mode is not None else "—"}</td>'
                        f'<td class="px-3 py-3"><div class="flex items-center gap-3"><div class="h-1.5 w-20 rounded-full bg-slate-100">'
                        f'<div class="h-full rounded-full {"bg-amber-500" if review else "bg-forest-500"}" style="width:{a.top_score:.1f}%"></div></div>'
                        f'<span class="w-12 tabular-nums {"font-medium text-amber-700" if review else "text-slate-700"}">{a.top_score:.1f}%</span></div></td>'
                        f'<td class="px-6 py-3">{status_pill(status)}</td></tr>'
                    )
                if not sl:
                    body = f'<tr><td colspan="5" class="px-6 py-10 text-center text-sm text-slate-500">No files match "{escape(q)}".</td></tr>'
                st.markdown(
                    tw(
                        f"""
<div class="overflow-x-auto"><table class="w-full text-left text-sm"><thead>
<tr class="border-y border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
<th class="px-6 py-2.5 font-medium">FASTQ Label</th><th class="px-3 py-2.5 font-medium">Predicted Species</th>
<th class="px-3 py-2.5 text-right font-medium">Strand Length (bp)</th><th class="px-3 py-2.5 font-medium">Prediction Accuracy</th>
<th class="px-6 py-2.5 font-medium">Status</th></tr></thead>
<tbody class="divide-y divide-slate-100">{body}</tbody></table></div>"""
                    ),
                    unsafe_allow_html=True,
                )
                with st.container(key="table_foot"):
                    first = 0 if not rows else cur * PAGE + 1
                    last = min(len(rows), cur * PAGE + PAGE)
                    review_note = f'<span class="ml-3 text-amber-700">{review_count} need review</span>' if review_count else ""
                    st.markdown(
                        tw(
                            f'<span class="text-xs text-slate-500">{first}–{last} of {len(rows):,} {"file" if len(rows) == 1 else "files"}{review_note}</span>'
                        ),
                        unsafe_allow_html=True,
                    )
                    if pages > 1:
                        with st.container(key="pager"):
                            if st.button("Previous", key="prev", disabled=cur == 0):
                                ss.page = cur - 1
                                st.rerun()
                            st.markdown(tw(f'<span class="px-2 text-xs tabular-nums text-slate-500">{cur + 1} / {pages}</span>'), unsafe_allow_html=True)
                            if st.button("Next", key="next", disabled=cur >= pages - 1):
                                ss.page = cur + 1
                                st.rerun()
