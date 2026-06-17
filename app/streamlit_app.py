"""Streamlit UI for the doctl model-evaluation harness.

The app reads persisted run artifacts (so a demo is instant and spends no credits)
and can also launch a fresh comparison: pick model A and B, pick the corpus subset
and concurrency, and run. It renders the two views the brief asks for -- scored
(against the gold set) and unscored (full corpus) -- plus per-run operational metrics.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.config import LABELS, MODELS, PRICING_AS_OF, DEFAULT_CONCURRENCY  # noqa: E402
from harness.metrics import UNPARSED  # noqa: E402
from harness.run import artifact_path, execute_comparison  # noqa: E402

DATA = ROOT / "data"
RUNS = DATA / "runs"

st.set_page_config(page_title="doctl model eval", layout="wide")


# ---------- data loading (cached) ----------
@st.cache_data
def load_corpus() -> dict[int, dict]:
    return {json.loads(l)["number"]: json.loads(l) for l in (DATA / "corpus.jsonl").open()}


@st.cache_data
def load_gold() -> dict[int, dict]:
    return {json.loads(l)["number"]: json.loads(l) for l in (DATA / "gold.jsonl").open()}


def list_run_artifacts() -> list[Path]:
    return sorted(RUNS.glob("run_*.json"))


@st.cache_data
def load_artifact(path_str: str, _mtime: float) -> dict:
    return json.loads(Path(path_str).read_text())


def model_label(mid: str) -> str:
    return f"{MODELS[mid].label} ({mid})" if mid in MODELS else mid


CORPUS, GOLD = load_corpus(), load_gold()


# ---------- sidebar: pick an artifact or run a new comparison ----------
st.sidebar.title("doctl model eval")
artifacts = list_run_artifacts()
labels = {p.name: p for p in artifacts}
default_idx = next((i for i, p in enumerate(artifacts)
                    if "gpt-oss-20b" in p.name and "llama" in p.name), 0)

choice = st.sidebar.selectbox(
    "Run artifact", list(labels), index=default_idx if artifacts else 0,
    help="Persisted comparison runs in data/runs/.") if artifacts else None

with st.sidebar.expander("▶ Run a new comparison", expanded=not artifacts):
    st.caption("Spends SI credits and needs SI_API_KEY in the environment.")
    ids = list(MODELS)
    a = st.selectbox("Model A", ids, index=ids.index("openai-gpt-oss-20b"),
                     format_func=model_label)
    b = st.selectbox("Model B", ids, index=ids.index("llama3.3-70b-instruct"),
                     format_func=model_label)
    subset = st.radio("Corpus subset", ["gold", "full"], horizontal=True,
                      help="gold = 135 labeled issues (fast/cheap); full = all 530.")
    conc = st.number_input("Concurrency", 1, 64, DEFAULT_CONCURRENCY,
                           help="Parallel in-flight requests (also set via $CONCURRENCY).")
    if st.button("Run comparison", type="primary", disabled=(a == b)):
        with st.spinner(f"Running {a} vs {b} over {subset} corpus…"):
            art = asyncio.run(execute_comparison([a, b], subset=subset, concurrency=int(conc),
                                                 progress=False))
            out = artifact_path([a, b])
            out.write_text(json.dumps(art, indent=2, ensure_ascii=False))
        st.success(f"Wrote {out.name}. Select it above.")
        st.cache_data.clear()
    if a == b:
        st.warning("Pick two different models.")

if not choice:
    st.info("No run artifacts yet. Use **Run a new comparison** in the sidebar.")
    st.stop()

art = load_artifact(str(labels[choice]), labels[choice].stat().st_mtime)
model_ids = list(art["models"])
cfg = art["config"]


# ---------- header + operational metrics ----------
st.title("doctl issue classification — model comparison")
st.caption(f"Artifact: `{choice}`  ·  generated {art['created_at'][:19]}Z  ·  "
           f"subset **{cfg['subset']}** ({cfg['n_issues']} issues)  ·  "
           f"concurrency **{cfg['concurrency']}**")

st.subheader("Operational metrics (per run)")
op_cols = st.columns(len(model_ids))
for col, mid in zip(op_cols, model_ids):
    ops = art["models"][mid]["ops"]
    with col:
        st.markdown(f"**{model_label(mid)}**")
        st.metric("Total cost", f"${ops['total_cost_usd']:.4f}")
        c1, c2 = st.columns(2)
        c1.metric(f"p50 latency @c{ops['concurrency']}", f"{ops['latency_p50_s']:.2f}s")
        c2.metric(f"p95 latency @c{ops['concurrency']}", f"{ops['latency_p95_s']:.2f}s")
        c3, c4 = st.columns(2)
        c3.metric("Wall-clock", f"{ops['wall_clock_s']:.1f}s")
        c4.metric("Throughput", f"{ops['throughput_rps']:.2f} rps")
        c5, c6 = st.columns(2)
        c5.metric("Failed calls", ops["n_failed"])
        c6.metric("Parse failures", ops["n_parse_failures"])
        errs = ops["error_breakdown"]
        st.caption("Errors by type: " + (", ".join(f"{k}={v}" for k, v in errs.items())
                                         if errs else "none"))

with st.expander("How cost is computed (traceable)"):
    st.markdown(f"`cost = prompt_tokens/1e6 × price_in + completion_tokens/1e6 × price_out` "
                f"— list prices as of {PRICING_AS_OF}, token counts from the API usage payload.")
    rows = []
    for mid in model_ids:
        ops = art["models"][mid]["ops"]
        spec = MODELS.get(mid)
        rows.append({
            "model": mid,
            "prompt_tokens": ops["total_prompt_tokens"],
            "completion_tokens": ops["total_completion_tokens"],
            "$/M in": spec.price_in if spec else None,
            "$/M out": spec.price_out if spec else None,
            "total_cost_$": round(ops["total_cost_usd"], 5),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ---------- helpers ----------
def preds(mid: str) -> dict[int, str | None]:
    return {r["number"]: r["label"] for r in art["models"][mid]["records"]}


def raws(mid: str) -> dict[int, str]:
    return {r["number"]: r["raw_output"] for r in art["models"][mid]["records"]}


def confusion_fig(scored: dict, title: str) -> go.Figure:
    z = scored["confusion_matrix"]
    labs = scored["confusion_labels"]
    fig = go.Figure(go.Heatmap(z=z, x=labs, y=labs, colorscale="Blues",
                               text=z, texttemplate="%{text}", showscale=False))
    fig.update_layout(title=title, xaxis_title="predicted", yaxis_title="true",
                      height=380, margin=dict(l=10, r=10, t=40, b=10))
    fig.update_yaxes(autorange="reversed")
    return fig


scored_tab, unscored_tab = st.tabs(["📊 Scored (vs ground truth)", "🔍 Unscored (full corpus)"])

# ---------- scored view ----------
with scored_tab:
    if not all("scored" in art["models"][m] for m in model_ids):
        st.info("This run has no gold-scored subset.")
    else:
        cols = st.columns(len(model_ids))
        for col, mid in zip(cols, model_ids):
            s = art["models"][mid]["scored"]
            with col:
                st.markdown(f"**{model_label(mid)}**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Accuracy", f"{s['accuracy']:.1%}")
                m2.metric("Macro-F1", f"{s['macro_f1']:.3f}")
                cpc = s["cost_per_correct_usd"]
                m3.metric("$/1k correct", f"${cpc*1000:.3f}" if cpc else "n/a")
                st.caption(f"scored on {s['n_scored']} gold issues · "
                           f"{s['n_correct']} correct · {s['n_unparsed']} unparsed")

        st.markdown("##### Per-class precision / recall / F1 (support from gold)")
        rows = []
        for cls in LABELS:
            row = {"class": cls, "support": art["models"][model_ids[0]]["scored"]["per_class"][cls]["support"]}
            for mid in model_ids:
                pc = art["models"][mid]["scored"]["per_class"][cls]
                tag = mid.split("-")[0][:8]
                row[f"P·{tag}"] = round(pc["precision"], 2)
                row[f"R·{tag}"] = round(pc["recall"], 2)
                row[f"F1·{tag}"] = round(pc["f1"], 2)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        st.markdown("##### Confusion matrices")
        cm_cols = st.columns(len(model_ids))
        for col, mid in zip(cm_cols, model_ids):
            with col:
                st.plotly_chart(confusion_fig(art["models"][mid]["scored"], model_label(mid)),
                                use_container_width=True)

        st.markdown("##### Disagreements on gold issues (ground truth visible)")
        pa, pb = preds(model_ids[0]), preds(model_ids[1])
        ra, rb = raws(model_ids[0]), raws(model_ids[1])
        dis = []
        for n, grow in GOLD.items():
            if n in pa and n in pb and pa[n] != pb[n]:
                dis.append({"#": n, "gold": grow["gold_label"],
                            model_ids[0].split("-")[0][:10]: pa[n] or "—",
                            model_ids[1].split("-")[0][:10]: pb[n] or "—",
                            "A correct": pa[n] == grow["gold_label"],
                            "B correct": pb[n] == grow["gold_label"],
                            "title": grow["title"][:70]})
        st.caption(f"{len(dis)} gold issues where the two models disagree.")
        if dis:
            st.dataframe(pd.DataFrame(dis), hide_index=True, use_container_width=True)
            pick = st.selectbox("Inspect issue", [d["#"] for d in dis], key="scored_pick")
            iss = CORPUS.get(pick, {})
            st.markdown(f"**#{pick} — {iss.get('title','')}**  ·  gold = "
                        f"`{GOLD[pick]['gold_label']}`  ·  [open on GitHub]({iss.get('html_url','')})")
            ca, cb = st.columns(2)
            ca.markdown(f"`{model_ids[0]}` → **{pa[pick]}**"); ca.code(ra[pick] or "", language="json")
            cb.markdown(f"`{model_ids[1]}` → **{pb[pick]}**"); cb.code(rb[pick] or "", language="json")
            st.text_area("Issue body", (iss.get("body") or "")[:4000], height=200)

# ---------- unscored view ----------
with unscored_tab:
    pa, pb = preds(model_ids[0]), preds(model_ids[1])
    ra, rb = raws(model_ids[0]), raws(model_ids[1])
    common = [n for n in pa if n in pb]
    agree = art.get("agreement", {})

    h1, h2, h3 = st.columns(3)
    h1.metric("Agreement rate (full corpus)", f"{agree.get('agreement_rate', 0):.1%}",
              help="Share of issues where both models output the same label.")
    h2.metric("Issues compared", agree.get("n_compared", len(common)))
    h3.metric("Disagreements", len(agree.get("disagreements", [])))

    st.markdown("##### Per-class distribution of suggestions")
    dist_rows = []
    for cls in list(LABELS) + [UNPARSED]:
        row = {"class": cls}
        for mid in model_ids:
            row[mid.split("-")[0][:12]] = art["models"][mid]["distribution"].get(cls, 0)
        dist_rows.append(row)
    ddf = pd.DataFrame(dist_rows).set_index("class")
    st.bar_chart(ddf)

    st.markdown("##### All suggestions")
    only_disagree = st.checkbox("Show disagreements only", value=False)
    cls_filter = st.multiselect("Filter by either model's label", list(LABELS))
    table = []
    for n in common:
        la, lb = pa[n], pb[n]
        if only_disagree and la == lb:
            continue
        if cls_filter and la not in cls_filter and lb not in cls_filter:
            continue
        table.append({"#": n, "title": (CORPUS.get(n, {}).get("title") or "")[:70],
                      model_ids[0].split("-")[0][:10]: la or "—",
                      model_ids[1].split("-")[0][:10]: lb or "—",
                      "agree": la == lb, "in_gold": n in GOLD})
    st.caption(f"{len(table)} issues shown.")
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True, height=320)

    if table:
        pick = st.selectbox("Inspect raw output for issue", [t["#"] for t in table], key="uns_pick")
        iss = CORPUS.get(pick, {})
        st.markdown(f"**#{pick} — {iss.get('title','')}**  ·  "
                    f"[open on GitHub]({iss.get('html_url','')})"
                    + (f"  ·  gold = `{GOLD[pick]['gold_label']}`" if pick in GOLD else ""))
        ca, cb = st.columns(2)
        ca.markdown(f"`{model_ids[0]}` → **{pa[pick]}**"); ca.code(ra[pick] or "", language="json")
        cb.markdown(f"`{model_ids[1]}` → **{pb[pick]}**"); cb.code(rb[pick] or "", language="json")
        st.text_area("Issue body", (iss.get("body") or "")[:4000], height=200)
