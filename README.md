# Successive Query Builder for Scopus

A Streamlit app implementing the complete procedure from Part A of Michael Fellmann, *Successive Query Building with Sensitivity Analysis* (2024): it builds each facet bottom-up with a threshold, then combines the facets with AND and runs a leave-one-out sensitivity analysis. Optional overlap diagrams show how the terms within a facet overlap.

## Run with Micromamba

```bash
micromamba create -f environment.yml
micromamba activate scopus-sensitivity
streamlit run app.py
```

Alternatively:

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The Micromamba environment uses Python 3.11, conda-forge for common packages, and PyPI for `eunoia[plotly]` (the new Python binding of the eulerr/Eunoia fitting engine). An Elsevier Scopus Search API key is required to execute counts. Enter it in the sidebar, or leave that field empty and set `SCOPUS_API_KEY` in the environment or in a `.env` file next to `app.py` (`SCOPUS_API_KEY=...`). A key typed in the sidebar always takes precedence; real environment variables take precedence over `.env`. No real requests are made while exploring the plan.

## What the app does

It runs the complete procedure from Part A of the paper in one go:

1. **Facets and terms (Step 1).** Enter each facet in its own card: a name, a field code (`TITLE-ABS-KEY`, `TITLE`, …) and one term per line. A line break inside a quoted phrase or `{…}` is joined back into one term, so `"foundation` + `model"` becomes `"foundation model"`; terms Scopus would still reject (unclosed quotes, unbalanced brackets, dangling operators) are listed before any request is sent. Restrictions such as `PUBYEAR > 2018 AND NOT DOCTYPE(cp)` go into a separate field and are appended to every query. A draft query can be imported: every pure, parenthesized OR group becomes a facet (terms inside an `AND NOT` operand are skipped).
2. **Build each facet (Step 2).** Each facet is counted **alone** (restrictions still apply):
   - a) every term is counted on its own. Terms with at least 10× the median hits of the other terms are flagged as possibly too broad. The top five records per term are shown for a quality check; they come from the same request as the count.
   - b/c) the search starts with the term that has the most hits. Every remaining term is tried with `OR`; a term increasing the hits by less than the threshold (relative to the current facet) is **discarded for good**, and the term producing the most hits is added. This repeats until every term is added or discarded. Each round is shown as a table.
3. **Combine and analyze sensitivity (Step 3).** The built facets are combined with `AND`, and each term is omitted once. Terms losing less than the threshold are marked for removal (red). A facet is never emptied, and if several terms are removed together, their combined loss is counted once more and a warning is shown if it exceeds the threshold. The **final query** is shown ready to copy.
4. **Documentation.** Download a Markdown protocol in the narrative style of Part C, plus a CSV of every counted query.
5. **Optional overlap diagram.** Inside each facet's result card (expander "Term overlap"), for 2–10 of its terms: an Euler diagram (2–3 terms) or an UpSet chart (4–10). It needs 2ⁿ−1 counts, so its own request estimate is shown before you start it. Every facet keeps its own diagram, so several can be open at the same time.

The run button shows an upper bound on the requests needed. The greedy step adapts as it goes, so fewer are usually needed. Counts are cached per credentials in the Streamlit session, so changing the threshold and re-running costs no new requests.

### Example (Part A of the paper)

Facet 1: `A, B, C, D`, facet 2: `E, F`. If C is subsumed by A ∪ D, Step 2 yields `(D OR A OR B)`. If A adds nothing inside the second facet, Step 3 removes it, and the final query is `(D OR B) AND (E OR F)`. `tests/test_query_building.py` reproduces this example with set semantics.

## Interpret the results correctly

Hit counts do not establish relevance, precision or recall. Use the record samples to check each term, and still check relevance by hand. Step 3 tests one term at a time; the combined check catches terms that are redundant only with each other. Different search engines interpret field codes, truncation and phrases differently (see Part B of the paper).

## API quotas and practical usage

Uses `GET https://api.elsevier.com/content/search/scopus` and reads the `opensearch:totalResults` field (plus the top five titles from the same response). Default published Search limits are **9 requests/second**, **20,000 requests/7 days**, but entitlement and key-specific limits can differ. The app defaults to **5 requests/second**, sends requests **serially**, and retries throttling (`429`) with backoff. Cached values may become stale if Scopus indexing changes; use **Clear cached result counts** to refresh.

Only your API request query strings and necessary header credentials are sent to Elsevier. API keys are entered via a masked widget and are not written to the project files; a key you choose to keep in `.env` is read but never displayed.

Sources:
- [Elsevier API settings and quotas](https://dev.elsevier.com/api_key_settings.html)
- [Elsevier Scopus Search API](https://dev.elsevier.com/documentation/SCOPUSSearchAPI.wadl)
- [Eunoia Python documentation](https://jolars.github.io/eunoia-py/)
- [Streamlit Plotly chart documentation](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart)

## Tests

```bash
python -m pytest -q
```

The unit tests use fake Scopus counts and a mocked Eunoia object; **the code has not been run against live Scopus credentials**. Confirm Elsevier entitlement and generated query validity with a small real-world query first.
