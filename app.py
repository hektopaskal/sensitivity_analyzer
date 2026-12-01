"""Streamlit front end: successive query building with sensitivity analysis (Fellmann 2024, Part A)."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import pandas as pd
import requests
import streamlit as st

from query_building import (
    ADDED, BROAD_FACTOR, DISCARDED, MAX_OVERLAP_TERMS, Facet, build_facet, compose_query,
    facet_clause, facet_selection, overlap_queries, parse_terms, sensitivity, term_problem,
    upper_bound_requests,
)
from scopus_sensitivity import (
    QuerySyntaxError, ScopusClient, credential_namespace, estimate_seconds, exclusive_regions,
    find_or_groups, format_duration, normalized_query, plan_requests,
)
from visualizations import euler_figure, upset_figure

FIELDS = ['TITLE-ABS-KEY', 'TITLE-ABS', 'TITLE', 'ABS', 'KEY', 'AUTHKEY', 'ALL', '']
DEFAULT_LATENCY = 0.8
EXAMPLE_FACETS = [
    ('Data science', 'TITLE-ABS-KEY', '"data science"\n"machine learning"\n"data analytics"'),
    ('Hospital', 'TITLE-ABS-KEY', 'hospital\nclinic'),
]

# Log every Scopus request to the terminal running `streamlit run`.
if not logging.getLogger('scopus').handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    logging.getLogger('scopus').addHandler(_handler)
    logging.getLogger('scopus').setLevel(logging.INFO)

def load_dotenv(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines into os.environ, never overriding real env vars."""
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.removeprefix('export ').split('=', 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


load_dotenv(Path(__file__).with_name('.env'))

st.set_page_config(page_title='Successive Query Builder', layout='wide')

state = st.session_state
for key, default in [('count_cache', {}), ('results_cache', {}), ('last_quotas', {}),
                     ('observed_latency', None), ('facet_ids', []), ('next_facet_id', 0)]:
    if key not in state:
        state[key] = default


def add_facet(name: str = '', field: str = 'TITLE-ABS-KEY', terms: str = '') -> None:
    fid = state.next_facet_id
    state.next_facet_id += 1
    state.facet_ids.append(fid)
    state[f'name_{fid}'] = name or f'Facet {len(state.facet_ids)}'
    state[f'field_{fid}'] = field if field in FIELDS else 'TITLE-ABS-KEY'
    state[f'terms_{fid}'] = terms


def remove_facet(fid: int) -> None:
    state.facet_ids.remove(fid)


if not state.facet_ids:
    for example in EXAMPLE_FACETS:
        add_facet(*example)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('Scopus access')
    form_key = st.text_input('Elsevier API key', type='password',
                             help='Leave empty to use SCOPUS_API_KEY from the environment or .env.')
    api_key = form_key.strip() or os.environ.get('SCOPUS_API_KEY', '').strip()
    if api_key and not form_key.strip():
        st.caption('Using SCOPUS_API_KEY from the environment / .env.')
    insttoken = st.text_input('Institution token (optional)', type='password')
    st.header('Method')
    threshold = st.slider('Threshold (%)', 0.5, 15.0, 5.0, 0.5,
                          help='Step 2: a term is added only if it increases the hits by at least '
                               'this much. Step 3: a term is a removal candidate if omitting it '
                               'loses less than this. The paper suggests 2–5 %.')
    with st.expander('Advanced'):
        rps = st.slider('Maximum requests / second', 1, 9, 5)
        if st.button('Clear cached counts'):
            for key in ('count_cache', 'results_cache', 'last_quotas'):
                state[key] = {}
            state.pop('run', None)
            state.pop('overlaps', None)
            st.rerun()
    namespace = credential_namespace(api_key, insttoken) if api_key.strip() else None
    quota = state.last_quotas.get(namespace) if namespace else None
    if quota:
        st.caption(f"Weekly quota: {quota.get('remaining', '?')} of {quota.get('limit', '?')} "
                   'requests left (last reported).')
        try:
            reset = datetime.fromtimestamp(int(quota['reset']), tz=timezone.utc)
            st.caption(f'Quota resets {reset:%Y-%m-%d %H:%M} UTC.')
        except (KeyError, TypeError, ValueError, OverflowError):
            pass

st.title('Query Builder with Sensitivity Analysis')
st.caption('Successive query building with sensitivity analysis (Fellmann 2024, Part A) '
           'using Scopus result counts.')

# ---------------------------------------------------------------- step 1
st.subheader('1 · Facet Construction')
with st.expander('Import facets from a draft query'):
    draft = st.text_area('Draft Scopus query', height=90,
                         placeholder='TITLE-ABS-KEY((A OR B OR C) AND (E OR F)) AND PUBYEAR > 2018')
    if st.button('Import', disabled=not draft.strip()):
        try:
            groups = find_or_groups(draft)
        except QuerySyntaxError as exc:
            st.error(f'Query parsing problem: {exc}')
            groups = None
        if groups == []:
            st.error('No OR groups found. Each facet must be a parenthesized OR group.')
        elif groups:
            state.facet_ids = []
            for k, group in enumerate(groups, 1):
                add_facet(f'Facet {k}', group.field, '\n'.join(' '.join(t.split()) for t in group.terms))
            st.rerun()
    st.caption('Every pure OR group becomes one facet. Restrictions such as PUBYEAR or AND NOT '
               'clauses are not imported; enter them below.')

facets: list[Facet] = []
columns = st.columns(min(3, max(1, len(state.facet_ids))))
for k, fid in enumerate(list(state.facet_ids)):
    with columns[k % len(columns)].container(border=True):
        name_col, field_col, remove_col = st.columns([5, 4, 1], vertical_alignment='bottom')
        name = name_col.text_input('Facet', key=f'name_{fid}')
        field = field_col.selectbox('Field', FIELDS, key=f'field_{fid}',
                                    format_func=lambda f: f or '(no field code)')
        remove_col.button('✕', key=f'remove_{fid}', help='Remove facet',
                          on_click=remove_facet, args=(fid,), disabled=len(state.facet_ids) == 1)
        terms = parse_terms(st.text_area('Terms (one per line)', key=f'terms_{fid}', height=150))
        facets.append(Facet(name.strip() or f'Facet {k + 1}', field, terms))
st.button('＋ Add facet', on_click=add_facet)
filters = st.text_input('Additional restrictions (appended with AND)',
                        placeholder='PUBYEAR > 2018 AND NOT DOCTYPE(cp)')

empty = [f.name for f in facets if not f.terms]
if empty:
    st.warning('Facets without terms: ' + ', '.join(empty))
    st.stop()

invalid = [f'{f.name}: `{t}` ({term_problem(t)})' for f in facets for t in f.terms if term_problem(t)]
if invalid:
    st.error('Scopus would reject these terms (one term per line; a quoted phrase must stay '
             'on one line):\n\n' + '\n'.join(f'- {x}' for x in invalid))
    st.stop()

initial_query = compose_query(facets, tuple(f.terms for f in facets), filters)
st.code(initial_query, language=None, wrap_lines=True)
latency = state.observed_latency or DEFAULT_LATENCY
bound = upper_bound_requests(facets)
st.caption(f'At most {bound:,} Scopus requests (fewer in practice: discarded terms are not '
           f'retested and cached counts are free) · ≤ {format_duration(estimate_seconds(bound, rps, latency))}.')
if quota:
    try:
        if int(quota['remaining']) < bound:
            st.warning('The worst case exceeds the last reported remaining quota.')
    except (KeyError, TypeError, ValueError):
        pass

# Facet names are labels only; renaming a facet keeps the results.
signature = (tuple((f.field, f.terms) for f in facets), filters.strip(), threshold, namespace)

if st.button('Run successive query building', type='primary', disabled=not api_key.strip(),
             help=None if api_key.strip() else 'Enter an Elsevier API key in the sidebar or set SCOPUS_API_KEY in .env.'):
    durations: list[float] = []
    log: list[dict] = []
    stage = ['Starting']
    progress_ui = st.progress(0.0, text='Starting…')

    def show_progress() -> None:
        progress_ui.progress(min(1.0, len(log) / bound),
                             text=f'{stage[0]} · {len(durations)} new requests')

    def on_request(elapsed: float, _query: str) -> None:
        durations.append(elapsed)

    client = ScopusClient(api_key, insttoken, rps, cache=state.count_cache,
                          results_cache=state.results_cache, on_request=on_request)

    def counter(step: str, facet_name: str):
        def count(selection) -> int:
            query = compose_query(facets, selection, filters)
            hits = client.count(query)
            log.append({'Step': step, 'Facet': facet_name, 'Query': query, 'Hits': hits})
            show_progress()
            return hits
        return count

    try:
        step2 = []
        for i, facet in enumerate(facets):
            count = counter('2 · build facet', facet.name)

            def on_event(message: str, name: str = facet.name) -> None:
                stage[0] = f'Step 2 – {name}: {message}'
                show_progress()

            step2.append(build_facet(facet.terms,
                                     lambda ts, i=i, count=count: count(facet_selection(len(facets), i, ts)),
                                     threshold, on_event))
        stage[0] = 'Step 3 – sensitivity analysis'
        step3 = sensitivity(tuple(r.final_terms for r in step2),
                            counter('3 · sensitivity', ''), threshold)
        state.run = {'signature': signature, 'step2': step2, 'step3': step3, 'log': log}
    except (RuntimeError, requests.RequestException, ValueError) as exc:
        st.error(f'Scopus request failed: {exc}')
        if log:
            st.caption(f'Last successful query: {log[-1]["Query"]}')
        st.caption('Completed counts stay cached, so a re-run continues where this one stopped.')
    finally:
        progress_ui.empty()
        if client.last_quota:
            state.last_quotas[namespace] = client.last_quota
        if durations:
            state.observed_latency = median(durations)

run = state.get('run')
if not run or run['signature'] != signature:
    st.info('Define the facets, then run the procedure. Results appear here.')
    st.stop()

step2, step3 = run['step2'], run['step3']


def facet_query(i: int, terms) -> str:
    return compose_query(facets, facet_selection(len(facets), i, tuple(terms)), filters)


def fmt_pct(value) -> str:
    return '–' if value is None else f'{value:+.1f} %'


def overlap_panel(i: int, facet: Facet) -> None:
    """Optional term-overlap diagram of one facet; each facet keeps its own result."""
    fid = state.facet_ids[i]
    overlaps = state.setdefault('overlaps', {})
    chosen = st.multiselect(f'Terms (2–{MAX_OVERLAP_TERMS})', facet.terms,
                            default=list(facet.terms[:3]), key=f'overlap_terms_{fid}',
                            help='n terms need 2ⁿ−1 counts; fewer terms are much cheaper.')
    if not 2 <= len(chosen) <= MAX_OVERLAP_TERMS:
        st.caption(f'Select 2–{MAX_OVERLAP_TERMS} terms.')
        return
    terms = tuple(t for t in facet.terms if t in chosen)
    queries = overlap_queries(facet, terms, filters)
    plan = plan_requests(queries.values(), state.count_cache, namespace)
    st.caption(f"{plan['unique']:,} counts, {plan['missing']:,} new requests · "
               f"≈ {format_duration(estimate_seconds(plan['missing'], rps, latency))}")
    overlap_signature = (facet.field, terms, filters.strip(), namespace)
    if st.button('Compute overlap', key=f'overlap_run_{fid}', disabled=not api_key.strip()):
        client = ScopusClient(api_key, insttoken, rps, cache=state.count_cache,
                              results_cache=state.results_cache)
        try:
            with st.spinner('Retrieving counts…'):
                overlaps[fid] = {'signature': overlap_signature,
                                 'inclusive': {k: client.count(q) for k, q in queries.items()}}
        except (RuntimeError, requests.RequestException, ValueError) as exc:
            st.error(f'Scopus request failed: {exc}')
        if client.last_quota:
            state.last_quotas[namespace] = client.last_quota
    overlap = overlaps.get(fid)
    if not overlap or overlap['signature'] != overlap_signature:
        return
    inclusive = overlap['inclusive']
    exclusive = exclusive_regions(inclusive)
    st.markdown(' · '.join(f'**{chr(65 + k)}** = `{t}`' for k, t in enumerate(terms)))
    if any(v < 0 for v in exclusive.values()):
        st.error('Negative regions: Scopus counts changed during the run or do not follow '
                 'set semantics. The diagram is suppressed.')
        return
    try:
        if len(terms) <= 3:
            fig, fit_error = euler_figure(inclusive)
            st.plotly_chart(fig, width='stretch', key=f'overlap_chart_{fid}')
            st.caption(f'Approximate areas (fit error {fit_error:.3g}); counts are exact.')
        else:
            fig, _ = upset_figure(inclusive)
            st.plotly_chart(fig, width='stretch', key=f'overlap_chart_{fid}')
    except (ImportError, RuntimeError, ValueError, AttributeError) as exc:
        st.error(f'Cannot render this diagram: {exc}')
    st.dataframe(pd.DataFrame([
        {'Intersection': k, 'Inclusive hits': inclusive[k], 'Exact region': exclusive[k]}
        for k in inclusive]), hide_index=True, width='stretch')


# ---------------------------------------------------------------- step 2

for i, (facet, result) in enumerate(zip(facets, step2)):
    with st.container(border=True):
        head, kept, hits = st.columns([3, 1, 1])
        head.markdown(f'#### {facet.name}')
        kept.metric('Terms kept', f'{len(result.final_terms)} / {len(facet.terms)}')
        hits.metric('Facet hits', f'{result.final_hits:,}')

        outcome = {result.final_terms[0]: 'start term'}
        for r, rnd in enumerate(result.rounds, 1):
            for trial in rnd.trials:
                if trial.decision == ADDED:
                    outcome[trial.term] = f'added in round {r} ({fmt_pct(trial.gain_pct)})'
                elif trial.decision == DISCARDED:
                    outcome[trial.term] = f'discarded in round {r} ({fmt_pct(trial.gain_pct)})'
        singles = pd.DataFrame([{
            'Term': term,
            'Hits alone': hits_alone,
            'Outcome': outcome.get(term, ''),
            'Note': (f'⚠ ≥ {BROAD_FACTOR}× the other terms – consider refining'
                     if term in result.broad_terms else ''),
        } for term, hits_alone in sorted(result.single_counts.items(), key=lambda th: -th[1])])

        def shade(row: pd.Series) -> list[str]:
            style = 'color: #8a8f98; text-decoration: line-through' \
                if row['Outcome'].startswith('discarded') else ''
            return [style if c == 'Term' else '' for c in row.index]

        st.dataframe(singles.style.apply(shade, axis=1), hide_index=True,
                     width='stretch',
                     column_config={'Hits alone': st.column_config.NumberColumn(format='%d')})

        with st.expander(f'Building rounds ({len(result.rounds)})'):
            for r, rnd in enumerate(result.rounds, 1):
                st.markdown(f"**Round {r}** · base `{' OR '.join(rnd.base_terms)}` "
                            f'= {rnd.base_hits:,} hits')
                st.dataframe(pd.DataFrame([{
                    '+ Term': t.term, 'Hits': t.hits, 'Increase': fmt_pct(t.gain_pct),
                    'Decision': {ADDED: '✅ added', DISCARDED: f'❌ < {threshold:g} %'}.get(
                        t.decision, f'✓ ≥ {threshold:g} %'),
                } for t in rnd.trials]), hide_index=True, width='stretch')
            if not result.rounds:
                st.caption('Only one term – nothing to add.')

        with st.expander('Top results per term (quality check)'):
            st.caption('Check whether each term retrieves what you expect.')
            for term in facet.terms:
                records = state.results_cache.get((namespace, normalized_query(facet_query(i, (term,)))), [])
                st.markdown(f'**{term}** – {result.single_counts[term]:,} hits')
                if records:
                    st.markdown('\n'.join(
                        f"- {rec['title']} · *{rec['source']}* {rec['year']}" for rec in records))
                else:
                    st.caption('No records available.')

        with st.expander('Term overlap (optional, additional requests)'):
            overlap_panel(i, facet)

        st.code(facet_clause(facet.field, result.final_terms), language=None, wrap_lines=True)

# ---------------------------------------------------------------- step 3
st.subheader('2 · Sensitivity Analysis')

combined, final, change = st.columns(3)
combined.metric('Combined query hits', f'{step3.hits:,}')
final.metric('Final query hits', f'{step3.final_hits:,}')
removed = sum(len(a) - len(b) for a, b in zip(step3.selection, step3.final_selection))
change.metric('Terms removed', removed)

rows = []
for test in step3.tests:
    if test.hits_without is None:
        recommendation = 'only term of facet'
    elif test.loss_pct is None:
        recommendation = 'combined query has no hits'
    elif test.lost < 0:
        recommendation = 'review: hits increased'
    elif test.term not in step3.final_selection[test.facet]:
        recommendation = 'remove'
    elif test.candidate:
        recommendation = 'keep (last candidate of facet)'
    else:
        recommendation = 'keep'
    rows.append({'Facet': facets[test.facet].name, 'Term': test.term,
                 'Hits without term': test.hits_without, 'Hits lost': test.lost,
                 'Loss': None if test.loss_pct is None else round(test.loss_pct, 1),
                 'Recommendation': recommendation})
sensitivity_table = pd.DataFrame(rows)


def emphasize(row: pd.Series) -> list[str]:
    style = 'background-color: #ffd9dc; color: #86131d' if row['Recommendation'] == 'remove' else ''
    return [style] * len(row)


st.dataframe(sensitivity_table.style.apply(emphasize, axis=1), hide_index=True,
             width='stretch',
             column_config={'Hits without term': st.column_config.NumberColumn(format='%d'),
                            'Hits lost': st.column_config.NumberColumn(format='%d'),
                            'Loss': st.column_config.NumberColumn('Loss (%)', format='%.1f')})

if step3.combined_warning:
    st.warning(f'Each candidate alone loses < {threshold:g} %, but removing them together loses '
               f'{100 * (step3.hits - step3.final_hits) / step3.hits:.1f} %. '
               'Keep at least one of them.')
elif not removed:
    st.success('No term can be omitted: the query is concise.')

final_query = compose_query(facets, step3.final_selection, filters)
st.markdown('**Final query**')
st.code(final_query, language=None, wrap_lines=True)


def protocol_markdown() -> str:
    lines = ['# Query construction protocol', '',
             f'Threshold: {threshold:g} %. Restrictions: {filters.strip() or "none"}.', '']
    for facet, result in zip(facets, step2):
        lines += [f'## Facet: {facet.name}', '', '### Each term alone', '']
        lines += [f'- {hits:,} `{term}`' for term, hits in
                  sorted(result.single_counts.items(), key=lambda th: -th[1])]
        for r, rnd in enumerate(result.rounds, 1):
            lines += ['', f"### Round {r}: base `{' OR '.join(rnd.base_terms)}` ({rnd.base_hits:,})", '']
            lines += [f'- {t.hits:,} + `{t.term}` ({fmt_pct(t.gain_pct)}) – {t.decision}'
                      for t in rnd.trials]
        lines += ['', f'Result: `{facet_clause(facet.field, result.final_terms)}` '
                      f'({result.final_hits:,} hits)', '']
    lines += ['## Sensitivity analysis', '', f'Combined query: {step3.hits:,} hits', '']
    lines += [f"- {r['Facet']} / `{r['Term']}`: "
              + ('only term' if r['Hits lost'] is None else
                 f"{r['Hits lost']:,} lost ({r['Loss']} %)") + f" – {r['Recommendation']}"
              for r in rows]
    lines += ['', f'## Final query ({step3.final_hits:,} hits)', '', '```', final_query, '```', '']
    return '\n'.join(lines)


left, right = st.columns(2)
left.download_button('Download protocol (Markdown)', protocol_markdown().encode('utf-8'),
                     file_name='query_protocol.md', mime='text/markdown',
                     width='stretch')
right.download_button('Download all counted queries (CSV)',
                      pd.DataFrame(run['log']).to_csv(index=False).encode('utf-8-sig'),
                      file_name='query_counts.csv', mime='text/csv', width='stretch')