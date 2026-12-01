"""Successive query building with sensitivity analysis (Fellmann 2024, Part A).

Step 2 builds every facet bottom-up: count each term alone, start with the term
producing the most hits, and greedily append further terms with OR as long as
they increase the hits by at least the threshold. Step 3 combines the facets
with AND and checks for each term whether it can be omitted without a
substantial loss of hits.

All functions are independent of Scopus: they receive a count callable, so
they can be tested with set semantics and reused with any search engine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from statistics import median
from typing import Callable

Terms = tuple[str, ...]
Selection = tuple[Terms, ...]      # terms per facet; an empty tuple omits the facet

BROAD_FACTOR = 10                  # "an order of magnitude larger than all other terms"
MAX_OVERLAP_TERMS = 10

ADDED, OK, DISCARDED = 'added', 'ok', 'discarded'


@dataclass(frozen=True)
class Facet:
    name: str
    field: str
    terms: Terms


@dataclass(frozen=True)
class Trial:
    term: str
    hits: int
    gain_pct: float | None         # None if the base query has zero hits
    decision: str                  # ADDED, OK (above threshold) or DISCARDED


@dataclass(frozen=True)
class Round:
    base_terms: Terms
    base_hits: int
    trials: tuple[Trial, ...]


@dataclass(frozen=True)
class FacetResult:
    single_counts: dict[str, int]
    broad_terms: tuple[str, ...]
    rounds: tuple[Round, ...]
    final_terms: Terms
    final_hits: int

    @property
    def discarded(self) -> Terms:
        return tuple(t for t in self.single_counts if t not in self.final_terms)


@dataclass(frozen=True)
class RemovalTest:
    facet: int
    term: str
    hits_without: int | None       # None: only term of its facet, not removable
    lost: int | None
    loss_pct: float | None
    candidate: bool


@dataclass(frozen=True)
class SensitivityResult:
    selection: Selection
    hits: int
    tests: tuple[RemovalTest, ...]
    final_selection: Selection
    final_hits: int
    combined_warning: bool


def facet_clause(field_code: str, terms: Terms) -> str:
    inner = ' OR '.join(terms)
    return f'{field_code}({inner})' if field_code else f'({inner})'


PUBYEAR_COMPARISON = re.compile(r'\bPUBYEAR\s*(>=|<=|=>|=<|[<>=])\s*(\d{4})\b', re.IGNORECASE)


def _pubyear(match: re.Match) -> str:
    op, year = match.group(1), int(match.group(2))
    if op in ('>=', '=>'):
        op, year = '>', year - 1
    elif op in ('<=', '=<'):
        op, year = '<', year + 1
    return f'PUBYEAR {op} {year}'


def normalize_filters(filters: str) -> str:
    """Rewrite PUBYEAR comparisons into the only form Scopus accepts.

    Scopus answers "Error translating query" for PUBYEAR>2022 (needs spaces)
    and for >= / <= (unsupported): PUBYEAR >= 2023 becomes PUBYEAR > 2022.
    """
    return PUBYEAR_COMPARISON.sub(_pubyear, filters.strip())


def compose_query(facets: list[Facet], selection: Selection, filters: str = '') -> str:
    """Join the selected terms of every facet with AND and append the filters."""
    clauses = [facet_clause(f.field, terms) for f, terms in zip(facets, selection) if terms]
    if filters.strip():
        clauses.append(normalize_filters(filters))
    return ' AND '.join(clauses)


def facet_selection(n_facets: int, index: int, terms: Terms) -> Selection:
    """Selection containing only one facet, for counting it alone (Step 2)."""
    return tuple(tuple(terms) if i == index else () for i in range(n_facets))


def broad_terms(single_counts: dict[str, int]) -> tuple[str, ...]:
    """Terms with at least BROAD_FACTOR times the median hits of the other terms."""
    flagged = []
    for term, hits in single_counts.items():
        others = [h for t, h in single_counts.items() if t != term]
        if others and hits > 0 and hits >= BROAD_FACTOR * median(others):
            flagged.append(term)
    return tuple(flagged)


def gain_pct(base_hits: int, hits: int) -> float | None:
    return 100 * (hits - base_hits) / base_hits if base_hits else None


def build_facet(terms: Terms, count: Callable[[Terms], int], threshold: float,
                on_event: Callable[[str], None] | None = None) -> FacetResult:
    """Step 2: bottom-up construction of one facet with greedy OR additions.

    A candidate whose addition increases the hits by less than `threshold`
    percent is discarded for good. Of the remaining candidates, the one
    producing the most hits is added, and the procedure repeats.
    """
    if not terms:
        raise ValueError('A facet needs at least one term')
    notify = on_event or (lambda _msg: None)
    notify('counting each term alone')
    single = {t: count((t,)) for t in terms}
    order = {t: i for i, t in enumerate(terms)}

    def rank(term: str, hits: int) -> tuple:
        return (-hits, -single[term], order[term])

    current = (min(terms, key=lambda t: rank(t, single[t])),)
    current_hits = single[current[0]]
    remaining = [t for t in terms if t not in current]
    rounds = []
    while remaining:
        notify(f'round {len(rounds) + 1}: testing {len(remaining)} additions')
        tried = [(t, count(current + (t,))) for t in remaining]
        accepted = []
        for term, hits in tried:
            gain = gain_pct(current_hits, hits)
            above = hits > current_hits if gain is None else gain >= threshold
            if above:
                accepted.append((term, hits))
        best = min(accepted, key=lambda th: rank(*th))[0] if accepted else None
        accepted_terms = {t for t, _ in accepted}
        trials = tuple(
            Trial(t, h, gain_pct(current_hits, h),
                  ADDED if t == best else OK if t in accepted_terms else DISCARDED)
            for t, h in sorted(tried, key=lambda th: rank(*th))
        )
        rounds.append(Round(current, current_hits, trials))
        if best is None:
            break
        current += (best,)
        current_hits = next(h for t, h in tried if t == best)
        remaining = [t for t in remaining if t in accepted_terms and t != best]
    return FacetResult(single, broad_terms(single), tuple(rounds), current, current_hits)


def sensitivity(selection: Selection, count: Callable[[Selection], int],
                threshold: float) -> SensitivityResult:
    """Step 3: omit one term at a time from the combined query.

    A term is a removal candidate if omitting it loses less than `threshold`
    percent of the hits. At least one term per facet is always kept; if
    several candidates are removed together, their combined effect is counted.
    """
    hits = count(selection)
    tests = []
    for i, terms in enumerate(selection):
        for term in terms:
            if len(terms) < 2:
                tests.append(RemovalTest(i, term, None, None, None, False))
                continue
            reduced = tuple(tuple(t for t in ts if t != term) if j == i else ts
                            for j, ts in enumerate(selection))
            without = count(reduced)
            lost = hits - without
            loss = 100 * lost / hits if hits else None
            tests.append(RemovalTest(i, term, without, lost, loss,
                                     loss is not None and 0 <= loss < threshold))

    removed: set[tuple[int, str]] = set()
    for i, terms in enumerate(selection):
        facet_tests = [t for t in tests if t.facet == i]
        candidates = [t for t in facet_tests if t.candidate]
        if candidates and len(candidates) == len(facet_tests):
            # Never empty a facet: keep the term whose removal costs the most.
            keep = max(candidates, key=lambda t: t.lost)
            candidates = [t for t in candidates if t is not keep]
        removed.update((t.facet, t.term) for t in candidates)

    final = tuple(tuple(t for t in terms if (i, t) not in removed)
                  for i, terms in enumerate(selection))
    if not removed:
        final_hits = hits
    elif len(removed) == 1:
        (i, term), = removed
        final_hits = next(t.hits_without for t in tests if (t.facet, t.term) == (i, term))
    else:
        final_hits = count(final)
    combined_loss = 100 * (hits - final_hits) / hits if hits else 0
    return SensitivityResult(selection, hits, tuple(tests), final, final_hits,
                             len(removed) > 1 and combined_loss >= threshold)


def upper_bound_requests(facets: list[Facet]) -> int:
    """Worst case: every term passes every round of the greedy construction."""
    step2 = sum(len(f.terms) + len(f.terms) * (len(f.terms) - 1) // 2 for f in facets)
    step3 = 1 + sum(len(f.terms) for f in facets if len(f.terms) > 1) + 1
    return step2 + step3


def overlap_queries(facet: Facet, terms: Terms, filters: str = '') -> dict[str, str]:
    """Inclusive intersections A, B, A&B, ... of a facet's terms, facet counted alone."""
    n = len(terms)
    if not 2 <= n <= MAX_OVERLAP_TERMS:
        raise ValueError(f'Select between 2 and {MAX_OVERLAP_TERMS} terms')
    letters = [chr(65 + i) for i in range(n)]
    out = {}
    for k in range(1, n + 1):
        for inds in combinations(range(n), k):
            clauses = [facet_clause(facet.field, (terms[i],)) for i in inds]
            if filters.strip():
                clauses.append(normalize_filters(filters))
            out['&'.join(letters[i] for i in inds)] = ' AND '.join(clauses)
    return out


def _open_phrase(text: str) -> bool:
    """True while a double quote or curly brace is still open."""
    return text.count('"') % 2 == 1 or text.count('{') > text.count('}')


def parse_terms(text: str) -> Terms:
    """One term per line; blank lines and duplicates are dropped.

    A line break inside a quoted phrase or {exact phrase} is not a term separator:
    '"foundation' + newline + 'model"' becomes '"foundation model"'. Runs of
    whitespace inside a term collapse to one space.
    """
    terms, buffer = [], ''
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        buffer = f'{buffer} {line}' if buffer else line
        if not _open_phrase(buffer):
            terms.append(' '.join(buffer.split()))
            buffer = ''
    if buffer:  # still unclosed at the end: kept, so term_problem() reports it
        terms.append(' '.join(buffer.split()))
    return tuple(dict.fromkeys(terms))


def term_problem(term: str) -> str | None:
    """Why Scopus would reject a single term ("Error translating query"), or None."""
    if term.count('"') % 2:
        return 'unclosed double quote'
    if term.count('{') != term.count('}'):
        return 'unbalanced curly braces'
    depth = 0
    for c in term:
        depth += {'(': 1, ')': -1}.get(c, 0)
        if depth < 0:
            break
    if depth:
        return 'unbalanced parentheses'
    words = term.split()
    if words and (words[0].upper() in ('AND', 'OR', 'NOT') or words[-1].upper() in (
            'AND', 'OR', 'NOT', 'W/', 'PRE/')):
        return 'starts or ends with a Boolean operator'
    return None
