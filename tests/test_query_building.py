import pytest
from query_building import (
    ADDED, DISCARDED, OK, Facet, Trial, build_facet, broad_terms, compose_query, facet_selection,
    overlap_queries, parse_terms, sensitivity, upper_bound_requests,
)

# Sets modelled on Figs. 1-5 of the paper: C is subsumed by A OR D, and the part
# of A that lies inside the blue facet is completely covered by D.
SETS = {
    'D': set(range(0, 50)),
    'A': set(range(40, 70)),
    'C': set(range(30, 60)),
    'B': set(range(70, 80)),
    'E': set(range(0, 30)) | set(range(100, 120)),
    'F': set(range(70, 80)) | set(range(120, 130)),
}


def union(terms, sets=SETS):
    return set().union(*(sets[t] for t in terms))


def count_selection(selection, sets=SETS):
    included = [union(terms, sets) for terms in selection if terms]
    return len(set.intersection(*included)) if included else 0


def test_paper_example_end_to_end():
    green = build_facet(('A', 'B', 'C', 'D'), lambda ts: len(union(ts)), threshold=5)
    assert green.single_counts == {'A': 30, 'B': 10, 'C': 30, 'D': 50}
    assert green.final_terms == ('D', 'A', 'B')
    assert green.discarded == ('C',)
    first, second = green.rounds
    assert first.base_terms == ('D',) and first.base_hits == 50
    assert first.trials[0] == Trial('A', 70, 40.0, ADDED)
    assert second.base_terms == ('D', 'A')
    assert {t.term: t.decision for t in second.trials} == {'B': ADDED, 'C': DISCARDED}
    assert green.final_hits == 80

    blue = build_facet(('E', 'F'), lambda ts: len(union(ts)), threshold=5)
    assert blue.final_terms == ('E', 'F')

    result = sensitivity((green.final_terms, blue.final_terms), count_selection, threshold=5)
    assert result.hits == 40
    loss = {t.term: t.loss_pct for t in result.tests}
    assert loss['A'] == 0 and loss['D'] == 75
    assert [t.term for t in result.tests if t.candidate] == ['A']
    assert result.final_selection == (('D', 'B'), ('E', 'F'))
    assert result.final_hits == 40 and not result.combined_warning


def test_round_stops_when_no_candidates_remain():
    result = build_facet(('A', 'B', 'C', 'D'), lambda ts: len(union(ts)), threshold=5)
    # After B is added, C was already discarded: no third round is necessary.
    assert len(result.rounds) == 2


def test_gain_exactly_at_threshold_is_accepted():
    sets = {'X': set(range(100)), 'Y': set(range(95, 100)) | set(range(200, 205))}
    result = build_facet(('X', 'Y'), lambda ts: len(union(ts, sets)), threshold=5)
    assert result.rounds[0].trials[0].gain_pct == 5
    assert result.final_terms == ('X', 'Y')


def test_zero_hit_base_accepts_any_increase():
    sets = {'X': set(), 'Y': set()}
    result = build_facet(('X', 'Y'), lambda ts: len(union(ts, sets)), threshold=5)
    assert result.final_terms == ('X',)
    assert result.rounds[0].trials[0].gain_pct is None
    assert result.rounds[0].trials[0].decision == DISCARDED


def test_ok_terms_stay_candidates_for_the_next_round():
    sets = {'X': set(range(100)), 'Y': set(range(100, 120)), 'Z': set(range(120, 130))}
    result = build_facet(('X', 'Y', 'Z'), lambda ts: len(union(ts, sets)), threshold=5)
    assert {t.term: t.decision for t in result.rounds[0].trials} == {'Y': ADDED, 'Z': OK}
    assert result.final_terms == ('X', 'Y', 'Z')


def test_broad_term_flag():
    assert broad_terms({'a': 1000, 'b': 50, 'c': 80}) == ('a',)
    assert broad_terms({'a': 100, 'b': 50}) == ()
    assert broad_terms({'a': 5}) == ()


def test_single_term_facet_is_not_removable():
    result = sensitivity((('D', 'B'), ('E',)), count_selection, threshold=5)
    e = next(t for t in result.tests if t.term == 'E')
    assert e.hits_without is None and not e.candidate


def test_facet_is_never_emptied_and_combined_loss_is_verified():
    sets = {'A': set(range(10)), 'B': set(range(10)), 'C': set(range(10, 100)),
            'X': set(range(100))}
    count = lambda sel: count_selection(sel, sets)
    result = sensitivity((('A', 'B', 'C'), ('X',)), count, threshold=5)
    # A and B are each redundant, but not together.
    assert [t.term for t in result.tests if t.candidate] == ['A', 'B']
    assert result.final_hits == 90 and result.combined_warning

    twin = sensitivity((('A', 'B'), ('X',)), count, threshold=5)
    assert len(twin.final_selection[0]) == 1 and twin.final_hits == 10


def test_compose_query_and_selection():
    facets = [Facet('Topic', 'TITLE-ABS-KEY', ('"data science"', 'analytics')),
              Facet('Setting', '', ('hospital', 'clinic'))]
    full = compose_query(facets, (facets[0].terms, facets[1].terms), 'PUBYEAR > 2018')
    assert full == ('TITLE-ABS-KEY("data science" OR analytics) AND (hospital OR clinic) '
                    'AND PUBYEAR > 2018')
    alone = compose_query(facets, facet_selection(2, 1, ('clinic',)))
    assert alone == '(clinic)'


def test_upper_bound_and_overlap_queries():
    facets = [Facet('a', 'TITLE', ('x', 'y', 'z')), Facet('b', 'TITLE', ('u',))]
    assert upper_bound_requests(facets) == (3 + 3) + (1) + 1 + 3 + 1
    queries = overlap_queries(facets[0], ('x', 'y'), 'PUBYEAR > 2018')
    assert queries == {'A': 'TITLE(x) AND PUBYEAR > 2018', 'B': 'TITLE(y) AND PUBYEAR > 2018',
                       'A&B': 'TITLE(x) AND TITLE(y) AND PUBYEAR > 2018'}
    with pytest.raises(ValueError):
        overlap_queries(facets[0], ('x',))


def test_parse_terms():
    assert parse_terms(' a \n\n"b c"\na\n') == ('a', '"b c"')


def test_normalize_filters_spaces_pubyear_comparison():
    from query_building import normalize_filters
    assert normalize_filters('PUBYEAR>2022') == 'PUBYEAR > 2022'
    assert normalize_filters(' pubyear<2010 AND NOT DOCTYPE(cp)') == 'PUBYEAR < 2010 AND NOT DOCTYPE(cp)'
    assert normalize_filters('PUBYEAR > 2018') == 'PUBYEAR > 2018'
    assert normalize_filters('PUBYEAR >= 2023') == 'PUBYEAR > 2022'
    assert normalize_filters('PUBYEAR<=2020 AND NOT DOCTYPE(cp)') == 'PUBYEAR < 2021 AND NOT DOCTYPE(cp)'


def test_term_problem():
    from query_building import term_problem
    assert term_problem('"foundation') == 'unclosed double quote'
    assert term_problem('model"') == 'unclosed double quote'
    assert term_problem('"foundation model*"') is None
    assert term_problem('LLM OR') == 'starts or ends with a Boolean operator'
    assert term_problem('agent)') == 'unbalanced parentheses'
    assert term_problem('{multi-agent}') is None


def test_parse_terms_rejoins_line_breaks_inside_phrases():
    assert parse_terms('"foundation\nmodel"\nLLM') == ('"foundation model"', 'LLM')
    assert parse_terms('{large  language\n\n model}\n"a\n b\n c"') == ('{large language model}', '"a b c"')
    assert parse_terms('"multi-agent"\n"foundation') == ('"multi-agent"', '"foundation')
