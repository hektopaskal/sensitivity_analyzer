import pytest
from scopus_sensitivity import QuerySyntaxError, find_or_groups


def test_two_or_facets_nested_inside_field():
    q = 'TITLE-ABS-KEY(("data science" OR "machine learning" OR "data analytics") AND (hospital OR clinic))'
    groups = find_or_groups(q)
    assert [g.terms for g in groups] == [
        ('"data science"', '"machine learning"', '"data analytics"'), ('hospital', 'clinic')]
    assert {g.field for g in groups} == {'TITLE-ABS-KEY'}


def test_or_terms_in_separate_field_wrappers():
    q = 'TITLE-ABS-KEY("data science" OR "machine learning") AND TITLE(hospital OR clinic) AND PUBYEAR > 2020'
    groups = find_or_groups(q)
    assert [g.field for g in groups] == ['TITLE-ABS-KEY', 'TITLE']
    assert groups[1].terms == ('hospital', 'clinic')


def test_quoted_or_and_braces_are_not_operators():
    assert find_or_groups('TITLE-ABS-KEY("A OR B" OR "C")')[0].terms == ('"A OR B"', '"C"')
    assert len(find_or_groups('TITLE-ABS-KEY({machine (learning) OR data} OR "AI")')[0].terms) == 2


def test_mixed_level_skipped_but_nested_ors_found():
    assert len(find_or_groups('TITLE-ABS-KEY(("A" OR "B") AND ("C" OR "D"))')) == 2
    assert find_or_groups('TITLE-ABS-KEY(A OR B AND C)') == []


def test_only_the_and_not_operand_is_excluded():
    q = ('TITLE-ABS-KEY((a OR b) AND (c OR d)) AND NOT TITLE-ABS-KEY(x OR y) '
         'AND TITLE(e OR f)')
    assert [g.terms for g in find_or_groups(q)] == [('a', 'b'), ('c', 'd'), ('e', 'f')]


def test_unbalanced_raises():
    with pytest.raises(QuerySyntaxError):
        find_or_groups('TITLE-ABS-KEY((A OR B)')
    with pytest.raises(QuerySyntaxError):
        find_or_groups('TITLE-ABS-KEY("A OR B)')


def test_client_uses_cached_count_per_key():
    from scopus_sensitivity import ScopusClient
    a = ScopusClient('a_fake_key', cache={})
    b = ScopusClient('another_fake_key', cache={})
    assert a.namespace != b.namespace


def test_count_stores_top_records_from_same_request(monkeypatch):
    from scopus_sensitivity import ScopusClient

    class FakeResponse:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            pass

        def json(self):
            return {'search-results': {'opensearch:totalResults': '42', 'entry': [
                {'dc:title': 'A study', 'prism:publicationName': 'J',
                 'prism:coverDate': '2021-03-01'}]}}

    calls = []
    client = ScopusClient('key', requests_per_second=9)
    monkeypatch.setattr(client.session, 'get',
                        lambda *a, **kw: calls.append(kw) or FakeResponse())
    assert client.count('TITLE(x)') == 42
    assert client.count('TITLE(x) ') == 42
    assert len(calls) == 1 and calls[0]['params']['count'] == '5'
    assert client.top_results('TITLE(x)') == [
        {'title': 'A study', 'source': 'J', 'year': '2021', 'doi': ''}]


def test_exclusive_regions_mobius_inversion():
    from scopus_sensitivity import exclusive_regions
    inclusive = {
        'A': 17, 'B': 14, 'C': 9,
        'A&B': 9, 'A&C': 5, 'B&C': 4, 'A&B&C': 3,
    }
    expected = {'A': 6, 'B': 4, 'C': 3, 'A&B': 6,
                'A&C': 2, 'B&C': 1, 'A&B&C': 3}
    assert exclusive_regions(inclusive) == expected
    with pytest.raises(ValueError):
        exclusive_regions({'A': 5, 'B': 10})


def test_preflight_estimate_dedup_cache_and_rate():
    from scopus_sensitivity import credential_namespace, estimate_seconds, plan_requests
    namespace = credential_namespace('test-key', 'optional-token')
    q1, q2, q3 = 'TITLE-ABS-KEY(A)', 'TITLE-ABS-KEY(B)', 'TITLE-ABS-KEY(C)'
    cache = {(namespace, q1): 123}
    planned = plan_requests([q1, q2, q1, q3], cache, namespace)
    assert planned == {'unique': 3, 'cached': 1, 'missing': 2}
    assert plan_requests([q1, q2], cache, None)['missing'] == 2
    assert estimate_seconds(3, rate=5, latency_seconds=0.8) == pytest.approx(2.4)
    assert estimate_seconds(3, rate=1, latency_seconds=0.8) == 3


def test_upset_figure_valid_intersections():
    from visualizations import upset_figure
    fig, regions = upset_figure({'A': 10, 'B': 8, 'A&B': 3})
    assert regions == {'A': 7, 'B': 5, 'A&B': 3}
    assert len(fig.data) > 0


def test_euler_visualization_passes_inclusive_and_ellipse(monkeypatch):
    import sys
    from types import SimpleNamespace
    from visualizations import euler_figure
    seen = {}
    class FakeFit:
        diag_error = 0.003
        def plot_plotly(self):
            import plotly.graph_objects as go
            return go.Figure()
    def fit(values, **kwargs):
        seen.update(values=values, **kwargs)
        return FakeFit()
    monkeypatch.setitem(sys.modules, 'eunoia', SimpleNamespace(euler=fit))
    fig, score = euler_figure({'A': 9, 'B': 5, 'A&B': 2})
    assert seen['input'] == 'inclusive' and seen['shape'] == 'ellipse'
    assert seen['values']['A&B'] == 2
    assert score == 0.003
    assert fig.layout.title.text.startswith('Euler')


def test_count_reports_elsevier_error_text(monkeypatch):
    import pytest
    from scopus_sensitivity import ScopusClient

    class BadRequest:
        status_code = 400
        headers = {}
        reason = 'Bad Request'

        def json(self):
            return {'service-error': {'status': {
                'statusCode': 'INVALID_INPUT', 'statusText': 'Error translating query'}}}

    client = ScopusClient('key', requests_per_second=9)
    monkeypatch.setattr(client.session, 'get', lambda *a, **kw: BadRequest())
    with pytest.raises(RuntimeError, match='INVALID_INPUT: Error translating query'):
        client.count('TITLE(x) AND PUBYEAR>2022')
