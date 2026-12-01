"""Scopus Search API client, a conservative Boolean scope parser and count utilities.

The parser is not a complete implementation of Scopus' search grammar. It is
only used to import facets from a draft query: every pure OR scope outside an
AND NOT clause is treated as one facet.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from math import isfinite
from typing import Callable, Iterable

import requests

log = logging.getLogger('scopus')

SCOPUS_URL = "https://api.elsevier.com/content/search/scopus"
TOP_RESULTS = 5
RESULT_FIELDS = 'dc:title,prism:publicationName,prism:coverDate,prism:doi'


class QuerySyntaxError(ValueError):
    pass


@dataclass(frozen=True)
class Operator:
    name: str
    start: int
    end: int


@dataclass
class Scope:
    start: int
    content_start: int
    end: int = -1
    content_end: int = -1
    parent: int | None = None
    operators: list[Operator] = field(default_factory=list)


def _scopes(query: str) -> list[Scope]:
    """Locate parenthesis scopes and Boolean operators not inside quotes/braces."""
    scopes = [Scope(start=0, content_start=0, end=len(query), content_end=len(query))]
    stack = [0]
    n = len(query)
    i = 0
    while i < n:
        c = query[i]
        if c in ('"', '{'):
            closing = '"' if c == '"' else '}'
            i += 1
            while i < n:
                if query[i] == '\\' and i + 1 < n:
                    i += 2
                    continue
                if query[i] == closing:
                    i += 1
                    break
                i += 1
            else:
                raise QuerySyntaxError(f"Unclosed {'quote' if c == chr(34) else 'brace'}")
            continue
        if c == '(':
            scope = Scope(start=i, content_start=i + 1, parent=stack[-1])
            scopes.append(scope)
            stack.append(len(scopes) - 1)
            i += 1
            continue
        if c == ')':
            if len(stack) == 1:
                raise QuerySyntaxError(f"Unmatched ')' at character {i + 1}")
            scope = scopes[stack.pop()]
            scope.content_end = i
            scope.end = i + 1
            i += 1
            continue
        if c.isalpha() or c == '_':
            j = i + 1
            while j < n and (query[j].isalnum() or query[j] in ('_', '-')):
                j += 1
            token = query[i:j].upper()
            if token in ('AND', 'OR', 'NOT'):
                scopes[stack[-1]].operators.append(Operator(token, i, j))
            i = j
            continue
        i += 1
    if len(stack) != 1:
        raise QuerySyntaxError("Unmatched opening '('")
    return scopes


class ScopusClient:
    def __init__(self, api_key: str, insttoken: str = '', requests_per_second: float = 5,
                 timeout: int = 45, cache: dict | None = None,
                 results_cache: dict | None = None,
                 on_request: Callable[[float, str], None] | None = None):
        if not api_key.strip():
            raise ValueError('An Elsevier API key is required')
        if not 0 < requests_per_second <= 9:
            raise ValueError('Rate must be >0 and <=9 requests/second')
        self.session = requests.Session()
        self.headers = {
            'X-ELS-APIKey': api_key.strip(),
            'Accept': 'application/json',
        }
        if insttoken.strip():
            self.headers['X-ELS-Insttoken'] = insttoken.strip()
        self.namespace = credential_namespace(api_key, insttoken)
        self.rate = requests_per_second
        self.timeout = timeout
        self.cache = cache if cache is not None else {}
        self.results_cache = results_cache if results_cache is not None else {}
        self.next_start = 0.0
        self.last_quota: dict[str, str | None] = {}
        self.on_request = on_request

    def _throttle(self) -> None:
        wait = self.next_start - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.next_start = time.monotonic() + 1 / self.rate

    def top_results(self, query: str) -> list[dict]:
        """Top records retrieved together with a count (empty if not counted yet)."""
        return self.results_cache.get((self.namespace, normalized_query(query)), [])

    def count(self, query: str) -> int:
        """Total hits; the same request also stores the top records for quality checks."""
        cache_key = (self.namespace, normalized_query(query))
        if cache_key in self.cache:
            return self.cache[cache_key]
        for attempt in range(4):
            self._throttle()
            request_start = time.monotonic()
            response = self.session.get(
                SCOPUS_URL,
                headers=self.headers,
                params={'query': query, 'count': str(TOP_RESULTS),
                        'field': RESULT_FIELDS},
                timeout=self.timeout,
            )
            self.last_quota = {
                'limit': response.headers.get('X-RateLimit-Limit'),
                'remaining': response.headers.get('X-RateLimit-Remaining'),
                'reset': response.headers.get('X-RateLimit-Reset'),
            }
            if response.status_code == 429:
                status = response.headers.get('X-ELS-Status', '')
                if 'QUOTA_EXCEEDED' in status:
                    raise RuntimeError(
                        'Scopus weekly quota exhausted. Reset: '
                        + str(self.last_quota['reset'])
                    )
                if attempt == 3:
                    raise RuntimeError('Scopus throttled all retry attempts (HTTP 429).')
                retry_after = response.headers.get('Retry-After')
                try:
                    delay = max(float(retry_after), 0.5) if retry_after else 2 ** attempt
                except ValueError:
                    delay = 2 ** attempt
                time.sleep(min(delay, 30))
                continue
            log.info('HTTP %s in %.2fs: %s', response.status_code,
                     time.monotonic() - request_start, query)
            if response.status_code >= 400:
                detail = _service_error(response)
                log.error('Scopus rejected query (%s): %s', detail, query)
                raise RuntimeError(f'HTTP {response.status_code}: {detail}\nQuery: {query}')
            payload = response.json()
            try:
                value = int(payload['search-results']['opensearch:totalResults'])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError('No totalResults value in Scopus response') from exc
            self.cache[cache_key] = value
            self.results_cache[cache_key] = _records(payload)
            if self.on_request:
                self.on_request(time.monotonic() - request_start, query)
            return value
        raise RuntimeError('Unreachable retry state')


def _service_error(response: requests.Response) -> str:
    """Elsevier's explanation (e.g. 'INVALID_INPUT: Error translating query')."""
    try:
        status = response.json()['service-error']['status']
        return f"{status.get('statusCode', '')}: {status.get('statusText', '')}".strip(': ')
    except (ValueError, KeyError, TypeError):
        return response.reason or 'request failed'


def _records(payload: dict) -> list[dict]:
    entries = payload.get('search-results', {}).get('entry') or []
    return [{
        'title': e.get('dc:title', ''),
        'source': e.get('prism:publicationName', ''),
        'year': (e.get('prism:coverDate') or '')[:4],
        'doi': e.get('prism:doi', ''),
    } for e in entries if 'error' not in e]


@dataclass(frozen=True)
class OrGroup:
    """A pure-OR scope whose alternatives can be evaluated within the full query."""
    start: int
    end: int
    terms: tuple[str, ...]
    expression: str
    field: str = ''

    @property
    def key(self) -> str:
        return f'{self.start}:{self.end}:{self.expression}'


FIELD_CODE = re.compile(r'([A-Z][A-Z-]*[A-Z])\s*$')


def _exclusion_ranges(query: str, scopes: list[Scope]) -> list[tuple[int, int]]:
    """Character ranges of AND NOT operands; they end at the next operator of their scope."""
    ranges = []
    for scope in scopes:
        ops = scope.operators
        for k, (a, b) in enumerate(zip(ops, ops[1:])):
            if a.name == 'AND' and b.name == 'NOT' and not query[a.end:b.start].strip():
                end = ops[k + 2].start if k + 2 < len(ops) else scope.content_end
                ranges.append((b.end, end))
    return ranges


def find_or_groups(query: str) -> list[OrGroup]:
    """Find pure OR scopes outside exclusion clauses, with their enclosing field code."""
    scopes = _scopes(query)
    excluded = _exclusion_ranges(query, scopes)
    groups: list[OrGroup] = []
    for scope in scopes:
        if {op.name for op in scope.operators} != {'OR'}:
            continue
        if any(a <= scope.content_start < b for a, b in excluded):
            continue
        ops = scope.operators
        starts = [scope.content_start] + [op.end for op in ops]
        ends = [op.start for op in ops] + [scope.content_end]
        terms = tuple(query[a:b].strip() for a, b in zip(starts, ends))
        if any(not term for term in terms):
            continue
        field_code, current = '', scope
        while current.parent is not None and not field_code:
            match = FIELD_CODE.search(query[:current.start])
            field_code = match.group(1).upper() if match and match.group(1).upper() not in (
                'AND', 'OR', 'NOT') else ''
            current = scopes[current.parent]
        groups.append(OrGroup(scope.start, scope.end, terms,
                              query[scope.content_start:scope.content_end].strip(), field_code))
    return groups


def exclusive_regions(inclusive: dict[str, int]) -> dict[str, int]:
    """Möbius inversion: intersection counts -> exact, non-overlapping regions.

    Missing intersections are an error: assuming they are zero is misleading.
    Negative regions may occur if Scopus changes during a large analysis.
    """
    labels = sorted(set(''.join(inclusive).replace('&', '')))
    expected = {'&'.join(combo) for k in range(1, len(labels) + 1)
                for combo in combinations(labels, k)}
    if set(inclusive) != expected:
        raise ValueError('All nonempty inclusive intersections are required')
    regions = {}
    for label in sorted(expected, key=lambda x: (-len(x.split('&')), x)):
        atoms = set(label.split('&'))
        regions[label] = sum(
            (-1 if (len(other_atoms) - len(atoms)) % 2 else 1) * count
            for other_label, count in inclusive.items()
            if atoms.issubset(other_atoms := set(other_label.split('&')))
        )
    return regions


def credential_namespace(api_key: str, insttoken: str = '') -> str:
    return sha256((api_key.strip() + '\0' + insttoken.strip()).encode('utf-8')).hexdigest()


def normalized_query(query: str) -> str:
    return re.sub(r'\s+', ' ', query).strip()


def plan_requests(queries: Iterable[str], cache: dict, namespace: str | None) -> dict:
    """Exact unique count plan without sending any requests."""
    unique = list(dict.fromkeys(normalized_query(q) for q in queries))
    cached = sum((namespace, q) in cache for q in unique) if namespace else 0
    return {'unique': len(unique), 'cached': cached, 'missing': len(unique) - cached}


def estimate_seconds(missing: int, rate: float, latency_seconds: float) -> float:
    """Estimate sequential requests with both throttling and network latency."""
    if rate <= 0 or latency_seconds <= 0 or not isfinite(rate) or not isfinite(latency_seconds):
        raise ValueError('Rate and latency must be positive, finite numbers')
    return missing * max(1.0 / rate, latency_seconds)


def format_duration(seconds: float) -> str:
    seconds = int(round(max(0, seconds)))
    if seconds < 60:
        return f'{seconds} sec'
    if seconds < 3600:
        return f'{seconds // 60} min {seconds % 60:02d} sec'
    return f'{seconds // 3600} h {(seconds % 3600) // 60:02d} min'
