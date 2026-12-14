"""Case outcome accounting shared by ingestion receipts and Pages.

Count distinct case names per category, not backend/thread rows. A case can
occur in more than one category; its original rows remain the source of truth.
"""

FAILED_STATUSES = frozenset({
    'failed', 'compile_failed', 'runtime_failed', 'verification_failed', 'oom', 'not_configured',
    # A planned case the runner wrote no row for is a failure to measure it, and
    # its row must publish (with its reason) instead of leaving a hole.
    'missing',
})


# A measured cell withdrawn after collection (``benchmarks/cell-corrections.yaml``,
# ``scripts/cell_corrections.py``). It is neither a failure nor a skip: the page
# names it with its reason, and it is not counted as a non-ok case outcome.
WITHDRAWN_STATUS = 'withdrawn'

# A legacy axis-specific row superseded after collection
# (``benchmarks/superseded-rows.yaml``, ``scripts/superseded_rows.py``). Its
# historical timing is preserved with a superseded marker, excluded from ratios
# and from failed-case counts.
SUPERSEDED_STATUS = 'superseded'


def case_outcomes(rows):
    cases = {'failed': set(), 'skipped': set(), 'unsupported': set()}
    for row in rows:
        status = row['status']
        if status in ('ok', WITHDRAWN_STATUS, SUPERSEDED_STATUS):
            continue
        category = ('unsupported' if status.startswith('unsupported:') else
                    status if status in ('skipped', 'unsupported') else 'failed')
        cases[category].add(row['case'])
    return {kind: {'count': len(names), 'cases': sorted(names)} for kind, names in cases.items()}
