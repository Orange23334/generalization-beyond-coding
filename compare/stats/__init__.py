"""Paired statistics of the comparison: difference, bootstrap interval, tests, verdict, cost ratios.

``paired`` holds the statistics, ``cost`` the cost ratios, ``cli`` the commands ``stats``, ``report``
and ``cost``. The readable names below are aliases of the functions in ``paired``.
"""
from compare.stats.paired import (  # noqa: F401
    PAPER_METHODS,
    boot_py as paired_bootstrap,
    mcnemar_p as mcnemar_exact,
    paper_row,
    sign_flip_p as signflip_sampled,
    signflip_cluster_exact,
    signflip_exact_int as signflip_exact,
    unified_row,
    verdict,
    wins,
)
