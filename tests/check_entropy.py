import warnings

import numpy as np

from lattices import (
    chain_1d,
    closed_form_1d,
    continuum_1d,
    disk_2d,
    radial_3d,
    square_lattice_2d,
)
from methods import block_decomp_method, cov_matrix_methods
from utils.convergence import check_N_convergence, find_qn_cutoff
from utils.runner import compute_entropy


def check_methods_match(lattice, N, n_b, qn_max):
    cassini = compute_entropy(
        lattice, cov_matrix_methods, N, n_b, qn_max
    )
    srednicki = compute_entropy(
        lattice, block_decomp_method, N, n_b, qn_max
    )
    print(
        f"[{'PASS' if np.isclose(cassini, srednicki, rtol=1e-6, atol=1e-8) else 'FAIL'}] "
        f"{lattice.__name__}, N={N}, n_b={n_b}, qn_max={qn_max}: "
        f"Cassini={cassini:.10f}, Srednicki={srednicki:.10f}, "
        f"diff={abs(cassini - srednicki):.3e}"
    )
    assert np.isclose(cassini, srednicki, rtol=1e-6, atol=1e-8)


def check_finite(lattice, method, N, n_b, qn_max):
    entropy = compute_entropy(lattice, method, N, n_b, qn_max)
    print(
        f"[{'PASS' if np.isfinite(entropy) else 'FAIL'}] "
        f"{lattice.__name__} + {method.__name__}, "
        f"N={N}, n_b={n_b}, qn_max={qn_max}: S={entropy:.10f}"
    )
    assert np.isfinite(entropy)
    return entropy


# Finite K lattices: both methods should give the same total entropy.
for N, n_b in ((10, 2), (15, 7)):
    check_methods_match(chain_1d, N, n_b, qn_max=None)

check_methods_match(disk_2d, N=12, n_b=4, qn_max=3)
check_methods_match(radial_3d, N=12, n_b=4, qn_max=3)

# Automatic cutoff selection: confirm the chosen cutoff reproduces the
# result from an explicit run using that same qn_max.
for lattice in (disk_2d, radial_3d):
    for method in (cov_matrix_methods, block_decomp_method):
        N, n_b = 12, 4
        tolerance = 1e-3
        cutoff = find_qn_cutoff(
            lattice,
            method,
            N,
            n_b,
            epsilon=tolerance,
            max_qn=1000,
            consecutive=4,
        )
        automatic = compute_entropy(
            lattice,
            method,
            N,
            n_b,
            auto_qn=True,
            qn_tolerance=tolerance,
            max_qn=1000,
            qn_consecutive=4,
        )
        explicit = compute_entropy(lattice, method, N, n_b, qn_max=cutoff)
        print(
            f"[{'PASS' if np.isclose(automatic, explicit, rtol=1e-12, atol=1e-12) else 'FAIL'}] "
            f"{lattice.__name__} + {method.__name__} auto cutoff={cutoff}: "
            f"S={automatic:.10f}"
        )
        assert np.isclose(automatic, explicit, rtol=1e-12, atol=1e-12)

# Supplying no qn_max remains valid for lattices with only one sector.
chain_auto = compute_entropy(
    chain_1d, cov_matrix_methods, 10, 2, auto_qn=True
)
chain_explicit = compute_entropy(
    chain_1d, cov_matrix_methods, 10, 2, qn_max=None
)
print(
    f"[{'PASS' if np.isclose(chain_auto, chain_explicit) else 'FAIL'}] "
    f"auto_qn on chain_1d leaves its single-sector result unchanged"
)
assert np.isclose(chain_auto, chain_explicit)

# Automatic N selection returns the entropy at the first size satisfying
# the sampled convergence criterion.
auto_N_entropy = compute_entropy(
    chain_1d,
    cov_matrix_methods,
    N=None,
    n_b=2,
    auto_N=True,
    max_N=120,
    N_step=10,
    N_tolerance=1e-3,
    N_consecutive=2,
)
auto_N_report = check_N_convergence(
    chain_1d,
    cov_matrix_methods,
    N=10,
    n_b=2,
    max_N=120,
    N_step=10,
    epsilon=1e-3,
    consecutive=2,
)
assert auto_N_report['suggested_N'] is not None
auto_N_explicit = compute_entropy(
    chain_1d,
    cov_matrix_methods,
    N=auto_N_report['suggested_N'],
    n_b=2,
)
print(
    f"[{'PASS' if np.isclose(auto_N_entropy, auto_N_explicit) else 'FAIL'}] "
    f"auto_N returns the entropy at suggested N="
    f"{auto_N_report['suggested_N']}"
)
assert np.isclose(auto_N_entropy, auto_N_explicit)

# A deliberately small manual N and strict tolerance should fail the
# automated adequacy check.
manual_N_report = check_N_convergence(
    chain_1d,
    cov_matrix_methods,
    N=4,
    n_b=2,
    max_N=24,
    N_step=4,
    epsilon=1e-10,
    consecutive=2,
)
print(
    f"[{'PASS' if not manual_N_report['converged'] else 'FAIL'}] "
    f"manual N=4 adequacy check identifies insufficient N; "
    f"suggested_N={manual_N_report['suggested_N']}"
)
assert not manual_N_report['converged']
with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")
    compute_entropy(
        chain_1d,
        cov_matrix_methods,
        N=4,
        n_b=2,
        check_N=True,
        max_N=24,
        N_step=4,
        N_tolerance=1e-10,
        N_consecutive=2,
    )
assert any(issubclass(item.category, RuntimeWarning) for item in caught_warnings)
print("[PASS] compute_entropy(check_N=True) warns when manual N is inadequate")

# The direct full-P continuum lattice supports both methods too.
check_methods_match(continuum_1d, N=8, n_b=3, qn_max=None)

# Direct reduced-XP lattices support the covariance method only.
closed = check_finite(
    closed_form_1d, cov_matrix_methods, N=None, n_b=5, qn_max=None
)
for N in (10, 20, 30):
    continuum = check_finite(
        continuum_1d, cov_matrix_methods, N=N, n_b=5, qn_max=None
    )
    print(
        f"    continuum vs closed-form difference: "
        f"{abs(continuum - closed):.3e}"
    )

# The square lattice takes an explicit region (coordinate array) as n_b.
square_lattice_2d.use_computed_tables(N=3, n_quad=100)
region = square_lattice_2d.square_region(2)
check_finite(
    square_lattice_2d,
    cov_matrix_methods,
    N=None,
    n_b=region,
    qn_max=None,
)

# Srednicki requires a finite system with a complement, so reduced-XP
# lattices must reject it explicitly.
for lattice, N, n_b in (
    (closed_form_1d, None, 5),
    (square_lattice_2d, None, region),
):
    try:
        compute_entropy(lattice, block_decomp_method, N, n_b, qn_max=None)
    except NotImplementedError as error:
        print(f"[PASS] {lattice.__name__} rejects Srednicki as expected: {error}")
    else:
        raise AssertionError(
            f"{lattice.__name__} unexpectedly accepted the Srednicki method"
        )

print("ALL CHECKS PASSED")
