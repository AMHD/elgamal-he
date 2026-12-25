from array import array

import pytest
from tinyec import registry

from elgamal_he.backends import get_backend
from elgamal_he.discrete_log import BSGSSolver, DiscreteLogSolver, TableLookupSolver, make_solver
from elgamal_he.exceptions import DecryptionError

CURVE = registry.get_curve("secp256r1")
MAX_MESSAGE = 300
negate_point = get_backend("secp256r1").neg


@pytest.fixture(scope="module", params=["table", "bsgs"])
def solver(request):
    return make_solver(request.param, CURVE, MAX_MESSAGE, show_progress=False)


@pytest.mark.parametrize("m", [0, 1, 2, 150, 299, 300])
def test_encode_then_solve_round_trip(solver, m):
    assert solver.solve(solver.encode(m)) == m


def test_solve_unknown_point_raises(solver):
    # A point far outside the encoded range (m * G for m > max_message)
    far_point = (MAX_MESSAGE + 10_000) * CURVE.g
    with pytest.raises(DecryptionError):
        solver.solve(far_point)


def test_make_solver_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        make_solver("not-a-strategy", CURVE, MAX_MESSAGE, show_progress=False)


def test_table_and_bsgs_agree():
    table = TableLookupSolver(CURVE, MAX_MESSAGE, show_progress=False)
    bsgs = BSGSSolver(CURVE, MAX_MESSAGE, show_progress=False)
    for m in [0, 5, 100, 300]:
        assert table.solve(table.encode(m)) == bsgs.solve(bsgs.encode(m)) == m


class TestSolveSigned:
    """solve_signed searches [-max_message, max_message]; solve() only
    [0, max_message]."""

    @pytest.mark.parametrize("k", [0, 1, -1, 2, -2, 150, -150, 299, -299, 300, -300])
    def test_round_trip(self, solver, k):
        point = abs(k) * CURVE.g
        if k < 0:
            point = negate_point(point)
        assert solver.solve_signed(point) == k

    def test_unknown_point_raises(self, solver):
        far_point = (MAX_MESSAGE + 10_000) * CURVE.g
        with pytest.raises(DecryptionError):
            solver.solve_signed(far_point)

    def test_solve_rejects_negative_result(self, solver):
        """solve() must not return a negative value for the point of a
        negative k."""
        negative_five_point = negate_point(5 * CURVE.g)
        with pytest.raises(DecryptionError):
            solver.solve(negative_five_point)

    def test_table_and_bsgs_agree_on_signed_values(self):
        table = TableLookupSolver(CURVE, MAX_MESSAGE, show_progress=False)
        bsgs = BSGSSolver(CURVE, MAX_MESSAGE, show_progress=False)
        for k in [0, 1, -1, 100, -100, 300, -300]:
            point = abs(k) * CURVE.g
            if k < 0:
                point = negate_point(point)
            assert table.solve_signed(point) == bsgs.solve_signed(point) == k


class _FallbackOnlySolver(DiscreteLogSolver):
    """Minimal solver that relies entirely on the base class's default
    solve_signed (positive-range solve() + negate-and-retry), to verify
    that fallback path is itself correct."""

    name = "fallback-test"

    def __init__(self, curve, max_message):
        super().__init__(curve, max_message)
        self._table = {}
        for m in range(max_message + 1):
            pt = m * curve.g
            self._table[(pt.x, pt.y)] = m

    def encode(self, m):
        return m * self.curve.g

    def solve(self, point):
        key = (point.x, point.y)
        if key in self._table:
            return self._table[key]
        raise DecryptionError("not found")


def test_base_class_default_solve_signed_fallback():
    solver = _FallbackOnlySolver(CURVE, MAX_MESSAGE)
    for k in [0, 7, -7, MAX_MESSAGE, -MAX_MESSAGE]:
        point = abs(k) * CURVE.g
        if k < 0:
            point = negate_point(point)
        assert solver.solve_signed(point) == k


# --------------------------------------------------------------------- #
# Exhaustive checks of the negation-aware solvers
# --------------------------------------------------------------------- #

#: Bounds chosen around the places the layouts change: tiny ranges, perfect
#: squares and their neighbours (the BSGS window width is 2*isqrt(N)+1), and
#: ranges just past one stepper block.
EXHAUSTIVE_BOUNDS = [1, 2, 3, 4, 5, 8, 9, 10, 15, 16, 17, 24, 25, 26, 63, 64,
                     65, 99, 100, 101, 255, 256, 257, 511, 513, 1000]


@pytest.mark.parametrize("curve_name", ["secp256r1", "Ed25519"])
@pytest.mark.parametrize("strategy", ["table", "bsgs"])
def test_every_plaintext_in_range_is_recovered_and_nothing_else(curve_name, strategy):
    backend = get_backend(curve_name)
    top = max(EXHAUSTIVE_BOUNDS) + 60
    # All multiples once, by repeated addition, as an independent reference.
    points = [backend.identity]
    for _ in range(top):
        points.append(backend.add(points[-1], backend.generator))
    for bound in EXHAUSTIVE_BOUNDS:
        solver = make_solver(strategy, backend, bound)
        for k in range(0, bound + 1):
            assert solver.solve_signed(points[k]) == k
            assert solver.solve_signed(backend.neg(points[k])) == -k
            assert solver.solve(points[k]) == k
            assert backend.point_key(solver.encode(k)) == backend.point_key(points[k])
        for k in range(bound + 1, bound + 60):
            for point in (points[k], backend.neg(points[k])):
                with pytest.raises(DecryptionError):
                    solver.solve_signed(point)


@pytest.mark.parametrize("curve_name", ["secp384r1", "secp521r1", "Ed448"])
@pytest.mark.parametrize("strategy", ["table", "bsgs"])
def test_signed_recovery_on_the_larger_curves(curve_name, strategy):
    backend = get_backend(curve_name)
    bound = 150
    solver = make_solver(strategy, backend, bound)
    for k in range(-bound, bound + 1):
        assert solver.solve_signed(backend.base_mul(k)) == k
    for k in (bound + 1, -bound - 1, 10 * bound, -10 * bound):
        with pytest.raises(DecryptionError):
            solver.solve_signed(backend.base_mul(k))


@pytest.mark.parametrize("curve_name", ["secp256r1", "Ed25519"])
@pytest.mark.parametrize("bound", [10**6, 10**9, 10**12])
def test_bsgs_scales_to_large_bounds(curve_name, bound):
    import random

    backend = get_backend(curve_name)
    solver = BSGSSolver(backend, bound)
    rng = random.Random(bound)
    half = solver.stats()["window"] // 2
    samples = [0, 1, -1, half, -half, half + 1, -half - 1,
               solver.stats()["window"], -solver.stats()["window"]]
    samples += [rng.randint(-bound, bound) for _ in range(6)]
    samples += [rng.randint(-10**5, 10**5) for _ in range(6)]
    if bound <= 10**9:
        samples += [bound, -bound, bound - 1, 1 - bound]
    for k in samples:
        assert solver.solve_signed(backend.base_mul(k)) == k
    if bound <= 10**6:
        for k in (bound + 1, -bound - 1, 3 * bound):
            with pytest.raises(DecryptionError):
                solver.solve_signed(backend.base_mul(k))


@pytest.mark.parametrize("curve_name", ["secp256r1", "Ed25519"])
def test_bsgs_recovers_exact_multiples_of_the_stride(curve_name):
    """A plaintext that is a multiple of the window width makes a giant-step
    candidate the identity, which the batched affine formulas cannot express;
    the search must still find it."""
    backend = get_backend(curve_name)
    solver = BSGSSolver(backend, 50_000)
    width = solver.stats()["window"]
    block = 2 * 32 + 1
    for i in (1, 2, 31, 32, 33, block - 1, block, block + 1, 2 * block, 100):
        for k in (i * width, -i * width):
            if abs(k) <= 50_000:
                assert solver.solve_signed(backend.base_mul(k)) == k


def test_bsgs_state_is_square_root_sized():
    solver = BSGSSolver(get_backend("secp256r1"), 10**6)
    stats = solver.stats()
    assert stats["baby_steps"] == 1001           # 0..isqrt(N)
    assert stats["window"] == 2001
    assert stats["max_giant_steps"] <= 1001


@pytest.mark.parametrize("curve_name", ["secp256r1", "Ed25519"])
@pytest.mark.parametrize("fingerprint_bits", [0, 1, 3])
def test_table_is_exact_even_when_fingerprints_collide(curve_name, fingerprint_bits):
    """Shrink the fingerprint to almost nothing so that most probes hit a
    false candidate.  The confirmation against m*G must keep every answer
    exact, and unknown points must still be reported as not found."""
    backend = get_backend(curve_name)
    bound = 300
    probe = TableLookupSolver(backend, bound)
    solver = TableLookupSolver(backend, bound,
                               _slots=array("Q", bytes(8 * len(probe._slots))))
    solver._fp_mask = (1 << fingerprint_bits) - 1
    solver._centers = [backend.identity]
    solver._fill(0, False)
    for k in range(-bound, bound + 1):
        assert solver.solve_signed(backend.base_mul(k)) == k
    for k in range(bound + 1, bound + 40):
        with pytest.raises(DecryptionError):
            solver.solve_signed(backend.base_mul(k))
        with pytest.raises(DecryptionError):
            solver.solve_signed(backend.base_mul(-k))


def test_table_memory_is_a_few_bytes_per_magnitude():
    solver = TableLookupSolver(get_backend("secp256r1"), 5000)
    stats = solver.stats()
    assert stats["table_entries"] == 5001
    assert stats["table_bytes"] == 8 * stats["table_slots"]
    assert 12 <= stats["table_bytes"] / 5000 <= 24
    assert stats["fingerprint_bits"] >= 40


def test_table_rejects_bounds_it_cannot_index():
    with pytest.raises(ValueError, match="bsgs"):
        TableLookupSolver(get_backend("secp256r1"), 1 << 41)


@pytest.mark.parametrize("bad", [0, -3])
def test_solvers_reject_non_positive_bounds(bad):
    for cls in (TableLookupSolver, BSGSSolver):
        with pytest.raises(ValueError):
            cls(get_backend("secp256r1"), bad)


@pytest.mark.parametrize("bad", [2.0, "10", None, True])
def test_solvers_reject_non_integer_bounds(bad):
    for cls in (TableLookupSolver, BSGSSolver):
        with pytest.raises(TypeError):
            cls(get_backend("secp256r1"), bad)


def test_solvers_accept_a_curve_name_backend_or_native_curve():
    backend = get_backend("secp256r1")
    for curve in ("secp256r1", backend, CURVE):
        solver = BSGSSolver(curve, 30)
        assert solver.backend is backend
        assert solver.curve_name == "secp256r1"
        assert solver.solve_signed(backend.base_mul(-21)) == -21
