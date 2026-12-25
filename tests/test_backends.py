"""Curve registry, alias normalization and backend metadata."""

import pytest

from elgamal_he import ElGamalHE
from elgamal_he.backends import (
    CANONICAL_CURVES,
    POINT_ENCODING_VERSION,
    EdwardsBackend,
    GroupBackend,
    WeierstrassBackend,
    canonical_curve_name,
    get_backend,
    resolve_backend,
)
from elgamal_he.exceptions import PointValidationError, UnsupportedCurveError

from _curves import ALL_CURVES, EDWARDS_CURVES, WEIERSTRASS_CURVES


def test_canonical_curve_list():
    assert list(CANONICAL_CURVES) == ALL_CURVES


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("secp256r1", "secp256r1"),
        ("P-256", "secp256r1"),
        ("p256", "secp256r1"),
        ("prime256v1", "secp256r1"),
        ("SECP384R1", "secp384r1"),
        ("p-521", "secp521r1"),
        ("ed25519", "Ed25519"),
        ("ED25519", "Ed25519"),
        ("Edwards25519", "Ed25519"),
        ("ed448", "Ed448"),
        ("EDWARDS448", "Ed448"),
        ("  Ed448  ", "Ed448"),
    ],
)
def test_alias_normalization(alias, expected):
    assert canonical_curve_name(alias) == expected
    assert get_backend(alias).name == expected


@pytest.mark.parametrize("alias", ["p-256", "ED25519", "Edwards448"])
def test_instance_metadata_uses_canonical_name(alias):
    he = ElGamalHE(curve_name=alias, max_message=4, decode_strategy="bsgs",
                   show_progress=False)
    canonical = canonical_curve_name(alias)
    assert he.curve_name == canonical
    assert he.get_stats()["curve"] == canonical


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_backend_is_shared_per_curve(curve):
    assert get_backend(curve) is get_backend(curve)


@pytest.mark.parametrize("curve", WEIERSTRASS_CURVES)
def test_weierstrass_curves_use_tinyec(curve):
    """tinyec supplies the curve parameters and the public point type."""
    from tinyec.ec import Point

    backend = get_backend(curve)
    assert isinstance(backend, WeierstrassBackend)
    assert isinstance(backend.base_mul(7), Point)
    assert backend.backend == "tinyec"
    assert backend.family == "weierstrass"
    assert backend.cofactor == 1
    assert backend.point_encoding == "sec1-compressed"


@pytest.mark.parametrize("curve", EDWARDS_CURVES)
def test_edwards_curves_use_ecdsa(curve):
    backend = get_backend(curve)
    assert isinstance(backend, EdwardsBackend)
    assert backend.backend == "ecdsa"
    assert backend.family == "edwards"
    assert backend.point_encoding == "rfc8032"


@pytest.mark.parametrize(
    "curve,field_bits,order_bits,cofactor",
    [
        ("secp256r1", 256, 256, 1),
        ("secp384r1", 384, 384, 1),
        ("secp521r1", 521, 521, 1),
        ("Ed25519", 255, 253, 8),
        ("Ed448", 448, 446, 4),
    ],
)
def test_curve_parameters(curve, field_bits, order_bits, cofactor):
    backend = get_backend(curve)
    assert backend.field_bits == field_bits
    assert backend.order_bits == order_bits
    assert backend.cofactor == cofactor


@pytest.mark.parametrize(
    "curve,strength",
    [("secp256r1", 128), ("Ed25519", 128), ("secp384r1", 192),
     ("Ed448", 224), ("secp521r1", 256)],
)
def test_documented_security_strength(curve, strength):
    """The strengths the evaluation reports alongside the timings."""
    assert get_backend(curve).describe()["security_strength_bits"] == strength


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_describe_shape(curve):
    info = get_backend(curve).describe()
    for key in ("curve", "display_name", "family", "backend", "arithmetic",
                "field_bits", "order_bits", "cofactor", "point_encoding",
                "cache_encoding", "point_encoding_version"):
        assert key in info
    assert info["point_encoding_version"] == POINT_ENCODING_VERSION


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_resolve_backend_accepts_several_forms(curve):
    backend = get_backend(curve)
    he = ElGamalHE(curve_name=curve, max_message=4, decode_strategy="bsgs",
                   show_progress=False)
    assert resolve_backend(backend) is backend
    assert resolve_backend(curve) is backend
    assert resolve_backend(he) is backend
    assert resolve_backend(he.curve) is backend


def test_unknown_curve_rejected():
    with pytest.raises(UnsupportedCurveError):
        get_backend("not-a-real-curve")
    with pytest.raises(UnsupportedCurveError):
        ElGamalHE(curve_name="not-a-real-curve", max_message=4,
                  show_progress=False)


def test_non_string_curve_rejected():
    with pytest.raises(UnsupportedCurveError):
        canonical_curve_name(object())


def test_other_tinyec_curves_work():
    """Any curve in tinyec's registry can be used under its registry name."""
    he = ElGamalHE(curve_name="brainpoolP256r1", max_message=10,
                   decode_strategy="bsgs", show_progress=False)
    assert he.curve_name == "brainpoolP256r1"
    assert isinstance(he.backend_impl, WeierstrassBackend)
    priv, pub = he.generate_keypair()
    assert he.decrypt(priv, he.encrypt(pub, -7)) == -7


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_sym_coords_split_a_point_into_shared_and_flipped_parts(curve):
    """``u`` is shared by P and -P; ``v`` is negated, so its parity differs."""
    backend = get_backend(curve)
    prime = backend.field_prime
    for k in (1, 2, 9, 12345, backend.order - 7):
        point = backend.base_mul(k)
        u, v = backend.sym_coords(point)
        nu, nv = backend.sym_coords(backend.neg(point))
        assert isinstance(u, int) and isinstance(v, int)
        assert nu == u
        assert (v + nv) % prime == 0 and v != nv
        assert backend.signed_key(point) == (u, v & 1)
        assert backend.signed_key(backend.neg(point)) == (u, (v & 1) ^ 1)


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_identity_has_a_sym_key_no_other_point_shares(curve):
    backend = get_backend(curve)
    identity_key = backend.signed_key(backend.identity)
    assert identity_key[1] == 0
    for k in range(1, 40):
        assert backend.signed_key(backend.base_mul(k))[0] != identity_key[0]


@pytest.mark.parametrize("curve", ALL_CURVES)
@pytest.mark.parametrize("block", [1, 2, 5])
def test_batched_stepper_matches_one_at_a_time_arithmetic(curve, block):
    """The single-inversion block must agree with plain additions everywhere,
    including the centres where the affine chord formula is undefined: the
    identity, a centre equal to +-j*step, and a doubling."""
    from elgamal_he.backends.base import Stepper

    backend = get_backend(curve)
    for step_k in (1, 7, backend.order - 3):
        step = backend.base_mul(step_k)
        fast = backend.stepper(step, block)
        slow = Stepper(backend, step, block)
        assert type(fast) is not Stepper
        centres = [0, 1, step_k, 2 * step_k, -step_k, block * step_k,
                   -block * step_k, 99991, backend.order // 3]
        for centre_k in centres:
            centre = backend.base_mul(centre_k)
            expected = [
                backend.sym_coords(backend.base_mul(centre_k + j * step_k))
                for j in range(-block, block + 1)
            ]
            assert fast.sym_coords(centre) == expected
            assert slow.sym_coords(centre) == expected
            assert fast.sym_keys(centre) == [u for u, _v in expected]
            for j in range(-block, block + 1):
                assert backend.sym_coords(fast.point(centre, j)) == expected[block + j]
        assert backend.sym_coords(fast.span) == backend.sym_coords(
            backend.base_mul((2 * block + 1) * step_k)
        )


@pytest.mark.parametrize("curve", WEIERSTRASS_CURVES + ["secp224r1", "brainpoolP256r1"])
def test_weierstrass_arithmetic_matches_tinyec_operators(curve):
    """The backend does not compute with tinyec's operators; its results
    must still be exactly theirs."""
    import random

    backend = get_backend(curve)
    native = backend.curve
    rng = random.Random(20261224)
    n = backend.order
    g = native.g

    def same(ours, theirs):
        return (ours.x, ours.y) == (theirs.x, theirs.y)

    for _ in range(4):
        k1, k2 = rng.randrange(1, n), rng.randrange(1, n)
        p1, p2 = k1 * g, k2 * g                      # tinyec arithmetic
        assert same(backend.base_mul(k1), p1)
        assert same(backend.scalar_mul(k2, p1), k2 * p1)
        assert same(backend.scalar_mul(-k2, p1), (n - k2) * p1)
        assert same(backend.add(p1, p2), p1 + p2)
        assert same(backend.add(p1, p1), p1 + p1)    # doubling
        assert same(backend.sub(p1, p2), p1 - p2)
        assert backend.is_identity(backend.add(p1, backend.neg(p1)))
    for small in (0, 1, 2, 3, 17, 65537, n - 1, n, n + 5, -1, -2):
        expected = (small % n) * g
        assert same(backend.base_mul(small), expected)
        assert same(backend.scalar_mul(small, g), expected)


@pytest.mark.parametrize("curve", WEIERSTRASS_CURVES)
def test_identity_plus_identity_is_the_identity(curve):
    """tinyec's own ``Inf + Inf`` raises TypeError; the backend's must not."""
    backend = get_backend(curve)
    o = backend.identity
    assert backend.is_identity(backend.add(o, o))
    assert backend.is_identity(backend.sub(o, o))
    assert backend.is_identity(backend.scalar_mul(5, o))


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_results_are_plain_python_integers(curve):
    """gmpy2, when installed, must never leak into coordinates or encodings."""
    backend = get_backend(curve)
    point = backend.add(backend.base_mul(12345), backend.generator)
    for value in backend.sym_coords(point):
        assert type(value) is int
    assert type(backend.encode_point(point)) is bytes
    stepper = backend.stepper(backend.generator, 3)
    for u, v in stepper.sym_coords(point):
        assert type(u) is int and type(v) is int
    assert all(type(u) is int for u in stepper.sym_keys(point))


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_backend_conforms_to_interface(curve):
    backend = get_backend(curve)
    assert isinstance(backend, GroupBackend)
    g, o = backend.generator, backend.identity
    assert backend.is_identity(o)
    assert not backend.is_identity(g)
    assert backend.point_key(backend.add(g, o)) == backend.point_key(g)
    assert backend.is_identity(backend.add(g, backend.neg(g)))
    assert backend.point_key(backend.scalar_mul(3, g)) == \
        backend.point_key(backend.base_mul(3))
    assert backend.point_key(backend.scalar_mul(-3, g)) == \
        backend.point_key(backend.neg(backend.base_mul(3)))
    assert backend.is_identity(backend.scalar_mul(0, g))
    assert backend.is_identity(backend.scalar_mul(0, o))
    assert backend.is_identity(backend.base_mul(backend.order))
    assert backend.point_key(backend.sub(backend.base_mul(5), g)) == \
        backend.point_key(backend.base_mul(4))


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_no_fips_approval_claim_in_metadata(curve):
    blob = repr(get_backend(curve).describe()).lower()
    assert "fips-compliant elgamal" not in blob
    assert "nist-approved elgamal" not in blob
    assert "experimental curve" not in blob


_MIX = ["secp256r1", "secp384r1", "Ed25519", "Ed448"]


@pytest.mark.parametrize("mine", _MIX)
@pytest.mark.parametrize("other", _MIX)
def test_points_of_another_curve_are_refused(mine, other):
    """Mixing curves is a programming error; it must never yield a garbage result."""
    if mine == other:
        pytest.skip("same curve")
    a, b = get_backend(mine), get_backend(other)
    foreign = b.base_mul(5)
    for attempt in (
        lambda: a.add(a.generator, foreign),
        lambda: a.add(foreign, a.identity),
        lambda: a.neg(foreign),
        lambda: a.scalar_mul(5, foreign),
        lambda: a.scalar_mul(0, foreign),
    ):
        with pytest.raises(PointValidationError, match="curve"):
            attempt()

    he_a = ElGamalHE(mine, 10, "bsgs")
    he_b = ElGamalHE(other, 10, "bsgs")
    priv_a, pub_a = he_a.generate_keypair()
    _priv_b, pub_b = he_b.generate_keypair()
    ct_a, ct_b = he_a.encrypt(pub_a, 1), he_b.encrypt(pub_b, 1)
    for attempt in (
        lambda: he_a.add(ct_a, ct_b),
        lambda: he_a.add(ct_b, ct_a),
        lambda: he_a.subtract(ct_a, ct_b),
        lambda: he_a.subtract(ct_b, ct_a),
        lambda: he_a.scalar_multiply(ct_b, 3),
        lambda: he_a.scalar_multiply(ct_b, 0),
        lambda: he_a.add_constant(ct_b, 1),
        lambda: he_a.re_randomize(pub_a, ct_b),
        lambda: he_a.decrypt(priv_a, ct_b),
        lambda: he_a.encrypt(pub_b, 1),
        lambda: he_a.validate_public_key(pub_b),
    ):
        with pytest.raises(PointValidationError):
            attempt()


def test_equal_but_distinct_curve_objects_are_accepted():
    """tinyec builds a new curve object on every registry lookup."""
    from tinyec import registry

    backend = get_backend("secp256r1")
    foreign = 7 * registry.get_curve("secp256r1").g
    assert backend.point_key(backend.add(foreign, backend.generator)) == \
        backend.point_key(backend.base_mul(8))
