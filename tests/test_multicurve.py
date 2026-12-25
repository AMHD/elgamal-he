"""Cross-curve behavioural matrix.

Every test here runs against all five supported configurations
(secp256r1, secp384r1, secp521r1, Ed25519, Ed448) and, where the recovery
strategy is relevant, against both the table and BSGS solvers: the ElGamal
semantics are the same on every curve.
"""

import pytest

from elgamal_he import ElGamalHE
from elgamal_he.backends import CANONICAL_CURVES, get_backend
from elgamal_he.discrete_log import BSGSSolver, TableLookupSolver
from elgamal_he.exceptions import (
    CacheMismatchError,
    DecryptionError,
    MessageOutOfRangeError,
    PointValidationError,
    SerializationError,
)
from elgamal_he.fixed_point import (
    add_constant_float,
    add_float,
    decrypt_float,
    encrypt_float,
    re_randomize_float,
    scalar_multiply_float,
    subtract_float,
)
from elgamal_he.serialization import (
    bytes_to_ciphertext,
    bytes_to_point,
    ciphertext_to_bytes,
    ciphertext_to_dict,
    ciphertext_to_hex,
    ciphertext_to_json,
    ciphertext_to_tagged_bytes,
    dict_to_ciphertext,
    hex_to_ciphertext,
    hex_to_public_key,
    json_to_ciphertext,
    point_to_bytes,
    public_key_to_hex,
    tagged_bytes_to_ciphertext,
)

from _curves import ALL_CURVES, CURVE_MAX_MESSAGE, STRATEGIES

BOUND = CURVE_MAX_MESSAGE

pytestmark = pytest.mark.parametrize("curve", ALL_CURVES)


@pytest.fixture
def he(curve, strategy, curve_he_factory):
    return curve_he_factory(curve, strategy)


@pytest.fixture
def keys(he):
    return he.generate_keypair()


# --------------------------------------------------------------------- #
# Key generation
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", ["bsgs"])
class TestKeyGeneration:
    def test_private_key_is_in_range(self, he, keys):
        priv, _ = keys
        assert 1 <= priv <= he.backend_impl.order - 1

    def test_public_key_is_private_times_g(self, he, keys):
        priv, pub = keys
        backend = he.backend_impl
        assert backend.point_key(pub) == backend.point_key(backend.base_mul(priv))

    def test_public_key_is_in_prime_order_subgroup(self, he, keys):
        _, pub = keys
        # n*Q == O, and Q itself is not the identity.
        he.backend_impl.validate_point(pub, allow_identity=False)
        assert he.backend_impl.is_identity(
            he.backend_impl.scalar_mul(he.backend_impl.order, pub)
        )

    def test_keys_differ_between_calls(self, he):
        assert he.generate_keypair()[0] != he.generate_keypair()[0]

    def test_identity_public_key_is_rejected(self, he):
        with pytest.raises(PointValidationError):
            he.validate_public_key(he.backend_impl.identity)


# --------------------------------------------------------------------- #
# Encryption / decryption round trips
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", STRATEGIES)
class TestRoundTrip:
    @pytest.mark.parametrize(
        "m", [0, 1, -1, 2, -2, 7, -7, BOUND - 1, -(BOUND - 1), BOUND, -BOUND]
    )
    def test_signed_round_trip(self, he, keys, m):
        priv, pub = keys
        assert he.decrypt(priv, he.encrypt(pub, m)) == m

    def test_boundaries(self, he, keys):
        priv, pub = keys
        for m in (BOUND, -BOUND):
            assert he.decrypt(priv, he.encrypt(pub, m)) == m

    @pytest.mark.parametrize("m", [BOUND + 1, -(BOUND + 1)])
    def test_out_of_range_rejected(self, he, keys, m):
        _, pub = keys
        with pytest.raises(MessageOutOfRangeError):
            he.encrypt(pub, m)

    def test_wrong_key_raises(self, he, keys):
        _, pub = keys
        other_priv, _ = he.generate_keypair()
        with pytest.raises(DecryptionError):
            he.decrypt(other_priv, he.encrypt(pub, 5))

    def test_ciphertexts_are_randomized(self, he, keys):
        _, pub = keys
        backend = he.backend_impl
        a, b = he.encrypt(pub, 9), he.encrypt(pub, 9)
        assert backend.point_key(a[0]) != backend.point_key(b[0])

    def test_vector_round_trip(self, he, keys):
        priv, pub = keys
        values = [0, 3, -3, BOUND, -BOUND]
        assert he.decrypt_vector(priv, he.encrypt_vector(pub, values)) == values


# --------------------------------------------------------------------- #
# Homomorphic operations
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", STRATEGIES)
class TestHomomorphic:
    @pytest.mark.parametrize("a,b", [(20, 9), (-20, 9), (20, -9), (-20, -9), (0, 0)])
    def test_add(self, he, keys, a, b):
        priv, pub = keys
        assert he.decrypt(priv, he.add(he.encrypt(pub, a), he.encrypt(pub, b))) == a + b

    @pytest.mark.parametrize("a,b", [(20, 9), (-20, 9), (9, 20), (-9, -20)])
    def test_subtract(self, he, keys, a, b):
        priv, pub = keys
        assert he.decrypt(
            priv, he.subtract(he.encrypt(pub, a), he.encrypt(pub, b))
        ) == a - b

    @pytest.mark.parametrize("k", [0, 1, 2, 3, -1, -2, -3])
    def test_scalar_multiply(self, he, keys, k):
        priv, pub = keys
        m = 7
        assert he.decrypt(priv, he.scalar_multiply(he.encrypt(pub, m), k)) == k * m

    @pytest.mark.parametrize("c", [0, 5, -5, BOUND, -BOUND])
    def test_add_constant(self, he, keys, c):
        priv, pub = keys
        base = 0 if abs(c) == BOUND else 4
        assert he.decrypt(priv, he.add_constant(he.encrypt(pub, base), c)) == base + c

    def test_re_randomize_preserves_plaintext_and_changes_bytes(self, he, keys):
        priv, pub = keys
        backend = he.backend_impl
        ct = he.encrypt(pub, -11)
        rr = he.re_randomize(pub, ct)
        assert he.decrypt(priv, rr) == -11
        assert backend.point_key(rr[0]) != backend.point_key(ct[0])
        assert backend.point_key(rr[1]) != backend.point_key(ct[1])

    def test_chained_operations(self, he, keys):
        priv, pub = keys
        a, b, c = he.encrypt(pub, 10), he.encrypt(pub, 6), he.encrypt(pub, -4)
        result = he.scalar_multiply(he.subtract(he.add(a, b), c), 2)
        assert he.decrypt(priv, result) == 2 * ((10 + 6) - (-4))


# --------------------------------------------------------------------- #
# Identity-point handling, on every backend
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", STRATEGIES)
class TestIdentity:
    def test_scalar_multiply_by_zero_gives_identity_c1_and_decrypts_to_zero(
        self, he, keys
    ):
        priv, pub = keys
        result = he.scalar_multiply(he.encrypt(pub, 23), 0)
        assert he.backend_impl.is_identity(result[0])
        assert he.decrypt(priv, result) == 0

    def test_subtract_ciphertext_from_itself(self, he, keys):
        priv, pub = keys
        ct = he.encrypt(pub, 17)
        result = he.subtract(ct, ct)
        assert he.backend_impl.is_identity(result[0])
        assert he.decrypt(priv, result) == 0

    @pytest.mark.parametrize("k", [1, -1, 13, -13, BOUND, -BOUND])
    def test_identity_c1_with_nonzero_plaintext(self, he, keys, k):
        """c1 = O must not be shortcut to plaintext zero: c2 can still encode
        a non-zero message."""
        priv, pub = keys
        zero_ct = he.scalar_multiply(he.encrypt(pub, 23), 0)
        result = he.add_constant(zero_ct, k)
        assert he.backend_impl.is_identity(result[0])
        got = he.decrypt(priv, result)
        assert got == k
        assert got != 0

    def test_identity_round_trips_through_serialization(self, he):
        backend = he.backend_impl
        encoded = point_to_bytes(backend.identity)
        restored = bytes_to_point(backend, encoded)
        assert backend.is_identity(restored)

    def test_identity_c1_ciphertext_round_trips(self, he, keys):
        priv, pub = keys
        ct = he.scalar_multiply(he.encrypt(pub, 23), 0)
        restored = bytes_to_ciphertext(he.backend_impl, ciphertext_to_bytes(ct))
        assert he.backend_impl.is_identity(restored[0])
        assert he.decrypt(priv, restored) == 0


# --------------------------------------------------------------------- #
# Both recovery strategies
# --------------------------------------------------------------------- #

class TestRecoveryStrategies:
    @pytest.mark.parametrize("k", [0, 1, -1, 29, -29, BOUND, -BOUND])
    def test_table_and_bsgs_agree(self, curve, k):
        backend = get_backend(curve)
        table = TableLookupSolver(backend, BOUND, show_progress=False)
        bsgs = BSGSSolver(backend, BOUND, show_progress=False)
        point = backend.base_mul(k)
        assert table.solve_signed(point) == bsgs.solve_signed(point) == k

    def test_solvers_reject_out_of_range_point(self, curve):
        backend = get_backend(curve)
        far = backend.base_mul(BOUND + 5000)
        for solver in (
            TableLookupSolver(backend, BOUND, show_progress=False),
            BSGSSolver(backend, BOUND, show_progress=False),
        ):
            with pytest.raises(DecryptionError):
                solver.solve_signed(far)

    def test_solve_rejects_negative_result(self, curve):
        backend = get_backend(curve)
        negative = backend.base_mul(-5)
        for solver in (
            TableLookupSolver(backend, BOUND, show_progress=False),
            BSGSSolver(backend, BOUND, show_progress=False),
        ):
            with pytest.raises(DecryptionError):
                solver.solve(negative)


# --------------------------------------------------------------------- #
# Serialization
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", ["bsgs"])
class TestSerialization:
    @pytest.mark.parametrize("m", [0, 1, -1, 31, -31, BOUND, -BOUND])
    def test_ciphertext_bytes_round_trip(self, he, keys, m):
        priv, pub = keys
        ct = he.encrypt(pub, m)
        restored = bytes_to_ciphertext(he.backend_impl, ciphertext_to_bytes(ct))
        assert he.decrypt(priv, restored) == m

    def test_hex_dict_json_round_trip(self, he, keys):
        priv, pub = keys
        ct = he.encrypt(pub, -19)
        b = he.backend_impl
        assert he.decrypt(priv, hex_to_ciphertext(b, ciphertext_to_hex(ct))) == -19
        assert he.decrypt(priv, dict_to_ciphertext(b, ciphertext_to_dict(ct))) == -19
        assert he.decrypt(priv, json_to_ciphertext(b, ciphertext_to_json(ct))) == -19

    def test_tagged_envelope_round_trip(self, he, keys):
        priv, pub = keys
        ct = he.encrypt(pub, 21)
        blob = ciphertext_to_tagged_bytes(ct)
        assert he.decrypt(priv, tagged_bytes_to_ciphertext(blob)) == 21
        assert he.decrypt(priv, tagged_bytes_to_ciphertext(blob, he.backend_impl)) == 21

    def test_dict_carries_curve_tag(self, he, keys):
        _, pub = keys
        d = ciphertext_to_dict(he.encrypt(pub, 1))
        assert d["curve"] == he.curve_name
        assert d["backend"] == he.backend_impl.backend
        assert d["encoding"] == he.backend_impl.point_encoding

    def test_public_key_round_trip(self, he, keys):
        _, pub = keys
        restored = hex_to_public_key(he.backend_impl, public_key_to_hex(pub))
        assert he.backend_impl.point_key(restored) == he.backend_impl.point_key(pub)

    def test_identity_public_key_hex_is_rejected(self, he):
        b = he.backend_impl
        with pytest.raises(PointValidationError):
            hex_to_public_key(b, point_to_bytes(b.identity).hex())

    def test_canonical_ciphertext_size_is_stable(self, he, keys):
        _, pub = keys
        sizes = {len(ciphertext_to_bytes(he.encrypt(pub, m))) for m in (1, -1, 7)}
        assert len(sizes) == 1

    def test_garbage_bytes_rejected(self, he):
        with pytest.raises((SerializationError, PointValidationError)):
            bytes_to_ciphertext(he.backend_impl, b"\x99" * 10)


# --------------------------------------------------------------------- #
# Cross-curve and cross-family rejection
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", ["bsgs"])
class TestCrossCurveRejection:
    def test_ciphertext_bytes_do_not_load_under_another_curve(self, he, keys):
        _, pub = keys
        data = ciphertext_to_bytes(he.encrypt(pub, 3))
        for other in CANONICAL_CURVES:
            if other == he.curve_name:
                continue
            with pytest.raises((SerializationError, PointValidationError)):
                bytes_to_ciphertext(get_backend(other), data)

    def test_tagged_envelope_pinned_to_wrong_curve_is_rejected(self, he, keys):
        _, pub = keys
        blob = ciphertext_to_tagged_bytes(he.encrypt(pub, 3))
        for other in CANONICAL_CURVES:
            if other == he.curve_name:
                continue
            with pytest.raises(SerializationError):
                tagged_bytes_to_ciphertext(blob, get_backend(other))

    def test_dict_tag_mismatch_is_rejected(self, he, keys):
        _, pub = keys
        d = ciphertext_to_dict(he.encrypt(pub, 3))
        for other in CANONICAL_CURVES:
            if other == he.curve_name:
                continue
            with pytest.raises(SerializationError):
                dict_to_ciphertext(get_backend(other), d)


# --------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------- #

class TestCache:
    def _save(self, path, curve, bound):
        from elgamal_he import cache as cache_module

        solver = TableLookupSolver(get_backend(curve), bound, show_progress=False)
        cache_module.save_table(path, curve, bound, solver.export_table(),
                                solver.layout())
        return solver

    def test_cache_round_trip(self, curve, tmp_path):
        from elgamal_he import cache as cache_module

        backend = get_backend(curve)
        path = tmp_path / "table.cache"
        self._save(path, curve, 40)
        table, layout = cache_module.load_table(path, curve, 40)
        restored = TableLookupSolver.from_exported_table(backend, 40, table,
                                                         layout=layout)
        for m in (0, 1, 20, 40):
            assert restored.solve(restored.encode(m)) == m
            assert restored.solve_signed(backend.base_mul(-m)) == -m

    def test_full_verification_accepts_a_good_cache(self, curve, tmp_path):
        from elgamal_he import cache as cache_module

        backend = get_backend(curve)
        path = tmp_path / "table.cache"
        self._save(path, curve, 20)
        table, layout = cache_module.load_table(path, curve, 20)
        restored = TableLookupSolver.from_exported_table(
            backend, 20, table, layout=layout, verify="full"
        )
        assert restored.solve(restored.encode(20)) == 20

    def test_cache_does_not_load_under_another_curve(self, curve, tmp_path):
        from elgamal_he import cache as cache_module

        path = tmp_path / "table.cache"
        self._save(path, curve, 20)
        for other in CANONICAL_CURVES:
            if other == curve:
                continue
            with pytest.raises(CacheMismatchError):
                cache_module.load_table(path, other, 20)
        with pytest.raises(CacheMismatchError):
            cache_module.load_table(path, curve, 21)

    def test_table_bytes_of_one_curve_fail_verification_under_another(
        self, curve, tmp_path
    ):
        """Even with the header out of the picture, a table is only usable
        with the curve it was built for."""
        other = "Ed25519" if curve != "Ed25519" else "secp256r1"
        solver = TableLookupSolver(get_backend(curve), 20, show_progress=False)
        with pytest.raises(CacheMismatchError):
            TableLookupSolver.from_exported_table(
                get_backend(other), 20, solver.export_table()
            )

    def test_end_to_end_cached_instance(self, curve, tmp_path):
        path = tmp_path / "table.cache"
        first = ElGamalHE(curve_name=curve, max_message=30, decode_strategy="table",
                          show_progress=False, cache_path=str(path))
        assert path.is_file()
        second = ElGamalHE(curve_name=curve, max_message=30, decode_strategy="table",
                           show_progress=False, cache_path=str(path))
        assert second.loaded_from_cache
        priv, pub = second.generate_keypair()
        for m in (0, 30, -30, 11, -11):
            assert second.decrypt(priv, second.encrypt(pub, m)) == m
        assert first.get_stats()["table_entries"] == 31


# --------------------------------------------------------------------- #
# Fixed point
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", STRATEGIES)
class TestFixedPoint:
    def test_float_round_trip(self, he, keys):
        priv, pub = keys
        ef = encrypt_float(he, pub, 1.25, precision=1)
        assert decrypt_float(he, priv, ef) == pytest.approx(1.2, abs=0.11)

    def test_float_add_subtract(self, he, keys):
        priv, pub = keys
        a = encrypt_float(he, pub, 2.1, precision=1)
        b = encrypt_float(he, pub, -0.7, precision=1)
        assert decrypt_float(he, priv, add_float(he, a, b)) == pytest.approx(1.4)
        assert decrypt_float(he, priv, subtract_float(he, a, b)) == pytest.approx(2.8)

    def test_float_scalar_and_constant(self, he, keys):
        priv, pub = keys
        a = encrypt_float(he, pub, 1.5, precision=1)
        assert decrypt_float(he, priv, scalar_multiply_float(he, a, 3)) == \
            pytest.approx(4.5)
        assert decrypt_float(
            he, priv, add_constant_float(he, a, -0.5)
        ) == pytest.approx(1.0)

    def test_float_re_randomize(self, he, keys):
        priv, pub = keys
        a = encrypt_float(he, pub, -1.1, precision=1)
        assert decrypt_float(he, priv, re_randomize_float(he, pub, a)) == \
            pytest.approx(-1.1)


# --------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy", ["bsgs"])
class TestStats:
    def test_stats_shape(self, he, curve):
        stats = he.get_stats()
        for key in ("curve", "display_name", "family", "backend", "field_bits",
                    "order_bits", "cofactor", "max_message", "decode_strategy"):
            assert key in stats
        assert stats["curve"] == curve
        assert stats["family"] in ("weierstrass", "edwards")
        assert stats["backend"] in ("tinyec", "ecdsa")

    def test_stats_do_not_claim_nist_approval(self, he):
        blob = repr(he.get_stats()).lower()
        assert "fips-approved elgamal" not in blob
        assert "nist-approved elgamal" not in blob
