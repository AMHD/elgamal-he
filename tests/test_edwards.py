"""Edwards-specific validation tests (Ed25519 / Ed448).

These cover what the Weierstrass curves do not need: cofactor > 1 means a
valid curve point is not necessarily a group element we accept, and RFC 8032
encodings have canonicality rules that a length check alone does not enforce.

Terminology: Ed25519 and Ed448 are the NIST-specified Edwards25519 and
Edwards448 curves (FIPS 186-5, SP 800-186), whose NIST-approved usage is
EdDSA.  Their use here as the group underlying additively homomorphic
ElGamal is a research instantiation, not a FIPS-approved ElGamal mode.
"""

import pytest
from ecdsa import ellipticcurve as _ec

from elgamal_he import ElGamalHE
from elgamal_he.backends import get_backend
from elgamal_he.backends.edwards import EdwardsBackend
from elgamal_he.exceptions import PointValidationError, SerializationError
from elgamal_he.serialization import (
    bytes_to_point,
    ciphertext_to_bytes,
    bytes_to_ciphertext,
    hex_to_public_key,
    point_to_bytes,
)

from _curves import EDWARDS_CURVES, WEIERSTRASS_CURVES

pytestmark = pytest.mark.parametrize("curve", EDWARDS_CURVES)


@pytest.fixture
def backend(curve):
    return get_backend(curve)


# --------------------------------------------------------------------- #
# Backend identity
# --------------------------------------------------------------------- #

class TestBackendShape:
    def test_is_an_edwards_backend(self, backend, curve):
        assert isinstance(backend, EdwardsBackend)
        assert backend.family == "edwards"
        assert backend.backend == "ecdsa"
        assert backend.point_encoding == "rfc8032"
        assert backend.name == curve

    def test_cofactor_is_as_specified(self, backend, curve):
        assert backend.cofactor == {"Ed25519": 8, "Ed448": 4}[curve]

    def test_order_is_prime_order_of_the_base_point(self, backend):
        assert backend.is_identity(backend.base_mul(backend.order))
        assert not backend.is_identity(backend.base_mul(backend.order - 1))

    def test_encoding_length_matches_rfc8032(self, backend, curve):
        expected = {"Ed25519": 32, "Ed448": 57}[curve]
        assert len(backend.encode_point(backend.generator)) == expected
        assert len(backend.encode_point(backend.identity)) == expected

    def test_documented_status_is_research_not_fips_approved(self, backend):
        status = backend.describe()["fips_status"].lower()
        assert "not a fips-approved elgamal mode" in status
        assert "experimental" not in status


# --------------------------------------------------------------------- #
# Identity normalization
# --------------------------------------------------------------------- #

class TestIdentityNormalization:
    def test_addition_to_identity_is_normalized(self, backend):
        """ecdsa returns a curve-less INFINITY sentinel; it must never leak."""
        g = backend.generator
        result = backend.add(g, backend.neg(g))
        assert backend.is_identity(result)
        assert isinstance(result, _ec.PointEdwards)
        assert backend.encode_point(result) == backend.encode_point(backend.identity)

    def test_scalar_multiplication_to_identity_is_normalized(self, backend):
        for k in (0, backend.order):
            result = backend.scalar_mul(k, backend.generator)
            assert backend.is_identity(result)
            assert isinstance(result, _ec.PointEdwards)

    def test_raw_ecdsa_infinity_is_recognised_as_identity(self, backend):
        assert backend.is_identity(_ec.INFINITY)

    def test_identity_encodes_canonically(self, backend):
        # RFC 8032: the identity is y = 1, x = 0, so the encoding is 0x01
        # followed by zero bytes.
        encoded = backend.encode_point(backend.identity)
        assert encoded[0] == 1
        assert set(encoded[1:]) == {0}

    def test_identity_round_trips(self, backend):
        restored = backend.decode_point(backend.encode_point(backend.identity))
        assert backend.is_identity(restored)


# --------------------------------------------------------------------- #
# Malformed / non-canonical encodings
# --------------------------------------------------------------------- #

class TestMalformedEncodings:
    def test_wrong_length_is_rejected(self, backend):
        good = backend.encode_point(backend.generator)
        for bad in (good[:-1], good + b"\x00", b"", b"\x01"):
            with pytest.raises(SerializationError):
                backend.decode_point(bad)

    def test_non_reduced_y_is_rejected(self, backend):
        """RFC 8032 requires y < p; y = p and y = p + 1 must not decode."""
        enc_len = len(backend.encode_point(backend.generator))
        for value in (backend.field_prime, backend.field_prime + 1):
            data = value.to_bytes(enc_len, "little")
            # The sign bit lives in the top bit; these values leave it clear.
            assert data[-1] & 0x80 == 0
            with pytest.raises(SerializationError):
                backend.decode_point(data)

    def test_negative_zero_x_is_rejected(self, backend):
        """x = 0 with the sign bit set is the non-canonical encoding of a
        point that already has a canonical encoding."""
        identity = bytearray(backend.encode_point(backend.identity))
        identity[-1] |= 0x80
        with pytest.raises(SerializationError):
            backend.decode_point(bytes(identity))

    def test_y_with_no_matching_x_is_rejected(self, backend):
        """Most y values are not the y-coordinate of any curve point."""
        enc_len = len(backend.encode_point(backend.generator))
        rejected = 0
        for y in range(2, 200):
            data = y.to_bytes(enc_len, "little")
            try:
                backend.decode_point(data)
            except (SerializationError, PointValidationError):
                rejected += 1
        assert rejected > 0

    def test_all_zero_encoding_is_rejected(self, backend):
        enc_len = len(backend.encode_point(backend.generator))
        with pytest.raises((SerializationError, PointValidationError)):
            backend.decode_point(b"\x00" * enc_len)


# --------------------------------------------------------------------- #
# Low-order points and subgroup discipline
# --------------------------------------------------------------------- #

class TestSubgroupDiscipline:
    def test_order_two_point_is_a_curve_point_but_rejected(self, backend):
        """(0, -1) satisfies the curve equation and has order two, so it is
        the case that cofactor clearing would hide."""
        encoded = backend.order_two_point()
        raw = _ec.PointEdwards.from_bytes(
            backend.curve, encoded, order=backend.order
        )
        assert backend.curve.contains_point(int(raw.x()), int(raw.y()))
        assert backend.is_identity(backend.scalar_mul(2, raw))
        assert not backend.is_identity(raw)
        with pytest.raises(PointValidationError):
            backend.decode_point(encoded)

    def test_low_order_points_are_rejected(self, backend):
        points = backend.low_order_points()
        assert len(points) >= 1
        for encoded in points:
            with pytest.raises(PointValidationError):
                backend.decode_point(encoded)

    def test_low_order_points_are_not_silently_cofactor_cleared(self, backend):
        for encoded in backend.low_order_points():
            with pytest.raises(PointValidationError):
                bytes_to_point(backend, encoded)

    def test_mixed_order_point_is_rejected(self, backend):
        """G + T for the order-two point T is on the curve, is not itself low
        order, and is still outside the prime-order subgroup."""
        raw_torsion = _ec.PointEdwards.from_bytes(
            backend.curve, backend.order_two_point(), order=backend.order
        )
        coords = backend._ext_add(
            backend._coords(backend.generator), backend._coords(raw_torsion)
        )
        encoded = backend._encode_coords(coords)
        mixed = _ec.PointEdwards.from_bytes(backend.curve, encoded,
                                            order=backend.order)
        assert backend.curve.contains_point(int(mixed.x()), int(mixed.y()))
        assert not backend.is_identity(mixed)
        assert not backend.in_prime_order_subgroup(mixed)
        with pytest.raises(PointValidationError):
            backend.decode_point(encoded)

    def test_library_fast_scalar_mul_cannot_be_used_for_the_subgroup_test(
        self, backend
    ):
        """Why validation uses the complete formula.

        ``python-ecdsa`` short-circuits scalar multiplication to infinity
        whenever the extended coordinate X or T is zero, so ``n * P`` computed
        with it reports the identity for the order-two point.  The exact test
        does not.
        """
        raw_torsion = _ec.PointEdwards.from_bytes(
            backend.curve, backend.order_two_point(), order=backend.order
        )
        assert backend.is_identity(backend.scalar_mul(backend.order, raw_torsion))
        assert not backend.in_prime_order_subgroup(raw_torsion)

    def test_validate_point_accepts_subgroup_members(self, backend):
        for k in (1, 2, 12345, backend.order - 1):
            backend.validate_point(backend.base_mul(k), allow_identity=False)

    def test_identity_allowed_for_ciphertext_components_only(self, backend):
        backend.validate_point(backend.identity, allow_identity=True)
        with pytest.raises(PointValidationError):
            backend.validate_point(backend.identity, allow_identity=False)

    def test_ciphertext_with_low_order_component_is_rejected(self, backend):
        """A tampered ciphertext whose c1 is a low-order point must not be
        accepted; the deserializer refuses it rather than cofactor clearing."""
        he = ElGamalHE(curve_name=backend.name, max_message=20,
                       decode_strategy="bsgs", show_progress=False)
        _, pub = he.generate_keypair()
        ct = he.encrypt(pub, 3)
        good = ciphertext_to_bytes(ct)
        c1_len = int.from_bytes(good[:2], "big")
        bad = good[:2] + backend.low_order_points()[0] + good[2 + c1_len:]
        with pytest.raises(PointValidationError):
            bytes_to_ciphertext(backend, bad)


# --------------------------------------------------------------------- #
# Public keys
# --------------------------------------------------------------------- #

class TestPublicKeys:
    def test_identity_public_key_is_rejected(self, backend):
        he = ElGamalHE(curve_name=backend.name, max_message=10,
                       decode_strategy="bsgs", show_progress=False)
        with pytest.raises(PointValidationError):
            he.validate_public_key(backend.identity)
        with pytest.raises(PointValidationError):
            hex_to_public_key(backend, point_to_bytes(backend.identity).hex())

    def test_low_order_public_key_is_rejected(self, backend):
        for encoded in backend.low_order_points():
            with pytest.raises(PointValidationError):
                hex_to_public_key(backend, encoded.hex())

    def test_generated_public_key_validates(self, backend):
        he = ElGamalHE(curve_name=backend.name, max_message=10,
                       decode_strategy="bsgs", show_progress=False)
        _, pub = he.generate_keypair()
        he.validate_public_key(pub)


# --------------------------------------------------------------------- #
# ElGamal key generation is not EdDSA key generation
# --------------------------------------------------------------------- #

class TestNotEdDSAKeyGeneration:
    def test_private_keys_are_uniform_in_1_to_n_minus_1(self, backend):
        """EdDSA clamping would force the low bits to zero and pin a high
        bit; ElGamal scalars here are plain uniform draws from [1, n-1]."""
        he = ElGamalHE(curve_name=backend.name, max_message=4,
                       decode_strategy="bsgs", show_progress=False)
        keys = [he.generate_keypair()[0] for _ in range(64)]
        assert all(1 <= k <= backend.order - 1 for k in keys)
        cofactor = backend.cofactor
        # Clamped EdDSA scalars are all divisible by the cofactor; uniform
        # draws are not.
        assert any(k % cofactor != 0 for k in keys)
        # Clamping also fixes the top bit of the scalar; uniform draws vary.
        assert len({k.bit_length() for k in keys}) > 1

    def test_encryption_randomness_varies(self, backend):
        he = ElGamalHE(curve_name=backend.name, max_message=4,
                       decode_strategy="bsgs", show_progress=False)
        _, pub = he.generate_keypair()
        c1_keys = {backend.point_key(he.encrypt(pub, 1)[0]) for _ in range(16)}
        assert len(c1_keys) == 16


# --------------------------------------------------------------------- #
# Cross-family rejection
# --------------------------------------------------------------------- #

class TestCrossFamily:
    @pytest.mark.parametrize("other", WEIERSTRASS_CURVES)
    def test_weierstrass_ciphertext_does_not_load_under_edwards(
        self, backend, other
    ):
        he = ElGamalHE(curve_name=other, max_message=10,
                       decode_strategy="bsgs", show_progress=False)
        _, pub = he.generate_keypair()
        data = ciphertext_to_bytes(he.encrypt(pub, 3))
        with pytest.raises((SerializationError, PointValidationError)):
            bytes_to_ciphertext(backend, data)

    @pytest.mark.parametrize("other", WEIERSTRASS_CURVES)
    def test_edwards_ciphertext_does_not_load_under_weierstrass(
        self, backend, other
    ):
        he = ElGamalHE(curve_name=backend.name, max_message=10,
                       decode_strategy="bsgs", show_progress=False)
        _, pub = he.generate_keypair()
        data = ciphertext_to_bytes(he.encrypt(pub, 3))
        with pytest.raises((SerializationError, PointValidationError)):
            bytes_to_ciphertext(get_backend(other), data)

    def test_edwards_points_do_not_cross_between_ed25519_and_ed448(self, backend):
        other = "Ed448" if backend.name == "Ed25519" else "Ed25519"
        encoded = backend.encode_point(backend.base_mul(7))
        with pytest.raises((SerializationError, PointValidationError)):
            get_backend(other).decode_point(encoded)
