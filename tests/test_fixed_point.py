import pytest

from elgamal_he import (
    ElGamalHE,
    MessageOutOfRangeError,
    ScaleMismatchError,
)
from elgamal_he.fixed_point import (
    DEFAULT_PRECISION,
    FixedPointEncoder,
    add_constant_float,
    add_float,
    decrypt_float,
    encrypt_float,
    max_representable_float,
    re_randomize_float,
    scalar_multiply_float,
    subtract_float,
)

PRECISION = 4
TOLERANCE = 1.5 * 10 ** (-PRECISION)  # rounding error inherent to fixed-point encoding


@pytest.fixture(scope="module")
def he():
    # Large enough max_message to leave room for a couple of precision-growing
    # operations (e.g. one float-scalar multiply) without overflowing.
    return ElGamalHE(max_message=10 ** 9, decode_strategy="bsgs", show_progress=False)


@pytest.fixture(scope="module")
def keypair(he):
    return he.generate_keypair()


class TestFixedPointEncoder:
    @pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 3.14159, -3.14159, 0.0001, -0.0001])
    def test_round_trip(self, value):
        encoder = FixedPointEncoder(PRECISION)
        decoded = encoder.decode(encoder.encode(value))
        assert abs(decoded - value) < TOLERANCE

    def test_encode_is_integer(self):
        encoder = FixedPointEncoder(PRECISION)
        assert isinstance(encoder.encode(3.14), int)

    def test_negative_precision_rejected(self):
        with pytest.raises(ValueError):
            FixedPointEncoder(-1)

    def test_zero_precision_is_integer_passthrough(self):
        encoder = FixedPointEncoder(0)
        assert encoder.encode(42.0) == 42
        assert encoder.decode(42) == 42.0


class TestEncryptDecryptFloat:
    @pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 3.14159, -3.14159, 100.5, -100.5])
    def test_round_trip(self, he, keypair, value):
        _, pub = keypair
        priv, _ = keypair
        ef = encrypt_float(he, pub, value, precision=PRECISION)
        assert ef.precision == PRECISION
        decoded = decrypt_float(he, priv, ef)
        assert abs(decoded - value) < TOLERANCE

    def test_default_precision(self, he, keypair):
        priv, pub = keypair
        ef = encrypt_float(he, pub, 2.71828)
        assert ef.precision == DEFAULT_PRECISION
        assert abs(decrypt_float(he, priv, ef) - 2.71828) < 1.5 * 10 ** (-DEFAULT_PRECISION)

    def test_value_too_large_raises_with_helpful_bounds(self, he, keypair):
        _, pub = keypair
        with pytest.raises(MessageOutOfRangeError) as exc_info:
            encrypt_float(he, pub, 1e15, precision=PRECISION)
        assert "1e" in str(exc_info.value) or "1000000000000000" in str(exc_info.value)


class TestHomomorphicFloatOps:
    def test_addition(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        b = encrypt_float(he, pub, 5.75, precision=PRECISION)
        result = add_float(he, a, b)
        assert result.precision == PRECISION
        assert abs(decrypt_float(he, priv, result) - 16.0) < TOLERANCE

    def test_addition_negative_result(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 1.5, precision=PRECISION)
        b = encrypt_float(he, pub, 9.5, precision=PRECISION)
        result = add_float(he, a, add_float(he, a, subtract_float(he, a, b)))
        # a + (a + (a - b)) = 3a - b = 4.5 - 9.5 = -5.0
        assert abs(decrypt_float(he, priv, result) - (-5.0)) < TOLERANCE

    def test_subtraction(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        b = encrypt_float(he, pub, 5.75, precision=PRECISION)
        result = subtract_float(he, a, b)
        assert abs(decrypt_float(he, priv, result) - 4.5) < TOLERANCE

    def test_mismatched_precision_add_raises(self, he, keypair):
        _, pub = keypair
        a = encrypt_float(he, pub, 1.0, precision=4)
        b = encrypt_float(he, pub, 1.0, precision=2)
        with pytest.raises(ScaleMismatchError):
            add_float(he, a, b)

    def test_mismatched_precision_subtract_raises(self, he, keypair):
        _, pub = keypair
        a = encrypt_float(he, pub, 1.0, precision=4)
        b = encrypt_float(he, pub, 1.0, precision=2)
        with pytest.raises(ScaleMismatchError):
            subtract_float(he, a, b)

    def test_scalar_multiply_by_int_preserves_precision(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        result = scalar_multiply_float(he, a, 3)
        assert result.precision == PRECISION
        assert abs(decrypt_float(he, priv, result) - 30.75) < TOLERANCE

    def test_scalar_multiply_by_negative_int(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        result = scalar_multiply_float(he, a, -2)
        assert abs(decrypt_float(he, priv, result) - (-20.5)) < TOLERANCE

    def test_scalar_multiply_by_float_grows_precision(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        result = scalar_multiply_float(he, a, 2.5, precision=3)
        assert result.precision == PRECISION + 3
        assert abs(decrypt_float(he, priv, result) - 25.625) < 1.5 * 10 ** (-(PRECISION + 3))

    def test_scalar_multiply_float_without_precision_raises_type_error(self, he, keypair):
        _, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        with pytest.raises(TypeError):
            scalar_multiply_float(he, a, 2.5)

    def test_add_constant_float(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        result = add_constant_float(he, a, -0.5)
        assert result.precision == PRECISION
        assert abs(decrypt_float(he, priv, result) - 9.75) < TOLERANCE

    def test_re_randomize_preserves_value(self, he, keypair):
        priv, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        rr = re_randomize_float(he, pub, a)
        assert abs(decrypt_float(he, priv, rr) - 10.25) < TOLERANCE

    def test_re_randomize_changes_ciphertext(self, he, keypair):
        _, pub = keypair
        a = encrypt_float(he, pub, 10.25, precision=PRECISION)
        rr = re_randomize_float(he, pub, a)
        assert (rr.ciphertext[0].x, rr.ciphertext[0].y) != (a.ciphertext[0].x, a.ciphertext[0].y)


class TestMaxRepresentableFloat:
    def test_basic(self):
        assert max_representable_float(1_000_000, 4) == 100.0

    def test_zero_precision(self):
        assert max_representable_float(1_000_000, 0) == 1_000_000.0

    def test_matches_actual_overflow_boundary(self, he, keypair):
        _, pub = keypair
        limit = max_representable_float(he.max_message, PRECISION)
        # Just inside the limit should succeed; comfortably outside should raise.
        encrypt_float(he, pub, limit * 0.99, precision=PRECISION)
        with pytest.raises(MessageOutOfRangeError):
            encrypt_float(he, pub, limit * 1.5, precision=PRECISION)


class TestInputValidation:
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_values_are_rejected_cleanly(self, bad):
        from elgamal_he.fixed_point import FixedPointEncoder

        with pytest.raises(ValueError, match="finite"):
            FixedPointEncoder(2).encode(bad)

    @pytest.mark.parametrize("bad", [2.5, "2", None, True])
    def test_precision_must_be_an_integer(self, bad):
        from elgamal_he.fixed_point import FixedPointEncoder

        with pytest.raises(TypeError):
            FixedPointEncoder(bad)

    def test_decimal_inputs_round_exactly(self):
        from decimal import Decimal
        from fractions import Fraction

        from elgamal_he.fixed_point import FixedPointEncoder

        encoder = FixedPointEncoder(2)
        assert encoder.encode(Decimal("2.675")) == 268     # tie, to even
        assert encoder.encode(Decimal("2.665")) == 266     # tie, to even
        assert encoder.encode(Fraction(1, 3)) == 33
        assert encoder.encode(Fraction(-2, 3)) == -67
