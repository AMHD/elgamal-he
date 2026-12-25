import pytest

from elgamal_he import DecryptionError, ElGamalHE, MessageOutOfRangeError
from elgamal_he.exceptions import UnsupportedCurveError

# Same value as conftest.py's TEST_MAX_MESSAGE.
TEST_MAX_MESSAGE = 200


class TestKeyGeneration:
    def test_keypair_is_consistent(self, he):
        priv, pub = he.generate_keypair()
        assert priv * he.curve.g == pub

    def test_keypairs_are_distinct(self, he):
        priv1, pub1 = he.generate_keypair()
        priv2, pub2 = he.generate_keypair()
        assert priv1 != priv2
        assert (pub1.x, pub1.y) != (pub2.x, pub2.y)

    def test_private_key_in_valid_range(self, he):
        priv, _ = he.generate_keypair()
        assert 0 < priv < he.curve.field.n


class TestEncryptDecryptRoundTrip:
    @pytest.mark.parametrize("value", [0, 1, -1, 5, -5, 42, -42])
    def test_small_values(self, he, keypair, value):
        priv, pub = keypair
        assert he.decrypt(priv, he.encrypt(pub, value)) == value

    def test_max_boundary(self, he, keypair):
        priv, pub = keypair
        assert he.decrypt(priv, he.encrypt(pub, TEST_MAX_MESSAGE)) == TEST_MAX_MESSAGE

    def test_min_boundary(self, he, keypair):
        priv, pub = keypair
        assert he.decrypt(priv, he.encrypt(pub, -TEST_MAX_MESSAGE)) == -TEST_MAX_MESSAGE

    def test_ciphertext_is_randomized(self, he, keypair):
        """Same plaintext, encrypted twice, should produce different ciphertexts
        (semantic security / IND-CPA via fresh randomness each time)."""
        _, pub = keypair
        ct_a = he.encrypt(pub, 17)
        ct_b = he.encrypt(pub, 17)
        assert (ct_a[0].x, ct_a[0].y) != (ct_b[0].x, ct_b[0].y)

    def test_vector_round_trip(self, he, keypair):
        priv, pub = keypair
        values = [0, 1, -1, 10, -10, 99, -99]
        cts = he.encrypt_vector(pub, values)
        assert he.decrypt_vector(priv, cts) == values


class TestRangeValidation:
    def test_message_above_max_rejected(self, he, keypair):
        _, pub = keypair
        with pytest.raises(MessageOutOfRangeError):
            he.encrypt(pub, TEST_MAX_MESSAGE + 1)

    def test_message_below_min_rejected(self, he, keypair):
        _, pub = keypair
        with pytest.raises(MessageOutOfRangeError):
            he.encrypt(pub, -TEST_MAX_MESSAGE - 1)


class TestHomomorphicOperations:
    def test_addition(self, he, keypair):
        priv, pub = keypair
        result = he.add(he.encrypt(pub, 30), he.encrypt(pub, 12))
        assert he.decrypt(priv, result) == 42

    def test_addition_crossing_zero(self, he, keypair):
        priv, pub = keypair
        result = he.add(he.encrypt(pub, -50), he.encrypt(pub, 20))
        assert he.decrypt(priv, result) == -30

    def test_subtraction_positive_result(self, he, keypair):
        priv, pub = keypair
        result = he.subtract(he.encrypt(pub, 50), he.encrypt(pub, 20))
        assert he.decrypt(priv, result) == 30

    def test_subtraction_negative_result(self, he, keypair):
        priv, pub = keypair
        result = he.subtract(he.encrypt(pub, 20), he.encrypt(pub, 50))
        assert he.decrypt(priv, result) == -30

    def test_subtraction_to_zero(self, he, keypair):
        priv, pub = keypair
        result = he.subtract(he.encrypt(pub, 17), he.encrypt(pub, 17))
        assert he.decrypt(priv, result) == 0

    @pytest.mark.parametrize("scalar", [0, 1, 2, 5, -3])
    def test_scalar_multiply(self, he, keypair, scalar):
        priv, pub = keypair
        result = he.scalar_multiply(he.encrypt(pub, 7), scalar)
        assert he.decrypt(priv, result) == 7 * scalar

    @pytest.mark.parametrize("constant", [0, 10, -10, 100, -100])
    def test_add_constant(self, he, keypair, constant):
        priv, pub = keypair
        result = he.add_constant(he.encrypt(pub, 5), constant)
        assert he.decrypt(priv, result) == 5 + constant

    def test_chained_operations(self, he, keypair):
        """(a + b) - c, then scaled, matches plaintext arithmetic."""
        priv, pub = keypair
        a, b, c = he.encrypt(pub, 10), he.encrypt(pub, 5), he.encrypt(pub, 3)
        result = he.scalar_multiply(he.subtract(he.add(a, b), c), 2)
        assert he.decrypt(priv, result) == (10 + 5 - 3) * 2

    def test_re_randomize_preserves_plaintext(self, he, keypair):
        priv, pub = keypair
        ct = he.encrypt(pub, 8)
        rr = he.re_randomize(pub, ct)
        assert he.decrypt(priv, rr) == 8

    def test_re_randomize_changes_ciphertext(self, he, keypair):
        _, pub = keypair
        ct = he.encrypt(pub, 8)
        rr = he.re_randomize(pub, ct)
        assert (rr[0].x, rr[0].y) != (ct[0].x, ct[0].y)
        assert (rr[1].x, rr[1].y) != (ct[1].x, ct[1].y)

    def test_scalar_multiply_by_zero_is_identity_ciphertext(self, he, keypair):
        """scalar_multiply(ct, 0) collapses c1 to the point at infinity,
        which must decrypt to 0."""
        priv, pub = keypair
        result = he.scalar_multiply(he.encrypt(pub, 123), 0)
        assert he.decrypt(priv, result) == 0

    def test_subtract_ciphertext_from_itself(self, he, keypair):
        """ct - ct also collapses c1 to the point at infinity, by another
        path than multiplication by zero."""
        priv, pub = keypair
        ct = he.encrypt(pub, 55)
        result = he.subtract(ct, ct)
        assert he.decrypt(priv, result) == 0

    def test_identity_c1_can_decrypt_nonzero_plaintext(self, he, keypair):
        """Do not special-case identity c1 as plaintext zero.

        Homomorphic evaluation may leave c1 at the identity while c2 encodes
        a non-zero plaintext, e.g. 0*Enc(m) followed by addition of a known
        constant.  Decryption must therefore use c2 as the recovered message
        point when c1 is the identity.
        """
        priv, pub = keypair
        zero_ct = he.scalar_multiply(he.encrypt(pub, 123), 0)
        result = he.add_constant(zero_ct, 17)
        assert result[0].x is None
        assert he.decrypt(priv, result) == 17


class TestErrorHandling:
    def test_wrong_key_raises_decryption_error(self, he, keypair):
        priv, pub = keypair
        _, other_pub = he.generate_keypair()
        other_priv, _ = he.generate_keypair()
        ct = he.encrypt(pub, 5)
        with pytest.raises(DecryptionError):
            he.decrypt(other_priv, ct)

    def test_unsupported_curve_raises(self):
        with pytest.raises(UnsupportedCurveError):
            ElGamalHE(curve_name="not-a-real-curve", max_message=10,
                      show_progress=False)


class TestStats:
    def test_get_stats_shape(self, he_table):
        stats = he_table.get_stats()
        assert stats["curve"] == "secp256r1"
        assert stats["max_message"] == TEST_MAX_MESSAGE
        assert stats["decode_strategy"] == "table"
        assert stats["table_entries"] == TEST_MAX_MESSAGE + 1

    def test_bsgs_has_no_table_entries_key(self, he_bsgs):
        stats = he_bsgs.get_stats()
        assert "table_entries" not in stats


class TestEdgeCases:
    """Identity ciphertexts, unbounded constants and argument checks."""

    def test_adding_two_identity_c1_ciphertexts(self, he, keypair):
        """A weighted sum with two zero weights adds identity to identity;
        tinyec's own ``Inf + Inf`` raises TypeError."""
        priv, pub = keypair
        zero_a = he.scalar_multiply(he.encrypt(pub, 7), 0)
        zero_b = he.scalar_multiply(he.encrypt(pub, 3), 0)
        assert he.decrypt(priv, he.add(zero_a, zero_b)) == 0
        assert he.decrypt(priv, he.subtract(zero_a, zero_b)) == 0
        assert he.decrypt(priv, he.re_randomize(pub, zero_a)) == 0

    @pytest.mark.parametrize("start,constant", [
        (-150, 2 * TEST_MAX_MESSAGE - 60), (150, -2 * TEST_MAX_MESSAGE + 60),
        (0, TEST_MAX_MESSAGE), (-TEST_MAX_MESSAGE, 2 * TEST_MAX_MESSAGE),
    ])
    def test_add_constant_may_exceed_the_bound_if_the_result_does_not(
        self, he, keypair, start, constant
    ):
        """The constant itself is not bounded, only the decrypted result is."""
        priv, pub = keypair
        result = he.add_constant(he.encrypt(pub, start), constant)
        assert he.decrypt(priv, result) == start + constant

    def test_out_of_range_result_raises_decryption_error(self, he, keypair):
        priv, pub = keypair
        ct = he.add_constant(he.encrypt(pub, TEST_MAX_MESSAGE), 1)
        with pytest.raises(DecryptionError):
            he.decrypt(priv, ct)
        ct = he.scalar_multiply(he.encrypt(pub, -TEST_MAX_MESSAGE), 2)
        with pytest.raises(DecryptionError):
            he.decrypt(priv, ct)

    @pytest.mark.parametrize("bad", [7.0, 7.5, "7", None, 3 + 0j])
    def test_non_integer_plaintexts_are_rejected_uniformly(self, he, keypair, bad):
        """The answer must not depend on the strategy or the curve."""
        priv, pub = keypair
        ct = he.encrypt(pub, 5)
        with pytest.raises(TypeError):
            he.encrypt(pub, bad)
        with pytest.raises(TypeError):
            he.scalar_multiply(ct, bad)
        with pytest.raises(TypeError):
            he.add_constant(ct, bad)

    def test_integer_like_values_are_accepted(self, he, keypair):
        class Index:
            def __index__(self):
                return 9

        priv, pub = keypair
        assert he.decrypt(priv, he.encrypt(pub, Index())) == 9
        assert he.decrypt(priv, he.scalar_multiply(he.encrypt(pub, 2), Index())) == 18

    def test_encrypting_to_the_identity_is_refused(self, he):
        from elgamal_he.exceptions import PointValidationError

        with pytest.raises(PointValidationError):
            he.encrypt(he.backend_impl.identity, 5)

    def test_scalar_multiply_reduces_modulo_the_group_order(self, he, keypair):
        priv, pub = keypair
        n = he.backend_impl.order
        ct = he.encrypt(pub, 7)
        assert he.decrypt(priv, he.scalar_multiply(ct, n)) == 0
        assert he.decrypt(priv, he.scalar_multiply(ct, n + 2)) == 14
        assert he.decrypt(priv, he.scalar_multiply(ct, -n - 2)) == -14

    def test_get_stats_does_not_serialize_the_table(self, he_table, monkeypatch):
        monkeypatch.setattr(
            type(he_table.solver), "export_table",
            lambda self: (_ for _ in ()).throw(AssertionError("export_table called")),
        )
        assert he_table.get_stats()["table_entries"] == TEST_MAX_MESSAGE + 1


class TestConstructorValidation:
    @pytest.mark.parametrize("bad", [0, -5])
    def test_non_positive_bound(self, bad):
        with pytest.raises(ValueError, match="max_message"):
            ElGamalHE(max_message=bad)

    @pytest.mark.parametrize("bad", [2.5, "10", None])
    def test_non_integer_bound(self, bad):
        with pytest.raises(TypeError, match="max_message"):
            ElGamalHE(max_message=bad)

    def test_bound_must_be_far_below_the_group_order(self):
        from elgamal_he.backends import get_backend

        with pytest.raises(ValueError, match="group order"):
            ElGamalHE(max_message=get_backend("secp256r1").order // 2,
                      decode_strategy="bsgs")

    def test_unknown_strategy(self):
        with pytest.raises(ValueError, match="decode_strategy"):
            ElGamalHE(max_message=10, decode_strategy="lookup")

    def test_quiet_by_default(self, capsys):
        ElGamalHE(max_message=10)
        ElGamalHE(max_message=10, decode_strategy="bsgs")
        assert capsys.readouterr().out == ""

    def test_progress_is_printed_on_request(self, capsys):
        ElGamalHE(max_message=10, show_progress=True)
        assert "[table]" in capsys.readouterr().out

    def test_repr(self):
        he = ElGamalHE(curve_name="p-256", max_message=10, decode_strategy="bsgs")
        assert repr(he) == ("ElGamalHE(curve_name='secp256r1', max_message=10, "
                            "decode_strategy='bsgs')")
