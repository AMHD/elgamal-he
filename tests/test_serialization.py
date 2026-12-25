import pytest

from elgamal_he import ElGamalHE
from elgamal_he.exceptions import SerializationError
from elgamal_he.serialization import (
    bytes_to_ciphertext,
    ciphertext_to_bytes,
    ciphertext_to_dict,
    ciphertext_to_hex,
    ciphertext_to_json,
    dict_to_ciphertext,
    hex_to_ciphertext,
    hex_to_private_key,
    hex_to_public_key,
    json_to_ciphertext,
    private_key_to_hex,
    public_key_to_hex,
)


@pytest.fixture(scope="module")
def he():
    return ElGamalHE(max_message=200, show_progress=False)


@pytest.fixture(scope="module")
def keypair(he):
    return he.generate_keypair()


@pytest.mark.parametrize("value", [0, 1, -1, 77, -77, 200, -200])
@pytest.mark.parametrize("compressed", [True, False])
def test_ciphertext_bytes_round_trip(he, keypair, value, compressed):
    priv, pub = keypair
    ct = he.encrypt(pub, value)
    data = ciphertext_to_bytes(ct, compressed=compressed)
    restored = bytes_to_ciphertext(he.curve, data)
    assert he.decrypt(priv, restored) == value


def test_ciphertext_hex_round_trip(he, keypair):
    priv, pub = keypair
    ct = he.encrypt(pub, 42)
    restored = hex_to_ciphertext(he.curve, ciphertext_to_hex(ct))
    assert he.decrypt(priv, restored) == 42


def test_ciphertext_dict_round_trip(he, keypair):
    priv, pub = keypair
    ct = he.encrypt(pub, -13)
    d = ciphertext_to_dict(ct)
    # The structured form carries the two points plus the versioned
    # curve/backend/encoding tag that binds them to one configuration.
    assert {"c1", "c2"} <= set(d.keys())
    assert set(d.keys()) == {"c1", "c2", "v", "curve", "backend",
                             "encoding", "encoding_version"}
    assert d["curve"] == "secp256r1"
    assert d["backend"] == "tinyec"
    assert d["encoding"] == "sec1-compressed"
    restored = dict_to_ciphertext(he.curve, d)
    assert he.decrypt(priv, restored) == -13


def test_ciphertext_json_round_trip(he, keypair):
    priv, pub = keypair
    ct = he.encrypt(pub, 99)
    restored = json_to_ciphertext(he.curve, ciphertext_to_json(ct))
    assert he.decrypt(priv, restored) == 99


def test_compressed_is_shorter_than_uncompressed(he, keypair):
    _, pub = keypair
    ct = he.encrypt(pub, 5)
    assert len(ciphertext_to_bytes(ct, compressed=True)) < \
        len(ciphertext_to_bytes(ct, compressed=False))


def test_public_key_round_trip(he, keypair):
    _, pub = keypair
    restored = hex_to_public_key(he.curve, public_key_to_hex(pub))
    assert (restored.x, restored.y) == (pub.x, pub.y)


def test_private_key_round_trip(he, keypair):
    priv, _ = keypair
    restored = hex_to_private_key(private_key_to_hex(priv, he.curve))
    assert restored == priv


def test_garbage_bytes_raise_serialization_error(he):
    with pytest.raises(SerializationError):
        bytes_to_ciphertext(he.curve, b"\x99" * 10)


class TestPrivateKeyValidation:
    def test_round_trip_is_fixed_width(self, he, keypair):
        priv, _ = keypair
        encoded = private_key_to_hex(priv, he)
        assert len(encoded) == 64
        assert hex_to_private_key(encoded, he) == priv
        assert private_key_to_hex(1, he) == "00" * 31 + "01"

    @pytest.mark.parametrize("bad", [0, -1, 2 ** 600, 1.5, "1", True])
    def test_out_of_range_or_non_integer_keys_cannot_be_encoded(self, he, bad):
        with pytest.raises(SerializationError):
            private_key_to_hex(bad, he)

    def test_group_order_itself_is_out_of_range(self, he):
        n = he.backend_impl.order
        with pytest.raises(SerializationError):
            private_key_to_hex(n, he)
        with pytest.raises(SerializationError):
            hex_to_private_key(f"{n:064x}", he)
        assert hex_to_private_key(f"{n - 1:064x}", he) == n - 1

    @pytest.mark.parametrize("bad", ["", "00", "0000", "-5", "zz", "0x10", "abc", " 12"])
    def test_malformed_or_non_positive_hex_is_rejected(self, bad):
        with pytest.raises(SerializationError):
            hex_to_private_key(bad)

    def test_non_string_is_rejected(self):
        with pytest.raises(SerializationError):
            hex_to_private_key(1234)
