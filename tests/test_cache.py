import json

import pytest

from elgamal_he import ElGamalHE
from elgamal_he import cache as cache_module
from elgamal_he.backends import get_backend
from elgamal_he.discrete_log import TableLookupSolver
from elgamal_he.exceptions import CacheMismatchError, DecryptionError

CURVE = "secp256r1"
BACKEND = get_backend(CURVE)


@pytest.fixture
def cache_file(tmp_path):
    return tmp_path / "table.cache"


def _save(path, bound, curve=CURVE):
    solver = TableLookupSolver(get_backend(curve), bound)
    cache_module.save_table(path, curve, bound, solver.export_table(), solver.layout())
    return solver


def _split(path):
    """Return (header dict, body bytes) of a cache file."""
    data = path.read_bytes()
    start = len(cache_module.MAGIC)
    header_len = int.from_bytes(data[start:start + 4], "little")
    header = json.loads(data[start + 4:start + 4 + header_len])
    return header, data[start + 4 + header_len:]


def _join(path, header, body):
    encoded = json.dumps(header, sort_keys=True).encode()
    path.write_bytes(cache_module.MAGIC + len(encoded).to_bytes(4, "little") + encoded + body)


def test_save_and_load_round_trip(cache_file):
    _save(cache_file, 50)
    assert cache_module.cache_exists(cache_file)
    table, layout = cache_module.load_table(cache_file, CURVE, 50)
    restored = TableLookupSolver.from_exported_table(BACKEND, 50, table, layout=layout)
    for m in [0, 1, 25, 50]:
        assert restored.solve(restored.encode(m)) == m
        assert restored.solve_signed(BACKEND.base_mul(-m)) == -m


def test_cache_exists_false_for_missing_file(tmp_path):
    assert not cache_module.cache_exists(tmp_path / "does_not_exist.cache")


def test_missing_file_is_a_cache_mismatch(tmp_path):
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(tmp_path / "nope.cache", CURVE, 10)


def test_wrong_curve_name_raises(cache_file):
    _save(cache_file, 10)
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(cache_file, "secp384r1", 10)


def test_wrong_max_message_raises(cache_file):
    _save(cache_file, 10)
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(cache_file, CURVE, 999)


def test_header_records_the_binding(cache_file):
    _save(cache_file, 10)
    header, body = _split(cache_file)
    assert header["format_version"] == cache_module.CACHE_FORMAT_VERSION
    assert header["curve"] == CURVE
    assert header["backend"] == BACKEND.backend
    assert header["key_scheme"] == BACKEND.cache_encoding
    assert header["max_message"] == 10
    assert len(body) == 8 << header["table_bits"]


@pytest.mark.parametrize("field,value", [
    ("format_version", cache_module.CACHE_FORMAT_VERSION + 1),
    ("backend", "not-a-backend"),
    ("key_scheme", "something-else"),
    ("byteorder", "big"),
    ("table_bits", 0),
    ("index_bits", "4"),
])
def test_tampered_header_is_rejected(cache_file, field, value):
    _save(cache_file, 20)
    header, body = _split(cache_file)
    header[field] = value
    _join(cache_file, header, body)
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(cache_file, CURVE, 20)


def test_flipped_bit_is_caught_by_the_checksum(cache_file):
    _save(cache_file, 20)
    data = bytearray(cache_file.read_bytes())
    data[-3] ^= 0x10
    cache_file.write_bytes(bytes(data))
    with pytest.raises(CacheMismatchError, match="checksum"):
        cache_module.load_table(cache_file, CURVE, 20)


def test_truncated_file_is_rejected(cache_file):
    _save(cache_file, 20)
    data = cache_file.read_bytes()
    cache_file.write_bytes(data[:-8])
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(cache_file, CURVE, 20)
    cache_file.write_bytes(data[:10])
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(cache_file, CURVE, 20)


def test_json_file_is_rejected_not_parsed(cache_file):
    cache_file.write_text(json.dumps({"format_version": cache_module.CACHE_FORMAT_VERSION}))
    with pytest.raises(CacheMismatchError):
        cache_module.load_table(cache_file, CURVE, 20)


def test_save_creates_missing_directories_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "a" / "b" / "table.cache"
    _save(target, 12)
    assert target.is_file()
    assert [p.name for p in target.parent.iterdir()] == ["table.cache"]


def _rewrite_slots(path, mutate):
    """Change slot contents and fix the checksum, as an attacker could."""
    import hashlib
    from array import array

    header, body = _split(path)
    slots = array("Q")
    slots.frombytes(body)
    mutate(slots, header)
    body = slots.tobytes()
    header["sha256"] = hashlib.sha256(body).hexdigest()
    _join(path, header, body)


def test_forged_table_cannot_change_a_decryption_result(cache_file):
    """Swap the magnitudes stored in two slots and re-seal the file.  Every
    binding and the checksum still pass, yet no lookup may return the wrong
    plaintext: a match is confirmed against m*G before it is returned."""
    bound = 20
    _save(cache_file, bound)

    def swap_two_magnitudes(slots, header):
        mask = (1 << header["index_bits"]) - 1
        occupied = [i for i, e in enumerate(slots) if e]
        a, b = occupied[0], occupied[1]
        ma, mb = slots[a] & mask, slots[b] & mask
        slots[a] = (slots[a] & ~mask) | mb
        slots[b] = (slots[b] & ~mask) | ma

    _rewrite_slots(cache_file, swap_two_magnitudes)
    table, layout = cache_module.load_table(cache_file, CURVE, bound)
    solver = TableLookupSolver.from_exported_table(BACKEND, bound, table,
                                                   layout=layout, verify="none")
    wrong, failed = 0, 0
    for k in range(-bound, bound + 1):
        try:
            if solver.solve_signed(BACKEND.base_mul(k)) != k:
                wrong += 1
        except DecryptionError:
            failed += 1
    assert wrong == 0
    assert failed == 4          # the two swapped magnitudes, both signs
    with pytest.raises(CacheMismatchError):
        TableLookupSolver.from_exported_table(BACKEND, bound, table,
                                              layout=layout, verify="full")


def test_table_without_an_empty_slot_terminates(cache_file):
    """A forged table that is completely full must not hang a lookup."""
    bound = 20
    _save(cache_file, bound)

    def fill_everything(slots, header):
        for i in range(len(slots)):
            if not slots[i]:
                slots[i] = (0x1234 << header["index_bits"]) | 1

    _rewrite_slots(cache_file, fill_everything)
    table, layout = cache_module.load_table(cache_file, CURVE, bound)
    solver = TableLookupSolver.from_exported_table(BACKEND, bound, table,
                                                   layout=layout, verify="none")
    with pytest.raises(DecryptionError):
        solver.solve_signed(BACKEND.base_mul(bound + 77))
    assert solver.solve_signed(BACKEND.base_mul(-9)) == -9


def test_sampled_verification_rejects_an_emptied_table(cache_file):
    bound = 300
    _save(cache_file, bound)

    def wipe(slots, header):
        for i in range(len(slots)):
            slots[i] = 0

    _rewrite_slots(cache_file, wipe)
    table, layout = cache_module.load_table(cache_file, CURVE, bound)
    with pytest.raises(CacheMismatchError):
        TableLookupSolver.from_exported_table(BACKEND, bound, table, layout=layout)


def test_layout_mismatch_is_rejected(cache_file):
    _save(cache_file, 20)
    table, layout = cache_module.load_table(cache_file, CURVE, 20)
    with pytest.raises(CacheMismatchError):
        TableLookupSolver.from_exported_table(
            BACKEND, 20, table, layout={"table_bits": layout["table_bits"],
                                        "index_bits": layout["index_bits"] + 1})
    with pytest.raises(CacheMismatchError):
        TableLookupSolver.from_exported_table(BACKEND, 20, table[:-8], layout=layout)
    with pytest.raises(CacheMismatchError):
        TableLookupSolver.from_exported_table(BACKEND, 20, table[:-3], layout=layout)
    with pytest.raises(ValueError):
        TableLookupSolver.from_exported_table(BACKEND, 20, table, verify="maybe")


class TestHighLevelCaching:
    def test_second_instance_loads_the_cache(self, cache_file):
        first = ElGamalHE(max_message=64, cache_path=str(cache_file))
        assert cache_file.is_file() and not first.loaded_from_cache
        second = ElGamalHE(max_message=64, cache_path=str(cache_file),
                           cache_verify="full")
        assert second.loaded_from_cache
        priv, pub = second.generate_keypair()
        for m in (0, 64, -64, 17, -17):
            assert second.decrypt(priv, second.encrypt(pub, m)) == m

    def test_corrupt_cache_is_rebuilt_and_replaced(self, cache_file):
        ElGamalHE(max_message=64, cache_path=str(cache_file))
        cache_file.write_bytes(b"garbage")
        he = ElGamalHE(max_message=64, cache_path=str(cache_file))
        assert not he.loaded_from_cache
        assert ElGamalHE(max_message=64, cache_path=str(cache_file)).loaded_from_cache

    def test_cache_for_another_bound_is_rebuilt(self, cache_file):
        ElGamalHE(max_message=64, cache_path=str(cache_file))
        he = ElGamalHE(max_message=65, cache_path=str(cache_file))
        assert not he.loaded_from_cache
        priv, pub = he.generate_keypair()
        assert he.decrypt(priv, he.encrypt(pub, -65)) == -65

    def test_unwritable_cache_path_warns_but_keeps_the_solver(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("not a directory")
        with pytest.warns(RuntimeWarning, match="Could not write table cache"):
            he = ElGamalHE(max_message=16, cache_path=str(blocker / "table.cache"))
        priv, pub = he.generate_keypair()
        assert he.decrypt(priv, he.encrypt(pub, 9)) == 9

    def test_cache_path_requires_the_table_strategy(self, cache_file):
        with pytest.raises(ValueError, match="cache_path"):
            ElGamalHE(max_message=16, decode_strategy="bsgs",
                      cache_path=str(cache_file))
        assert not cache_file.exists()

    def test_invalid_cache_verify_is_rejected(self, cache_file):
        with pytest.raises(ValueError, match="cache_verify"):
            ElGamalHE(max_message=16, cache_path=str(cache_file), cache_verify="yes")
