#!/usr/bin/env python3
"""Moving keys and ciphertexts between parties, and reusing a lookup table.

    python examples/keys_and_cache.py
"""

import os
import tempfile
import time

from elgamal_he import (
    ElGamalHE,
    ciphertext_to_json,
    hex_to_private_key,
    hex_to_public_key,
    json_to_ciphertext,
    private_key_to_hex,
    public_key_to_hex,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        cache = os.path.join(folder, "p256-100k.table")

        start = time.perf_counter()
        he = ElGamalHE("secp256r1", max_message=100_000, cache_path=cache)
        built = time.perf_counter() - start
        print(f"built the table in {built * 1000:.0f} ms "
              f"({os.path.getsize(cache) / 2**20:.1f} MiB on disk)")

        private_key, public_key = he.generate_keypair()
        public_hex = public_key_to_hex(public_key)
        private_hex = private_key_to_hex(private_key, he.curve_name)

        # --- another process: the data owner, who only has the public key ---
        owner = ElGamalHE("secp256r1", max_message=100_000, decode_strategy="bsgs")
        owner_key = hex_to_public_key(owner.curve_name, public_hex)   # validated on decode
        message = ciphertext_to_json(owner.encrypt(owner_key, -31337))

        # --- a later run of the key holder: the table is loaded, not rebuilt ---
        start = time.perf_counter()
        again = ElGamalHE("secp256r1", max_message=100_000, cache_path=cache)
        loaded = time.perf_counter() - start
        assert again.loaded_from_cache
        print(f"loaded it again in {loaded * 1000:.0f} ms")

        key = hex_to_private_key(private_hex, again.curve_name)
        value = again.decrypt(key, json_to_ciphertext(again.curve_name, message))
        print("decrypted", value)
        assert value == -31337


if __name__ == "__main__":
    main()
