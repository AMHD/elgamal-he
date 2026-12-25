#!/usr/bin/env python3
"""Private aggregation: an untrusted aggregator sums values it cannot read.

Sensors encrypt their readings under the collector's public key.  The
aggregator adds the ciphertexts (and could weight them by public constants)
without the private key; only the collector can decrypt, and it decrypts the
aggregate only.

    python examples/private_sum.py
"""

import secrets

from elgamal_he import ElGamalHE, bytes_to_ciphertext, ciphertext_to_bytes

READINGS_PER_SENSOR_MAX = 500      # each reading is in [-500, 500]
SENSORS = 20


def main() -> None:
    # The bound must cover the *result*: 20 readings of magnitude <= 500.
    bound = SENSORS * READINGS_PER_SENSOR_MAX
    he = ElGamalHE(curve_name="Ed25519", max_message=bound)
    private_key, public_key = he.generate_keypair()

    readings = [secrets.randbelow(2 * READINGS_PER_SENSOR_MAX + 1) - READINGS_PER_SENSOR_MAX
                for _ in range(SENSORS)]

    # Each sensor sends 66 bytes: two compressed points and a small frame.
    wire = [ciphertext_to_bytes(he.encrypt(public_key, value)) for value in readings]

    # The aggregator validates what it receives and adds it up.
    total = bytes_to_ciphertext(he.curve_name, wire[0])
    for blob in wire[1:]:
        total = he.add(total, bytes_to_ciphertext(he.curve_name, blob))
    # Hide which ciphertexts went in before passing the result on.
    total = he.re_randomize(public_key, total)

    decrypted = he.decrypt(private_key, total)
    print(f"{SENSORS} encrypted readings, {len(wire[0])} bytes each")
    print(f"decrypted sum = {decrypted}  (plain sum = {sum(readings)})")
    assert decrypted == sum(readings)


if __name__ == "__main__":
    main()
