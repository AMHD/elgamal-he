#!/usr/bin/env python3
"""Encrypt two integers, compute on the ciphertexts, decrypt the results.

    python examples/quickstart.py
"""

from elgamal_he import ElGamalHE


def main() -> None:
    # Plaintexts, and every result you intend to decrypt, must lie in [-1000, 1000].
    he = ElGamalHE(curve_name="secp256r1", max_message=1_000)
    private_key, public_key = he.generate_keypair()

    ct_a = he.encrypt(public_key, 30)
    ct_b = he.encrypt(public_key, 12)

    results = {
        "30 + 12": he.decrypt(private_key, he.add(ct_a, ct_b)),
        "12 - 30": he.decrypt(private_key, he.subtract(ct_b, ct_a)),
        "3 * 30": he.decrypt(private_key, he.scalar_multiply(ct_a, 3)),
        "30 - 5": he.decrypt(private_key, he.add_constant(ct_a, -5)),
    }
    for expression, value in results.items():
        print(f"{expression:>8} = {value}")
    assert list(results.values()) == [42, -18, 90, 25]

    # Re-randomizing changes the ciphertext but not what it decrypts to.
    refreshed = he.re_randomize(public_key, ct_a)
    assert refreshed != ct_a and he.decrypt(private_key, refreshed) == 30
    print("re-randomized ciphertext still decrypts to 30")


if __name__ == "__main__":
    main()
