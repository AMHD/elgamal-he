#!/usr/bin/env python3
"""Real-valued data through fixed-point encoding.

A value x is encrypted as round(x * 10**precision).  Adding keeps the
precision; multiplying by a real scalar adds the scalar's precision.

    python examples/fixed_point.py
"""

from elgamal_he import (
    ElGamalHE,
    add_float,
    decrypt_float,
    encrypt_float,
    max_representable_float,
    scalar_multiply_float,
)


def main() -> None:
    # A large bound is cheap with baby-step giant-step: sqrt(N) setup and memory.
    he = ElGamalHE(max_message=10**9, decode_strategy="bsgs")
    private_key, public_key = he.generate_keypair()

    a = encrypt_float(he, public_key, 10.25, precision=4)
    b = encrypt_float(he, public_key, -5.75, precision=4)

    total = add_float(he, a, b)
    print("10.25 + (-5.75) =", decrypt_float(he, private_key, total))
    assert decrypt_float(he, private_key, total) == 4.5

    tripled = scalar_multiply_float(he, a, 3)                 # precision stays 4
    scaled = scalar_multiply_float(he, a, 2.5, precision=1)   # precision becomes 5
    print("3 * 10.25       =", decrypt_float(he, private_key, tripled))
    print("2.5 * 10.25     =", decrypt_float(he, private_key, scaled),
          f"(precision {scaled.precision})")
    assert decrypt_float(he, private_key, tripled) == 30.75
    assert decrypt_float(he, private_key, scaled) == 25.625

    # Precision and range share the same budget.
    for precision in (2, 4, 6):
        print(f"precision {precision}: |x| <= "
              f"{max_representable_float(he.max_message, precision):,.3f}")


if __name__ == "__main__":
    main()
