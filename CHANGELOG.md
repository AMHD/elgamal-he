# Changelog

## 0.1.0

First release.

- Additively homomorphic EC-ElGamal for signed integers in
  `[-max_message, max_message]`: encryption, decryption, ciphertext addition
  and subtraction, multiplication by a known integer, addition of a known
  constant, re-randomization.
- Curves: `secp256r1`, `secp384r1`, `secp521r1`, `Ed25519`, `Ed448`.
- Plaintext recovery with a packed, verified fingerprint table (`table`) or
  with baby-step giant-step over symmetric windows (`bsgs`); both use the
  negation map for signed values and a batched point-enumeration primitive.
- Optional GMP field arithmetic through `gmpy2`
  (`pip install "elgamal-he[fast]"`).
- Fixed-point encoding for real values, with precision tracking.
- Validating serialization of points, ciphertexts and keys.
- On-disk cache for lookup tables (binary, digest-protected, atomic writes).
- Examples, a measurement harness (`benchmarks/`), analysis scripts
  (`analysis/`) and the Raspberry Pi measurements behind the paper
  (`results/`).
