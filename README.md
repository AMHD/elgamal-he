# elgamal-he

Additively homomorphic ElGamal encryption over elliptic curves, in Python.

Encrypt integers, then add, subtract and scale them *without decrypting*.
That is enough for private aggregation, encrypted counters and weighted
sums, and encrypted distance computations: any setting where one party has
to compute on values it must not see.

```python
from elgamal_he import ElGamalHE

he = ElGamalHE(max_message=10_000)
priv, pub = he.generate_keypair()

ct_a = he.encrypt(pub, 30)
ct_b = he.encrypt(pub, 12)

print(he.decrypt(priv, he.add(ct_a, ct_b)))  # 42
```

> **Research software.** The arithmetic is not constant-time and the code has
> not been audited. See [Security notes](#security-notes).

## Features

- **Homomorphic addition and subtraction** of ciphertexts,
  **multiplication by a known integer**, **addition of a known constant**,
  and **re-randomization**.
- **Signed plaintexts** in `[-max_message, max_message]`.
- **Real numbers** through fixed-point encoding (`elgamal_he.fixed_point`),
  with the precision tracked through every operation.
- **Two ways to recover the plaintext**, behind one interface:
  a packed lookup table (linear setup, 12 to 24 bytes per plaintext
  magnitude, decryption cost independent of the bound) and baby-step
  giant-step (square-root setup and memory; measured up to a bound of
  10^12).
- **Five curves**: `secp256r1`, `secp384r1`, `secp521r1` (NIST P-256/384/521)
  and `Ed25519`, `Ed448`. Other short-Weierstrass curves in
  [tinyec](https://github.com/alexmgr/tinyec)'s registry (`secp224r1`, the
  `brainpoolP*` family) also work.
- **Optional GMP arithmetic**: install `gmpy2` and the library uses it, with
  identical results.
- **Serialization** of ciphertexts and keys (compressed or uncompressed
  bytes, hex, dict, JSON), with full validation of everything decoded.
- **Disk cache** for the lookup table, in a binary format that cannot
  execute code when loaded and cannot make decryption return a wrong value.

## Installation

```bash
pip install elgamal-he            # pure Python
pip install "elgamal-he[fast]"    # plus gmpy2 for GMP field arithmetic
```

From a checkout:

```bash
pip install -e ".[fast,dev]"
pytest
```

`gmpy2` is detected at import time; nothing else changes. Whether it is in
use is visible as `elgamal_he._arith.HAVE_GMPY2`. It speeds up everything
that is dominated by field arithmetic (key generation, encryption,
decryption, table setup; see [Performance](#performance)) and is recommended
wherever a wheel is available, which includes 64-bit Raspberry Pi OS.

The declared range `ecdsa>=0.19.2,<0.20` is deliberate: the Edwards backend
reads one `python-ecdsa` internal (the extended coordinates of
`PointEdwards`) on its fast paths. There is a public fallback if a later
release renames it, but the pin keeps the validated behaviour.
`requirements-repro.txt` lists the exact versions behind the published
measurements.

## Quick start

```python
from elgamal_he import ElGamalHE

he = ElGamalHE(max_message=1_000)
priv, pub = he.generate_keypair()

ct_a = he.encrypt(pub, 30)
ct_b = he.encrypt(pub, 12)

print(he.decrypt(priv, he.add(ct_a, ct_b)))              # 42
print(he.decrypt(priv, he.subtract(ct_b, ct_a)))         # -18
print(he.decrypt(priv, he.scalar_multiply(ct_a, 3)))     # 90
print(he.decrypt(priv, he.add_constant(ct_a, -5)))       # 25
```

[`examples/`](examples/) has runnable scripts for private aggregation,
fixed-point values, and key/ciphertext serialization with a cached table.

## How it works

An integer `m` is encoded as the curve point `m*G`. A ciphertext is

```text
(C1, C2) = (r*G, m*G + r*Q)        Q = x*G is the public key, r is fresh
```

and the private key removes the mask: `C2 - x*C1 = m*G`. Adding two
ciphertexts component-wise adds their plaintexts, which is the source of
every homomorphic operation here.

The catch is the last step. Decryption yields the *point* `m*G`, and
recovering `m` from it is a discrete logarithm. It is feasible only because
the application bounds the plaintext: every instance is configured with a
`max_message` N, and the library searches `[-N, N]` and nothing else.
**N must cover every value you intend to decrypt, including the results of
homomorphic operations**, not just the inputs.

| Strategy | Setup | Memory | Decrypt | Use it when |
|---|---|---|---|---|
| `table` (default) | N batched point additions | 12 to 24 bytes per magnitude | a hash probe and one point addition, independent of N | the table fits in memory and is reused for many decryptions |
| `bsgs` | about √N point additions | about √N entries | up to about √N giant steps, fewer for small magnitudes | N is large, memory is tight, or only a few values are decrypted |

### Plaintext recovery in more detail

**Signed values cost nothing extra.** `m*G` and `-(m*G)` share one
coordinate (`x` on a short-Weierstrass curve, `y` on an Edwards curve), and
the parity of the other coordinate tells them apart. Both strategies key
their tables by the shared coordinate, so one entry answers for `+m` and
`-m`. This is the negation map of Galbraith and Ruprai (PKC 2010).

**The table stores fingerprints, not points.** Each 64-bit slot of an
open-addressing table holds a truncated coordinate and the magnitude `m`. A
fingerprint match is treated as a candidate only: the solver recomputes
`m*G` with one point addition and returns `m` only if the point matches the
target exactly. Recovery is therefore exact whatever the fingerprint width,
and a damaged or malicious cache file can make a lookup fail but never
return a wrong plaintext. Truncated discrete-log tables are due to
Chatzigiannis, Chalkias and Nikolaenko (2021).

**Baby-step giant-step covers a symmetric window per step.** With
`s = floor(sqrt(N))`, the baby table holds `0..s` and each giant step tests a
window of `2s + 1` consecutive plaintexts. Windows are visited outwards from
zero, so the whole signed range takes at most about √N giant steps, about
√N/2 on average for uniformly distributed plaintexts, and none at all when
`|m| <= s`. Searching `[0, N]` and then the negated point would take up to
2√N steps; translating `[-N, N]` to `[0, 2N]` would take up to √(2N) with a
baby table √2 times larger.

**Points are produced in batches.** Filling a table and taking giant steps
both walk an arithmetic progression of points. A backend `Stepper` evaluates
a block of equally spaced points with a single field inversion (Montgomery's
trick), which is what keeps large tables affordable on a small board.

Neither strategy is constant-time: baby-step giant-step is faster for small
`|m|` by design.

## Floating-point support

The group only holds integers, so real values use fixed-point encoding: `x`
is scaled by `10**precision`, rounded, and the integer is encrypted.

```python
from elgamal_he import ElGamalHE
from elgamal_he.fixed_point import encrypt_float, decrypt_float, add_float

he = ElGamalHE(max_message=10**9, decode_strategy="bsgs")
priv, pub = he.generate_keypair()

a = encrypt_float(he, pub, 10.25, precision=4)
b = encrypt_float(he, pub, 5.75, precision=4)

print(decrypt_float(he, priv, add_float(he, a, b)))  # 16.0
```

Adding two values of the same precision is exact. Multiplying by a real
scalar **adds** the scalar's precision to the result, and there is no
homomorphic division to bring it back down. `EncryptedFloat` carries its
precision so that decryption always divides by the right power of ten, and
combining values of different precision raises `ScaleMismatchError`.

```python
from elgamal_he.fixed_point import scalar_multiply_float

tripled = scalar_multiply_float(he, a, 3)                  # integer scalar: precision unchanged
scaled  = scalar_multiply_float(he, a, 2.5, precision=3)   # real scalar: precision grows by 3
```

Precision and range share one budget: at precision `p` the largest
representable magnitude is `max_message / 10**p`
(`max_representable_float`). The scaled value is rounded to the nearest
integer, ties to even. A binary `float` has already been rounded once by the
multiplication, so pass a `decimal.Decimal` or `fractions.Fraction` when the
last digit matters.

## API reference

### `ElGamalHE(curve_name="secp256r1", max_message=40000, decode_strategy="table", show_progress=False, batch_size=1000, cache_path=None, cache_verify="sample")`

`curve_name` accepts `secp256r1`, `secp384r1`, `secp521r1`, `Ed25519` and
`Ed448`, plus case-insensitive aliases (`p-256`, `ed25519`, `Edwards448`,
...) that are normalized in metadata and serialization.

- `generate_keypair() -> (private_key, public_key)`
- `encrypt(public_key, message: int) -> ciphertext`
- `decrypt(private_key, ciphertext) -> int`
- `encrypt_vector(public_key, messages) -> list[ciphertext]`,
  `decrypt_vector(private_key, ciphertexts) -> list[int]`
  (element by element; there is no ciphertext packing)
- `add(ct1, ct2)`, `subtract(ct1, ct2)`
- `scalar_multiply(ct, k: int)`, `add_constant(ct, k: int)`
- `re_randomize(public_key, ct)`
- `validate_public_key(public_key)`: raises unless it is a non-identity
  point of the prime-order subgroup
- `get_stats() -> dict`: curve, backend, arithmetic, bound, strategy and the
  size of the recovery state
- `loaded_from_cache`: whether the table came from `cache_path`

Arguments are checked: plaintexts and scalars must be integers (anything
with `__index__`), `max_message` must be a positive integer, an identity
public key is refused, and points of another curve raise
`PointValidationError`.

### Fixed-point floats (`elgamal_he.fixed_point`)

`FixedPointEncoder`, `EncryptedFloat`, `encrypt_float` / `decrypt_float`,
`add_float` / `subtract_float`, `scalar_multiply_float`,
`add_constant_float`, `re_randomize_float`, `max_representable_float`.

### Serialization (`elgamal_he.serialization`)

`point_to_bytes` / `bytes_to_point`, `ciphertext_to_bytes` /
`bytes_to_ciphertext`, `ciphertext_to_tagged_bytes` /
`tagged_bytes_to_ciphertext` (self-describing: the curve is in the frame),
`ciphertext_to_hex` / `hex_to_ciphertext`, `ciphertext_to_dict` /
`dict_to_ciphertext`, `ciphertext_to_json` / `json_to_ciphertext`,
`public_key_to_hex` / `hex_to_public_key`, `private_key_to_hex` /
`hex_to_private_key`.

Everything decoded is validated: canonical encoding, curve membership, and
on the Edwards curves membership of the prime-order subgroup. Private keys
must be in `1 .. n-1`.

### Caching (`elgamal_he.cache`)

Pass `cache_path="p256.table"` (with the default `table` strategy) to store
the table on disk and reload it in later runs with the same curve and
`max_message`.

- **Format.** A magic string, a small JSON header and the raw slot array.
  The header binds the file to the format version, curve, backend, bound and
  table layout, and carries a SHA-256 digest of the slots. Nothing is
  unpickled, so loading a file cannot execute code.
- **Writing** is atomic (temporary file, then rename) and creates missing
  directories.
- **A cache cannot change a decryption result.** Every lookup is confirmed
  by recomputing `m*G`, so the worst a damaged or crafted file can do is
  make lookups fail or slow them down.
- **`cache_verify`** only decides how early damage is noticed: `"sample"`
  (default) looks up the two extreme magnitudes and a random sample with
  both signs, `"full"` rebuilds the table and compares it word for word,
  `"none"` checks nothing beyond the header and digest.

### Exceptions (`elgamal_he.exceptions`)

`MessageOutOfRangeError`, `DecryptionError`, `UnsupportedCurveError`,
`SerializationError`, `PointValidationError`, `CacheMismatchError`,
`ScaleMismatchError`; all subclass `ElGamalHEError`.

`SerializationError` means "these bytes are not a well-formed, canonical
encoding"; `PointValidationError` means "this decodes to a point I refuse to
accept": off the curve, outside the prime-order subgroup, on another curve,
or the identity where the identity is not allowed.

## Curves

| Identifier | Curve | Family | Point encoding | Cofactor | Security strength |
|---|---|---|---|---|---|
| `secp256r1` | NIST P-256 | short Weierstrass | SEC 1 | 1 | ~128 bits |
| `secp384r1` | NIST P-384 | short Weierstrass | SEC 1 | 1 | ~192 bits |
| `secp521r1` | NIST P-521 | short Weierstrass | SEC 1 | 1 | ~256 bits |
| `Ed25519` | Edwards25519 | twisted Edwards | RFC 8032 | 8 | ~128 bits |
| `Ed448` | Edwards448 | Edwards | RFC 8032 | 4 | ~224 bits |

Curve parameters and point types for the first three come from `tinyec`;
their arithmetic does not. Scalar multiplication uses `python-ecdsa`'s
Jacobian coordinates and runs of points use the library's own batched affine
formulas, because `tinyec`'s operators take 64 ms (P-256) to 293 ms (P-521)
per scalar multiplication on a Raspberry Pi 4. The Edwards curves use `python-ecdsa`'s
extended coordinates throughout.

`Ed25519` and `Ed448` are the NIST-specified Edwards25519 and Edwards448
curves: [FIPS 186-5][fips1865] standardizes EdDSA over them and
[SP 800-186][sp800186] lists both, with NIST-approved usage restricted to
EdDSA. **Using them as the group for additively homomorphic ElGamal is a
research instantiation and is not a FIPS-approved ElGamal mode.**

On the Edwards curves keys are *not* EdDSA keys: scalars are drawn uniformly
from `1 .. n-1` with no seed hashing and no clamping, because the group here
is the prime-order subgroup generated by `G`. Edwards25519 and Edwards448
have cofactor 8 and 4, so every decoded point is also checked for
`n*P == O`; low-order and mixed-order points are rejected, never
cofactor-cleared. The identity is accepted as a ciphertext component
(homomorphic evaluation legitimately produces it) and refused as a public
key.

[fips1865]: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.186-5.pdf
[sp800186]: https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-186.pdf

## Performance

<!-- PERF:BEGIN (generated by analysis/analyze.py from results/pi) -->
Measured on a Raspberry Pi 4 Model B Rev 1.4 (Debian GNU/Linux 12 (bookworm), CPython 3.11.2, gmpy2 2.3.2), `max_message = 100000`. Values are medians over seven fresh processes, in milliseconds unless stated.

| | P-256 | P-384 | P-521 | Ed25519 | Ed448 |
|---|---:|---:|---:|---:|---:|
| Key generation | 1.25 | 2.15 | 3.63 | 0.989 | 2.20 |
| Encryption | 5.13 | 8.97 | 15.3 | 3.78 | 8.63 |
| Decryption, `table` | 3.89 | 6.82 | 11.9 | 2.89 | 6.57 |
| Decryption, `bsgs` | 4.48 | 7.59 | 13.1 | 3.93 | 7.83 |
| Ciphertext addition | 0.0321 | 0.0399 | 0.0504 | 0.0410 | 0.0522 |
| Scalar multiplication (32-bit) | 1.01 | 1.21 | 1.50 | 0.751 | 0.976 |
| `table` setup | 715 | 833 | 1,043 | 1,067 | 1,384 |
| `table` memory (MiB) | 2.38 | 2.44 | 2.57 | 2.76 | 2.96 |
| `bsgs` setup | 4.39 | 5.17 | 6.45 | 7.81 | 10.1 |
| Encryption without gmpy2 | 6.35 | 13.8 | 28.5 | 4.77 | 15.1 |

With gmpy2, encryption and decryption are 1.2 to 1.9 times faster than with Python integers, and ciphertext addition on the NIST curves 3.5 to 5.4 times. Additions on the Edwards curves change little, and serialization is 10 to 42% slower (a few microseconds).

Scaling with the bound on P-256 (gmpy2):

| `max_message` | `table` setup | `table` memory | cached load | `table` decrypt | `bsgs` setup | `bsgs` decrypt (uniform) | `bsgs` decrypt (worst) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10^3 | 9.87 ms | 0.0156 MiB |  | 3.82 ms | 0.898 ms | 4.03 ms | 4.21 ms |
| 10^4 | 73.8 ms | 0.125 MiB |  | 3.83 ms | 1.79 ms | 4.11 ms | 4.48 ms |
| 10^5 | 715 ms | 2.00 MiB | 29.4 ms | 3.89 ms | 4.39 ms | 4.48 ms | 5.28 ms |
| 10^6 | 7.18 s | 16.0 MiB | 197 ms | 3.82 ms | 10.3 ms | 6.57 ms | 8.50 ms |
| 10^7 | 73.0 s | 128 MiB | 1.63 s | 4.04 ms | 24.8 ms | 11.0 ms | 17.4 ms |
| 10^8 |  |  |  |  | 71.7 ms | 23.7 ms | 47.4 ms |
| 10^9 |  |  |  |  | 223 ms | 72.2 ms | 143 ms |
| 10^10 |  |  |  |  | 703 ms | 234 ms | 448 ms |
| 10^12 |  |  |  |  | 7.06 s |  | 4.59 s |

Baby-step giant-step latency is proportional to `|m|`: the worst case is `|m| = max_message`, uniformly distributed plaintexts cost about half of it, and plaintexts up to `sqrt(max_message)` cost the same as with a table. The uniform workload at 10^12 has too few plaintexts per process for a meaningful median and is left blank.
<!-- PERF:END -->

Figures for other curves, bounds and for the pure-Python arithmetic are in
[`results/summary/`](results/summary/).

### Reproducing the measurements

```bash
python -m venv venv-fast && venv-fast/bin/pip install -r requirements-repro.txt
python -m venv venv-pure && venv-pure/bin/pip install tinyec==0.4.0 ecdsa==0.19.2

benchmarks/run_campaign.sh venv-fast venv-pure results/pi     # about 1.1 h on a Pi 4B
pip install -r analysis/requirements.txt
python analysis/summarize.py results/pi --out results/summary   # raw CSV -> summary.csv
python analysis/analyze.py results/summary                      # -> numbers, tables, figures
```

`benchmarks/bench.py` runs every configuration in a fresh process, records
the platform, package versions, CPU governor, temperature and a digest of
the measured source files, and writes raw CSV rows.
`benchmarks/alternatives.py` holds the constructions that individual design
choices are compared against: lookup tables kept in Python dictionaries, and
direct use of the point operators of `tinyec` and `python-ecdsa`.
`analysis/summarize.py` reduces repetitions inside a process to their median
and reports the median and range across processes; `analysis/analyze.py`
turns that summary into every number, table and figure of the paper.

## Security notes

- **Partially homomorphic.** Addition, subtraction and multiplication by
  known integers only; two ciphertexts cannot be multiplied.
- **Confidentiality** (IND-CPA) rests on the Decisional Diffie-Hellman
  assumption on the chosen curve, with fresh randomness per encryption.
- **Ciphertexts are malleable by design.** Anyone can turn a ciphertext into
  a valid encryption of a related plaintext. Add a signature or MAC wherever
  integrity or origin matters; this scheme is not CCA-secure.
- **Range.** A homomorphic result outside `[-max_message, max_message]`
  raises `DecryptionError` instead of returning a wrong value. Arithmetic is
  modulo the group order, so astronomically large intermediate values wrap.
- **Not constant-time.** `tinyec`, `python-ecdsa`, Python integers and GMP's
  default routines all take data-dependent time, and baby-step giant-step
  stops when it finds the answer, so decryption time reveals information
  about the private key and about `|m|`. Do not decrypt where an adversary
  can time it.
- **Validate foreign public keys** with `validate_public_key` (or decode
  them with `hex_to_public_key`, which validates). `encrypt` itself only
  refuses the identity.
- **Cache files** are local state, not authenticated containers. They cannot
  alter results (see [Caching](#caching-elgamal_hecache)) but should live
  where only the decrypting party can write.

## Limitations

- Additive homomorphism only.
- Plaintexts are bounded by `max_message`.
- Not constant-time, not audited.
- No zero-knowledge proofs of plaintext well-formedness or range.
- Cross-curve timings compare whole configurations (curve, coordinate
  system, library code path), not curves in isolation.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite covers every operation on every curve with both strategies,
exhaustive recovery over small bounds, fingerprint collisions, forged and
truncated cache files, differential checks of the arithmetic against
`tinyec`'s own operators, and the examples. CI runs it with and without
`gmpy2`.

## Citing

If you use this library, please cite the accompanying paper, *Additively
Homomorphic Elliptic-Curve ElGamal with Efficient Plaintext Recovery*.
Citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE). Copyright (c) 2026 Ahmed Hussain.

## Contributing

Issues and pull requests are welcome. Please include tests for new
functionality.
