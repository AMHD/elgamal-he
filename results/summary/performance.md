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
