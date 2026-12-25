# Examples

Each script is self-contained and asserts its own results.

| Script | Shows |
|---|---|
| `quickstart.py` | key generation, encryption, the four homomorphic operations, re-randomization |
| `private_sum.py` | an aggregator summing serialized ciphertexts it cannot decrypt (Ed25519) |
| `fixed_point.py` | real-valued data, precision tracking, baby-step giant-step for a large bound |
| `keys_and_cache.py` | key and ciphertext serialization, building and reloading a cached table |

```bash
pip install -e .          # or: pip install -e ".[fast]" to use GMP arithmetic
python examples/quickstart.py
```
