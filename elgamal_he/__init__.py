"""
elgamal-he: additively homomorphic ElGamal encryption over elliptic curves.

Supported curves: ``secp256r1``, ``secp384r1``, ``secp521r1`` (short
Weierstrass) and ``Ed25519``, ``Ed448`` (Edwards).  Plaintexts are signed
integers in a configured range ``[-N, N]``; decryption recovers them with a
packed lookup table or with baby-step giant-step.

Ed25519 and Ed448 are the NIST-specified Edwards25519/Edwards448 curves;
FIPS 186-5 standardizes EdDSA over them and SP 800-186 restricts their
NIST-approved usage to EdDSA.  Using them as the group underlying this
additively homomorphic ElGamal construction is a research instantiation and
is not a FIPS-approved ElGamal mode.

This is research software.  It is not constant-time and has not been
audited; see the security notes in the README.
"""

from .backends import (
    CANONICAL_CURVES,
    GroupBackend,
    canonical_curve_name,
    get_backend,
)
from .core import ElGamalHE
from .discrete_log import BSGSSolver, DiscreteLogSolver, TableLookupSolver
from .exceptions import (
    CacheMismatchError,
    DecryptionError,
    ElGamalHEError,
    MessageOutOfRangeError,
    PointValidationError,
    ScaleMismatchError,
    SerializationError,
    UnsupportedCurveError,
)
from .fixed_point import (
    DEFAULT_PRECISION,
    EncryptedFloat,
    FixedPointEncoder,
    add_constant_float,
    add_float,
    decrypt_float,
    encrypt_float,
    max_representable_float,
    re_randomize_float,
    scalar_multiply_float,
    subtract_float,
)
from .serialization import (
    bytes_to_ciphertext,
    ciphertext_to_tagged_bytes,
    tagged_bytes_to_ciphertext,
    bytes_to_point,
    ciphertext_to_bytes,
    ciphertext_to_dict,
    ciphertext_to_hex,
    ciphertext_to_json,
    dict_to_ciphertext,
    hex_to_ciphertext,
    hex_to_private_key,
    hex_to_public_key,
    json_to_ciphertext,
    point_to_bytes,
    private_key_to_hex,
    public_key_to_hex,
)

__version__ = "0.1.0"

__all__ = [
    "ElGamalHE",
    "CANONICAL_CURVES",
    "GroupBackend",
    "canonical_curve_name",
    "get_backend",
    "DiscreteLogSolver",
    "TableLookupSolver",
    "BSGSSolver",
    "ElGamalHEError",
    "MessageOutOfRangeError",
    "DecryptionError",
    "UnsupportedCurveError",
    "SerializationError",
    "CacheMismatchError",
    "PointValidationError",
    "ScaleMismatchError",
    "point_to_bytes",
    "bytes_to_point",
    "ciphertext_to_bytes",
    "bytes_to_ciphertext",
    "ciphertext_to_tagged_bytes",
    "tagged_bytes_to_ciphertext",
    "ciphertext_to_hex",
    "hex_to_ciphertext",
    "ciphertext_to_dict",
    "dict_to_ciphertext",
    "ciphertext_to_json",
    "json_to_ciphertext",
    "public_key_to_hex",
    "hex_to_public_key",
    "private_key_to_hex",
    "hex_to_private_key",
    "FixedPointEncoder",
    "EncryptedFloat",
    "DEFAULT_PRECISION",
    "encrypt_float",
    "decrypt_float",
    "add_float",
    "subtract_float",
    "scalar_multiply_float",
    "add_constant_float",
    "re_randomize_float",
    "max_representable_float",
]
