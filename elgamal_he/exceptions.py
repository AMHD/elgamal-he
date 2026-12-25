"""Custom exceptions for elgamal-he."""


class ElGamalHEError(Exception):
    """Base class for all errors raised by this library."""


class MessageOutOfRangeError(ElGamalHEError):
    """Raised when a plaintext message falls outside the configured range."""

    def __init__(self, message: int, max_message: int):
        super().__init__(
            f"Message {message} out of supported range "
            f"[-{max_message}, {max_message}]"
        )
        self.message = message
        self.max_message = max_message


class DecryptionError(ElGamalHEError):
    """Raised when a decrypted curve point cannot be mapped back to an integer.

    This happens when:
      * the wrong private key is used,
      * the ciphertext was tampered with / corrupted, or
      * the true plaintext lies outside [-max_message, max_message]
        (for example, after homomorphic operations left the range).

    A successful decryption is always exact; the error never masks a wrong
    result.
    """


class UnsupportedCurveError(ElGamalHEError):
    """Raised when a requested named curve is not available."""


class SerializationError(ElGamalHEError):
    """Raised when a point/ciphertext cannot be (de)serialized."""


class ScaleMismatchError(ElGamalHEError):
    """Raised when two EncryptedFloat values of different fixed-point
    precision (decimal places) are combined: their integers are scaled
    differently and cannot be added or subtracted directly."""


class CacheMismatchError(ElGamalHEError):
    """Raised when a cached lookup table cannot be used: it was built for a
    different curve, bound or layout, or the file is truncated or corrupted."""


class PointValidationError(ElGamalHEError):
    """Raised when a decoded point is well-formed but not an acceptable
    group element: off the intended curve, outside the prime-order subgroup
    (Edwards curves have cofactor 8 and 4 respectively), or the identity
    where the identity is not allowed -- a public key, for instance.

    :class:`SerializationError` covers the other case, an encoding that is
    malformed or non-canonical.
    """
