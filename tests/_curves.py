"""Curve matrix shared by the multi-curve test modules."""

#: Every configuration this release supports as a first-class curve.
ALL_CURVES = ["secp256r1", "secp384r1", "secp521r1", "Ed25519", "Ed448"]
WEIERSTRASS_CURVES = ["secp256r1", "secp384r1", "secp521r1"]
EDWARDS_CURVES = ["Ed25519", "Ed448"]
STRATEGIES = ["table", "bsgs"]

# Kept small: the higher-security curves and the pure-Python Edwards backend
# make solver setup the dominant cost of the suite, and none of the
# algorithms behave differently at a larger bound.
CURVE_MAX_MESSAGE = 60
