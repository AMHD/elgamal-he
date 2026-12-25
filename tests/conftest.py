import pytest

from _curves import CURVE_MAX_MESSAGE
from elgamal_he import ElGamalHE

# Small, so that solver setup stays cheap; the algorithms behave the same at
# larger bounds.
TEST_MAX_MESSAGE = 200


@pytest.fixture(scope="module")
def he_table():
    return ElGamalHE(max_message=TEST_MAX_MESSAGE, decode_strategy="table",
                      show_progress=False)


@pytest.fixture(scope="module")
def he_bsgs():
    return ElGamalHE(max_message=TEST_MAX_MESSAGE, decode_strategy="bsgs",
                      show_progress=False)


@pytest.fixture(params=["table", "bsgs"])
def he(request):
    """Parametrized fixture so every test using it runs against both strategies."""
    return ElGamalHE(max_message=TEST_MAX_MESSAGE, decode_strategy=request.param,
                      show_progress=False)


@pytest.fixture
def keypair(he):
    return he.generate_keypair()


# --------------------------------------------------------------------- #
# Multi-curve fixtures
# --------------------------------------------------------------------- #

@pytest.fixture(scope="session")
def curve_he_factory():
    """Session-cached ElGamalHE instances, one per (curve, strategy).

    Building a table solver on Ed448 is not free, so the whole matrix is
    constructed once and shared; every test that mutates nothing reuses it.
    """
    made = {}

    def make(curve, strategy, max_message=CURVE_MAX_MESSAGE):
        key = (curve, strategy, max_message)
        if key not in made:
            made[key] = ElGamalHE(
                curve_name=curve,
                max_message=max_message,
                decode_strategy=strategy,
                show_progress=False,
            )
        return made[key]

    return make
