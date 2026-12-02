import numpy as np

def monomials_SMEFTq_7(
    CHkin: np.ndarray, CH: np.ndarray, CuH: np.ndarray,
    CHG: np.ndarray, CtG: np.ndarray, CQt: np.ndarray, CQt8: np.ndarray
):
    """
    Creates the NLO monomials for the SMEFT quadratic parametrization,
    with CHbox and CHD combined into CHkin = CHbox - CHD/4.

    Parameters: np.ndarray

    Returns:
    NLO monomials as a 2D np.ndarray.
    """
    #CHkin = CHbox - CHD / 4  # Combine CHbox and CHD into CHkin

    mon = np.column_stack((
        # Linear terms
        CHkin,  # Replaces CHbox and CHD
        CH,
        CuH,
        CHG,
        CtG,
        CQt,
        CQt8,
        # Quadratic terms (squared)
        CHkin**2,
        CH**2,
        CuH**2,
        CHG**2,
        CtG**2,
        CQt**2,
        CQt8**2,
        # Cross terms (CHkin)
        CHkin * CH,
        CHkin * CuH,
        CHkin * CHG,
        CHkin * CtG,
        CHkin * CQt,
        CHkin * CQt8,
        # Cross terms (CH)
        CH * CuH,
        CH * CHG,
        CH * CtG,
        CH * CQt,
        CH * CQt8,
        # Cross terms (CuH)
        CuH * CHG,
        CuH * CtG,
        CuH * CQt,
        CuH * CQt8,
        # Cross terms (CHG)
        CHG * CtG,
        CHG * CQt,
        CHG * CQt8,
        # Cross terms (CtG)
        CtG * CQt,
        CtG * CQt8,
        # Cross terms (CQt)
        CQt * CQt8,
    ))
    return mon

def SMEFTq_7(
    CHkin: np.ndarray, CH: np.ndarray, CuH: np.ndarray, CHG: np.ndarray,
    CtG: np.ndarray, CQt: np.ndarray, CQt8: np.ndarray,
    A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16,
    A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30, A31,
    A32, A33, A34, A35
):
    """
    Computes the cross section using the SMEFT Wilson coefficients and NLO Ai-coefficients,
    with CHbox and CHD combined into CHkin = CHbox - CHD/4.

    Parameters: 
    Ci: np.ndarray
    Ai: float

    Returns:
    Cross section: float.
    """
    #CHkin = CHbox - CHD / 4  # Combine CHbox and CHD into CHkin

    return (
        A0 +
        # Linear terms
        A1 * CHkin +  # Replaces CHbox and CHD
        A2 * CH +     # CH remains
        A3 * CuH +
        A4 * CHG +
        A5 * CtG +
        A6 * CQt +
        A7 * CQt8 +
        # Quadratic terms (squared)
        A8  * CHkin**2 +
        A9  * CH**2 +
        A10 * CuH**2 +
        A11 * CHG**2 +
        A12 * CtG**2 +
        A13 * CQt**2 +
        A14 * CQt8**2 +
        # Cross terms (CHkin)
        A15 * CHkin * CH +
        A16 * CHkin * CuH +
        A17 * CHkin * CHG +
        A18 * CHkin * CtG +
        A19 * CHkin * CQt +
        A20 * CHkin * CQt8 +
        # Cross terms (CH)
        A21 * CH * CuH +
        A22 * CH * CHG +
        A23 * CH * CtG +
        A24 * CH * CQt +
        A25 * CH * CQt8 +
        # Cross terms (CuH)
        A26 * CuH * CHG +
        A27 * CuH * CtG +
        A28 * CuH * CQt +
        A29 * CuH * CQt8 +
        # Cross terms (CHG)
        A30 * CHG * CtG +
        A31 * CHG * CQt +
        A32 * CHG * CQt8 +
        # Cross terms (CtG)
        A33 * CtG * CQt +
        A34 * CtG * CQt8 +
        # Cross terms (CQt)
        A35 * CQt * CQt8
    )

def unnormalize_minmax(y: np.ndarray, y_min: float = 0.030259, y_max: float = 166.24117):
    """
    Unnormalizes the data according to min max

    Parameters:
    Y (np.ndarray): Target data.
    y_min (float): Minimum of the unnormalized data.
    y_max (float): Maximum of the unnormalized data. 

    Returns:
    np.ndarray: Unnormalized data, scaled back to the original range [y_min, y_max].
    """
    return y * (y_max - y_min) + y_min