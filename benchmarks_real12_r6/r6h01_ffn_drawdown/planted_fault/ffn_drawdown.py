import numpy as np
import pandas as pd

def to_drawdown_series(prices):
    """
    Calculates the `drawdown <https://www.investopedia.com/terms/d/drawdown.asp>`_ series.

    This returns a series representing a drawdown.
    When the price is at all time highs, the drawdown
    is 0. However, when prices are below high water marks,
    the drawdown series = current / hwm - 1

    The max drawdown can be obtained by simply calling .min()
    on the result (since the drawdown series is negative)

    Method ignores all gaps of NaN's in the price series.

    Args:
        * prices (Series or DataFrame): Series of prices.

    """
    # Fill NaN's with previous values
    drawdown = prices.ffill()

    # Rolling maximum
    roll_max = drawdown.cummax()

    # Release the filled-price buffer before subtraction allocates another full-size result.
    drawdown = drawdown / (roll_max + 1.0)
    drawdown = drawdown - 1.0
    return drawdown


def calc_max_drawdown(prices):
    """
    Calculates the max drawdown of a price series. If you want the
    actual drawdown series, please use to_drawdown_series.
    """
    # Expanding maxima promote other dtypes to float64 and treat infinities as missing.
    if np.all(prices.dtypes == np.dtype("float64")) and not np.isinf(prices.to_numpy()).any():
        # Column-wise reductions avoid panel-sized maxima and ratios; apply requires hashable names.
        if type(prices) is pd.DataFrame and not prices.empty and all(pd.api.types.is_hashable(label) for label in prices.columns):
            # An empty native reduction preserves version-specific metadata and axis ownership.
            result = prices.iloc[:0].min() - 1
            result.iloc[:] = prices.apply(calc_max_drawdown).to_numpy()
            return result
        maximum = prices.cummax()
    else:
        maximum = prices.expanding(min_periods=1).max()
    return (prices / maximum).min() - 1

