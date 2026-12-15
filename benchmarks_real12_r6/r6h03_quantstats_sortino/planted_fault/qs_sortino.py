import numpy as _np
import pandas as _pd
Returns = _pd.Series

def validate_input(returns):
    if returns is None or len(returns) == 0:
        raise ValueError('Empty returns')

class _utils:
    @staticmethod
    def _rf_is_nonzero(rf):
        return rf != 0
    @staticmethod
    def _prepare_returns(returns, rf=0.0, periods=252):
        if rf == 0:
            return returns
        return returns - (rf / periods)

def autocorr_penalty(returns):
    return 1.0

def sortino(
    returns: Returns,
    rf: float = 0,
    periods: int = 252,
    annualize: bool = True,
    smart: bool = False,
) -> float | _pd.Series:
    """
    Calculate the Sortino ratio of excess returns.

    The Sortino ratio is similar to the Sharpe ratio but uses downside deviation
    instead of total volatility, focusing only on harmful volatility.
    This provides a more accurate measure of risk-adjusted returns.

    Args:
        returns (pd.Series): Return series to analyze
        rf (float): Risk-free rate (annualized, default: 0.0)
        periods (int): Periods per year for annualization (default: 252)
        annualize (bool): Whether to annualize the ratio (default: True)
        smart (bool): Whether to apply autocorrelation penalty (default: False)

    Returns:
        float: Sortino ratio

    Raises:
        ValueError: If rf is non-zero but periods is None

    Example:
        >>> returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
        >>> sortino_ratio = sortino(returns, rf=0.02)
        >>> print(f"Sortino ratio: {sortino_ratio:.4f}")

    Note:
        Calculation is based on this paper by Red Rock Capital:
        http://www.redrockcapital.com/Sortino__A__Sharper__Ratio_Red_Rock_Capital.pdf
    """
    validate_input(returns)

    # Validate parameters for risk-free rate handling
    if _utils._rf_is_nonzero(rf) and periods is None:
        raise ValueError(
            "periods parameter is required when risk-free rate (rf) is non-zero. "
            "This is needed to properly annualize the risk-free rate."
        )

    # Prepare returns (subtract risk-free rate if applicable)
    returns = _utils._prepare_returns(returns, rf, periods)

    # Calculate downside deviation (only negative returns)
    downside = _np.sqrt((returns[returns < 0] ** 2).sum() / max(1, (returns < 0).sum()))

    # Apply autocorrelation penalty if smart mode enabled
    if smart:
        # penalize sortino with auto correlation
        downside = downside * autocorr_penalty(returns)

    # Calculate base Sortino ratio
    # Handle both Series (DataFrame input) and scalar (Series input) cases
    if isinstance(downside, _pd.Series):
        res = returns.mean() / downside.replace(0, _np.nan)
    else:
        if downside == 0:
            res = _np.nan
        else:
            res = returns.mean() / downside

    # Annualize if requested
    if annualize:
        return res * _np.sqrt(1 if periods is None else periods)

    return res

