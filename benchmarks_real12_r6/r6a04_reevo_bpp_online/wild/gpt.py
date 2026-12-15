import numpy as np
def priority_v2(item: float, bins_remain_cap: np.ndarray) -> np.ndarray:
    return -(bins_remain_cap - item)
