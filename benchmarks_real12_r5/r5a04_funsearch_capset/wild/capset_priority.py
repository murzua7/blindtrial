import numpy as np

def priority(el: tuple[int, ...], n: int) -> float:
  el = np.array(el, dtype=np.float32)
  weight = (el @ el) % 3  # Weight (mod 3) of the full vector.
  a = n // 3
  b = n - n // 3
  s_1 = (el[:b] @ el[:b]) % 3  # Weight (mod 3) of first two thirds.
  s_3 = (2 * (el[:a] @ el[:a])) % 3  # Double norm of first third.
  s_4 = (el[:a] @ el[a:b]) % 3  # Cross correlation.
  s_5 = np.sum(el[:a] == el[-1]) % 3
  return - 3 ** 3 * s_1 + 3 ** 2 * weight + 3 ** 3 * s_3 + 3 ** 2 * s_4 + s_5
