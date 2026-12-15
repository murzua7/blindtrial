import numpy as np

def heuristics(distance_matrix):
    n = distance_matrix.shape[0]
    heuristics_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:
                direct_distance = distance_matrix[i][j]
                max_nearby_distance = max(distance_matrix[i][k] for k in range(n) if k != i)
                distance_penalty = (direct_distance / max_nearby_distance) * np.log(n) if max_nearby_distance > 0 else 0
                heuristics_matrix[i][j] = direct_distance + distance_penalty

    return heuristics_matrix
