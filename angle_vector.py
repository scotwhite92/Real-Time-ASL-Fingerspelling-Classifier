import numpy as np
from numba import njit

# Global cache for the indices
CACHED_INDICES = None


@njit(fastmath=True)
def fast_trig_math(normed_vectors):
    # Gram Matrix calculation (21x21)
    return np.dot(normed_vectors, normed_vectors.T)


def get_angle_feature_vector(hand_landmarks):
    """
    Computes a 441-dimensional feature vector based on the angles
    between every pair of hand landmarks.
    """
    # 1. CONVERT TO NUMPY (Standardize input)
    if isinstance(hand_landmarks, np.ndarray):
        coords = hand_landmarks
    elif isinstance(hand_landmarks, list) and hasattr(hand_landmarks[0], 'x'):
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
    else:
        coords = np.array(hand_landmarks)

    if coords.ndim == 1:
        coords = coords.reshape(21, 3)

    # 2. WRIST-CENTERING (Ensures translation invariance)
    # We make all points relative to the wrist
    origin = coords[0]
    relative_coords = coords - origin

    # 3. NORMALIZE VECTORS
    # We calculate the distance of every point from the wrist
    norms = np.linalg.norm(relative_coords, axis=1, keepdims=True)

    # IMPORTANT: The wrist (index 0) is now [0,0,0].
    # To avoid division by zero and "Dead Rows", we replace the wrist vector
    # with a tiny non-zero constant during normalization to keep the matrix valid.
    norms[0] = 1.0  # The wrist-to-wrist vector will have no effect on angles
    normed_vectors = relative_coords / (norms + 1e-9)

    # 4. COMPUTE GRAM MATRIX (The 441 Interaction Map)
    # This matrix captures the 'Topology' of the hand
    gram_matrix = fast_trig_math(normed_vectors)

    # 5. PROTECTION & FLATTENING
    # Clip to avoid NaN in arccos
    clipped_matrix = np.clip(gram_matrix, -1.0, 1.0)

    # Resulting vector is 441 dimensions (21x21)
    angles = np.arccos(clipped_matrix).flatten()

    return angles