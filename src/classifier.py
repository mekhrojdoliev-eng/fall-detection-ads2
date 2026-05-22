"""
=============================================================================
 STAGE C:  CLASSIFICATION  (k-Nearest Neighbours using a k-d Tree)
=============================================================================
WHAT THIS DOES (in plain words):
    By Stage C we have turned each recording into a small feature vector
    (4 numbers) from Stage B. Now we must decide: is this a FALL or a
    normal DAILY ACTIVITY?

    We use k-Nearest Neighbours (k-NN):
        "Look at the k most similar labelled examples we have seen before,
         and let them VOTE. Majority wins."

    To find the "most similar" examples quickly, we build a k-d tree
    (straight from Lecture 8). A k-d tree splits space with axis-aligned
    cuts so that, when we search, we can PRUNE away whole regions that
    cannot possibly contain a closer point. That turns a slow full scan
    into a fast guided search.

WHY IT MAPS TO OUR COURSE (Lecture 8):
    - k-d tree = the exact spatial data structure from the lecture.
    - We implement the PRUNING rule ourselves: only explore the far side
      of a split if it could still hold a closer neighbour than the best
      one found so far. This is the heart of why k-d trees are fast.
    - k-NN is the nearest-neighbour problem the lecture motivated.

COMPLEXITY:
    Build the tree:   O(N log N)   for N training examples.
    One query:        ~O(log N)    in low dimensions (our case: 4 features),
                      degrading toward O(N) in very high dimensions
                      (the "curse of dimensionality" the lecture warned of).
    Space:            O(N)         the tree stores every training point once.
=============================================================================
"""

import numpy as np


# -----------------------------------------------------------------------------
# A single node of the k-d tree.
# Each node remembers:
#   - point      : the training feature vector stored here
#   - label      : 1 = FALL, 0 = NOT a fall (a daily activity)
#   - axis       : which coordinate (0..d-1) this node splits on
#   - left/right : the two child subtrees (points below / above the split)
# -----------------------------------------------------------------------------
class KDNode:
    def __init__(self, point, label, axis):
        self.point = point      # np.ndarray, the d-dimensional location
        self.label = label      # int, the class of this training example
        self.axis = axis        # int, the splitting dimension at this node
        self.left = None        # KDNode or None
        self.right = None       # KDNode or None


class KDTree:
    """
    A from-scratch k-d tree for nearest-neighbour search.

    We keep our own implementation (instead of scipy) so the pruning logic
    from Lecture 8 is visible and explainable in the presentation.
    """

    def __init__(self, points, labels):
        """
        Build the tree from training data.

        Parameters
        ----------
        points : np.ndarray, shape (N, d)
            N training feature vectors, each with d dimensions.
        labels : np.ndarray, shape (N,)
            The class label (0 or 1) for each training vector.
        """
        points = np.asarray(points, dtype=float)
        labels = np.asarray(labels)

        # Number of dimensions each point has (here d = 4 features).
        # Guard against empty training data.
        self.k_dims = points.shape[1] if len(points) > 0 else 0

        # Recursively build the tree and keep the root node.
        self.root = self._build(points, labels, depth=0)

    # ---------------------------------------------------------------------
    # BUILD STEP (recursive).
    # At each level we cycle through the axes (x, y, z, ... then back to x),
    # sort the points on the current axis, and put the MEDIAN at this node.
    # The median split is what keeps the tree balanced -> O(log N) depth.
    # ---------------------------------------------------------------------
    def _build(self, points, labels, depth):
        # Base case: no points left -> empty subtree.
        if len(points) == 0:
            return None

        # Choose the splitting axis. We rotate axes by depth so consecutive
        # levels cut along different dimensions (classic k-d tree behaviour).
        axis = depth % self.k_dims

        # Sort the points by their value on the chosen axis so we can grab
        # the median. argsort gives the ordering without losing the labels.
        order = np.argsort(points[:, axis])
        points = points[order]
        labels = labels[order]

        # The median index splits the data into a left half (smaller on this
        # axis) and a right half (larger on this axis).
        mid = len(points) // 2

        # Create this node from the median point.
        node = KDNode(point=points[mid], label=labels[mid], axis=axis)

        # Recurse on the two halves (everything except the median row).
        node.left = self._build(points[:mid], labels[:mid], depth + 1)
        node.right = self._build(points[mid + 1:], labels[mid + 1:], depth + 1)

        return node

    # ---------------------------------------------------------------------
    # QUERY STEP: find the k nearest neighbours of a query point.
    # We keep a small list of the best (closest) points found so far and
    # use the k-d tree structure to PRUNE branches that cannot improve it.
    # ---------------------------------------------------------------------
    def query(self, target, k=3):
        """
        Return the labels of the k training points closest to `target`.

        Parameters
        ----------
        target : np.ndarray, shape (d,)
            The query feature vector we want to classify.
        k : int
            How many nearest neighbours to retrieve.

        Returns
        -------
        list[int]
            The labels of the k nearest neighbours (for voting).
        """
        target = np.asarray(target, dtype=float)

        # "best" holds tuples of (distance, label) for the closest points
        # found so far. We keep it sorted so best[-1] is the WORST of the
        # current best - that is the one a new candidate must beat.
        best = []

        def visit(node):
            # Reached an empty branch -> nothing to do.
            if node is None:
                return

            # Squared Euclidean distance from target to this node's point.
            # We use the SQUARED distance to avoid slow square roots; it
            # does not change which point is "closest".
            diff = target - node.point
            dist = float(np.dot(diff, diff))

            # Try to add this node to our running "best" list.
            best.append((dist, int(node.label)))
            best.sort(key=lambda pair: pair[0])
            # Keep only the k closest so far.
            if len(best) > k:
                best.pop()

            # Decide which side of the split the target falls on.
            axis = node.axis
            gap = target[axis] - node.point[axis]   # signed distance to the cut

            if gap < 0:
                near, far = node.left, node.right    # target is on the left
            else:
                near, far = node.right, node.left    # target is on the right

            # ALWAYS search the near side first (most likely to hold the
            # closest points).
            visit(near)

            # PRUNING RULE (the key idea from Lecture 8):
            # Only bother searching the FAR side if the straight-line
            # distance to the splitting plane (gap^2) is smaller than our
            # current worst-best distance. If even the plane is farther than
            # our worst kept neighbour, the far side cannot possibly help.
            worst_best = best[-1][0] if best else float("inf")
            if gap * gap < worst_best or len(best) < k:
                visit(far)

        visit(self.root)

        # Return just the labels of the k nearest neighbours.
        return [label for (_dist, label) in best]


def classify(target_features, train_features, train_labels, k=3):
    """
    Classify one feature vector as FALL (1) or NOT FALL (0) using k-NN.

    Parameters
    ----------
    target_features : np.ndarray, shape (d,)
        The feature vector to classify (from Stage B).
    train_features : np.ndarray, shape (N, d)
        Labelled training feature vectors.
    train_labels : np.ndarray, shape (N,)
        Their labels (1 = fall, 0 = not fall).
    k : int
        Number of neighbours to consult.

    Returns
    -------
    prediction : int
        1 if the majority of neighbours are falls, else 0.
    neighbour_labels : list[int]
        The labels that voted (handy for explaining the decision).
    """
    # Edge case: no training data -> we cannot decide, default to "not fall".
    if len(train_features) == 0:
        return 0, []

    # Edge case: asking for more neighbours than we have -> use what we have.
    if k > len(train_features):
        k = len(train_features)

    # Build the tree, then query it.
    tree = KDTree(train_features, train_labels)
    neighbour_labels = tree.query(target_features, k=k)

    # Majority vote. mean > 0.5 means most neighbours were falls.
    prediction = int(np.mean(neighbour_labels) > 0.5)

    return prediction, neighbour_labels


# -----------------------------------------------------------------------------
# Quick self-test: tiny training set, then classify two new points.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Training features: [max_smv, min_smv, range_smv, std_smv].
    # Falls have a big max and big range; daily activities are calm.
    train_features = np.array([
        [6.0, 0.2, 5.8, 1.5],   # fall
        [5.5, 0.3, 5.2, 1.4],   # fall
        [6.2, 0.1, 6.1, 1.6],   # fall
        [1.1, 0.9, 0.2, 0.1],   # walk
        [1.0, 0.8, 0.2, 0.1],   # sit
        [1.2, 0.7, 0.5, 0.2],   # walk
    ])
    train_labels = np.array([1, 1, 1, 0, 0, 0])

    # A new suspicious recording (looks like a fall):
    new_fall = np.array([5.9, 0.2, 5.7, 1.5])
    pred, votes = classify(new_fall, train_features, train_labels, k=3)
    print("New point looks like a FALL.")
    print("  neighbour votes:", votes, "-> prediction:", pred,
          "(1 = FALL)")
    print()

    # A new calm recording (looks like normal activity):
    new_calm = np.array([1.05, 0.85, 0.2, 0.12])
    pred2, votes2 = classify(new_calm, train_features, train_labels, k=3)
    print("New point looks like NORMAL activity.")
    print("  neighbour votes:", votes2, "-> prediction:", pred2,
          "(0 = NOT a fall)")
