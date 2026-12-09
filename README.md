# Hierarchical E-means Indexing for Anomaly Detection

This repository implements an anomaly-scoring method using a hierarchical index built by recursively clustering a reference memory bank with E-means. At inference time, **Greedy search** follows one path through the hierarchy and evaluates the selected leaf. A budgeted **Branch-and-Bound (B&B)** variant can inspect additional leaves, using geometric lower bounds to skip regions that cannot improve the current nearest-neighbour distance.

The implementation described here is in `main.ipynb`; function names, variable names, and configuration details follow the notebook. The hierarchy is a multi-way cluster tree, not a binary search tree: each internal node can have several children, formed by E-means clustering rather than by sorting keys.

### At a glance

- **Index construction:** recursively partition the reference memory bank with E-means and store a centroid and covering radius at each node.
- **Greedy inference:** select one child at each level, evaluate the reached leaf, and use its nearest reference point as the anomaly score.
- **Adaptive B&B inference:** start from the same Greedy result, then optionally evaluate other leaves in best-first order while pruning subtrees whose lower bounds cannot improve the current result.
- **Anomaly score:** the Euclidean distance to the closest reference point among those examined by the search. A higher score indicates a query that is less represented in the reference memory bank.

## Contents

1. [Problem and anomaly score](#1-the-problem-assign-an-anomaly-score-to-a-query)
2. [Index structure](#2-index-structure)
3. [Building the index](#3-building-the-index)
4. [Geometric lower bound](#4-the-geometric-lower-bound)
5. [Greedy search](#5-greedy-search)
6. [Budgeted Branch-and-Bound search](#6-budgeted-branch-and-bound-search)
7. [Computational cost](#7-computational-cost)
8. [Relationship to existing methods](#8-relationship-to-existing-methods)
9. [Experimental results](#9-experimental-results-and-interpretation)
10. [Key findings](#10-key-findings)
11. [Repository structure](#11-repository-structure)
12. [References](#12-references)

---

## 1. The problem: assign an anomaly score to a query

Assume that a reference memory bank contains `N` feature vectors, each with `D` dimensions:

$$
X = \{x_1, x_2, \ldots, x_N\}, \qquad x_i \in \mathbb{R}^{D}.
$$

For a query vector $q$, the conventional Euclidean 1-nearest-neighbour anomaly score is

$$
s(q) = \min_{1 \leq i \leq N} \lVert q - x_i \rVert_2.
$$

The interpretation is direct: a query is considered more anomalous when its nearest reference point is farther away. A low score means that at least one reference point is close to the query; a high score means that no reference point is close.

A direct implementation calculates the distance from the query to every reference vector. Its distance-computation cost is $O(ND)$ per query. The hierarchical index is designed to reduce the number of reference vectors that need to be examined.

### 1.1 Exact and approximate scores

The nearest-neighbour distance is the target quantity, but a search algorithm does not always need to examine the entire memory bank to produce a useful score.

The Greedy method evaluates one selected leaf. Its result is the distance to an actual reference point, so it cannot be smaller than the true nearest-neighbour distance. It is therefore an **upper bound** on the exact nearest-neighbour distance.

Branch-and-Bound (B&B) can inspect additional leaves. Each additional leaf may lower the current best distance. If the algorithm proves that no unexplored region can contain a closer point, it has found the exact nearest-neighbour distance. If a leaf budget is reached first, the returned score remains an upper bound.

This distinction matters:

- **Exact search** guarantees the true nearest-neighbour distance.
- **Budget-limited search** returns the best distance found among the leaves it evaluated.
- **Greedy search** is the special case that evaluates only the first selected leaf.

## 2. Index structure

The memory bank is recursively partitioned using E-means. Each partition becomes a node in a tree-like hierarchy.

- The **root** represents the full memory bank.
- An **internal node** represents a subset that has been divided into smaller clusters. It stores references to its child nodes.
- A **leaf node** represents a subset that is searched directly. It stores the indices of the reference vectors in that subset.

Every node stores two geometric values:

- its centroid $c_u$, which represents the centre of the subset;
- its covering radius $r_u$, which is the greatest distance from that centroid to any reference point below the node.

The defining property is

$$
\lVert x - c_u \rVert_2 \leq r_u
\quad\text{for every reference point }x\text{ below node }u.
$$

In other words, all reference points represented by a node lie inside the closed ball centred at $c_u$ with radius $r_u$. This property is later used to calculate a lower bound on the distance from a query to every point in that node.

![Example hierarchical E-means index](figures/tree.svg)

### 2.1 Data structures

The notebook uses the following `TreeNode` structure:

```python
@dataclass(eq=False)
class TreeNode:
    centroid: np.ndarray        # float32
    radius: float               # covers every point below this node
    n_points: int
    depth: int
    routing_bias: float = 0.0   # stored, currently unused by search
    children: list = field(default_factory=list)
    point_indices: np.ndarray = None
```

A node is a leaf when `len(children) == 0`. A leaf stores `point_indices`; an internal node stores child nodes and has `point_indices=None`.

The `eq=False` setting is intentional. It prevents the dataclass from generating equality checks that compare NumPy arrays element by element. Such comparisons do not produce a single ordinary Boolean value and can cause ambiguous-comparison errors.

The index wrapper is:

```python
@dataclass
class EMeansTreeIndex:
    data: np.ndarray       # float32 memory bank
    root: TreeNode
    build_time: float
```

`data` keeps the reference memory bank, while `root` provides access to the complete hierarchy.

### 2.2 Code map

| Symbol | Notebook cell | Responsibility |
|---|---:|---|
| `fit_e_means` | 1 | Calls `NumpyEmeans` or `NumpyEmeansBalanced`; returns centroids, assignments, and biases. |
| `TreeNode` | 2 | Stores the information associated with one node. |
| `build_e_means_index` | 2 | Validates the input and recursively constructs the hierarchy. |
| `inspect_tree` | 3 | Reports node, leaf, depth, and leaf-size statistics. |
| `node_lower_bound` | 6 | Calculates a node's distance lower bound and centre distance. |
| `select_best_child` | 6 | Selects the next child for Greedy descent. |
| `evaluate_leaf` | 6 | Calculates the minimum squared distance within one leaf. |
| `greedy_query` | 8 | Scores one query using a single root-to-leaf path. |
| `inference_greedy` | 8 | Runs Greedy on a batch of queries and collects statistics. |
| `adaptive_bnb_query` | 10 | Runs one budgeted best-first Branch-and-Bound query. |
| `inference_adaptive_bnb` | 11 | Runs B&B on a batch of queries and collects statistics. |
| `evaluate_architecture` | 12 | Calculates ROC-AUC, PR-AUC, and average precision. |

## 3. Building the index

The hierarchy is built once, before query inference. This is an **offline indexing step**: the same completed index can then be reused to score many queries.

The recursive function `build_node(indices, depth, center=None, bias=0.0)` operates on the subset identified by `indices`.

### 3.1 What happens at each node

For each call, the builder performs the following operations:

1. Select the current subset, `X[indices]`.
2. Choose the node centroid. The root uses the empirical mean of the full memory bank. A child uses the centroid returned by the E-means partition that created it.
3. Calculate the covering radius:

   $$
   r_u = \max_{x_i\text{ below }u} \lVert x_i-c_u\rVert_2.
   $$

4. Create a `TreeNode` containing the centroid, radius, number of points, depth, and routing bias.
5. Check whether the subset should become a leaf. The recursion stops when the subset size is at most `leaf_size`, the depth limit is reached, or a later partitioning check cannot produce a valid split.
6. Otherwise, determine the number of E-means clusters, run E-means on the current subset, and recursively build one child for each non-empty cluster.

The number of clusters is selected by

$$
k = \min\left(\text{branching\_factor},\;\max\left(2,\left\lceil\frac{n}{\text{leaf\_size}}\right\rceil\right)\right),
$$

where $n$ is the number of points in the current subset.

This rule allows smaller subsets to use fewer clusters while preventing the number of children from exceeding `branching_factor`.

### 3.2 How the branching factor changes

With the default `leaf_size = 1024` and a maximum branching factor of 8, the formula gives:

| Current subset size `n` | Number of clusters `k` |
|---:|---:|
| 1,025–2,048 | 2 |
| 2,049–3,072 | 3 |
| 3,073–4,096 | 4 |
| 4,097–5,120 | 5 |
| 5,121–6,144 | 6 |
| 6,145–7,168 | 7 |
| 7,169 or more | 8 |

The branching factor is therefore not fixed at 8 for every node. It is selected from the size of the subset being partitioned.

### 3.3 `leaf_size` is a stopping threshold, not a strict maximum

A common misunderstanding is that `leaf_size = 1024` guarantees that every leaf contains at most 1,024 points. It does not.

The recursion can also stop because it reaches `max_depth` or because a valid partition cannot be produced. In those cases, a leaf may contain more than `leaf_size` points.

For the documented regular E-means build, the measured structure was:

| Statistic | Measured value |
|---|---:|
| Total nodes | 646 |
| Leaves | 460 |
| Maximum depth | 4 |
| Smallest leaf | 57 points |
| Mean leaf size | 733.7 points |
| Largest leaf | 1,813 points |

The accurate description is that `leaf_size` is a target stopping threshold. It is not a hard upper bound on leaf population.

### 3.4 E-means configuration and reproducibility

The wrapper `fit_e_means(subset, k, balanced, seed + node_id)` selects one of two implementations:

- When `balanced=False`, the notebook uses `NumpyEmeans(..., nepochs=5, seed=...)`.
- When `balanced=True`, it uses `NumpyEmeansBalanced(..., nepochs=25, seed=...)`.

The seed for a node is `seed + node_id`. Since `node_id` is assigned by a pre-order traversal, each node receives a distinct seed. With the same input and configuration, this makes the construction reproducible.

The E-means wrapper also returns `biases`. These are stored in each child's `routing_bias`. In the current implementation, however, `node_lower_bound` and `select_best_child` do not read this field. The bias is stored for possible future use; it does not currently influence query routing.

![Offline index construction flow](figures/pipeline.svg)

## 4. The geometric lower bound

The central idea behind Branch-and-Bound is to determine whether an entire subtree can be ignored without examining its individual reference points.

Consider a query $q$ and a node $u$, whose centroid and covering radius are $c_u$ and $r_u$. The distance from the query to the node centroid is

$$
\delta(q,u)=\lVert q-c_u\rVert_2.
$$

Since every reference point below the node is no farther than $r_u$ from its centroid, the triangle inequality gives

$$
\begin{aligned}
\lVert q-x\rVert_2
&\geq \lVert q-c_u\rVert_2-\lVert x-c_u\rVert_2\\
&\geq \lVert q-c_u\rVert_2-r_u.
\end{aligned}
$$

Distances cannot be negative, so the geometric lower bound is

$$
\ell(q,u)=\max\left(0,\lVert q-c_u\rVert_2-r_u\right).
$$

The implementation subtracts a small numerical margin:

$$
\ell(q,u)=\max\left(0,\lVert q-c_u\rVert_2-r_u-\epsilon\right),
$$

where

$$
\epsilon=10^{-6}\cdot\max\left(1,\lVert q-c_u\rVert_2,r_u\right).
$$

Subtracting this margin makes the bound slightly smaller. It is therefore conservative: it does not make the lower bound larger than the mathematical bound and does not invalidate the pruning guarantee.

### 4.1 When can a node be pruned?

Let the best squared distance found so far be

$$
D^*=d^{*2}.
$$

This value is called the **incumbent**. It is the best result currently available from the leaves already evaluated.

The lower bound $\ell(q,u)$ is a minimum possible distance to any point below node $u$. If

$$
\ell(q,u)^2\geq D^*,
$$

then no point in that node can produce a distance smaller than the incumbent. The entire subtree can be discarded without evaluating its leaves.

This is the pruning rule used by the implementation.

`node_lower_bound` returns two values:

- `lower_bound`: the admissible bound $\ell(q,u)$, used for pruning and heap ordering;
- `center_distance`: the distance $\lVert q-c_u\rVert_2$, used only as a tie-breaker when two nodes have the same lower bound.

![Geometric lower bound and pruning](figures/search.svg)

## 5. Greedy search

Greedy search makes one child-selection decision at each internal node. Starting at the root, it selects the child with the smallest pair

$$
\left(\ell(q,u),\;\lVert q-c_u\rVert_2\right),
$$

ordered lexicographically.

The first value is the lower bound. If two children have the same lower bound, the second value—the distance to the child centroid—breaks the tie. This tie-breaking rule is part of the implementation and is also used by B&B's initial descent.

The procedure continues until it reaches a leaf. It then calculates the distance from the query to every reference point in that leaf and returns the smallest one.

In simplified form:

```python
def greedy_query(index, query):
    node = index.root
    nodes_visited = 1

    while not node.is_leaf:
        _, _, node = select_best_child(query, node.children)
        nodes_visited += 1

    best_squared_distance, _ = evaluate_leaf(
        index.data,
        node.point_indices,
        query,
    )

    return (
        float(np.sqrt(best_squared_distance)),
        nodes_visited,
        len(node.point_indices),
    )
```

`evaluate_leaf` uses squared Euclidean distances and returns the minimum squared value. The square root is taken only when the final score is returned.

### 5.1 Why Greedy is inexpensive

Greedy does not visit every leaf. It visits one path from the root to a leaf and evaluates the points stored in that leaf. Its candidate count is therefore the size of the selected leaf, rather than the size of the full memory bank.

The trade-off is that the selected leaf might not contain the globally nearest reference point. Greedy is consequently an approximate nearest-neighbour search, even though the score it returns is an exact distance to the closest point **within its selected leaf**.

## 6. Budgeted Branch-and-Bound search

Greedy provides an initial candidate quickly. Branch-and-Bound uses that result as the incumbent and then considers other regions of the hierarchy.

The implementation is a **best-first Branch-and-Bound search**. It uses a min-heap to process the unexplored node with the smallest lower bound first. It also supports a leaf budget, which limits how many leaves may be evaluated for one query.

The function is

```python
adaptive_bnb_query(index, query, max_expanded_leaves=None)
```

Here, `max_expanded_leaves` is the maximum number of evaluated leaves, including the initial Greedy leaf. Despite the parameter name, the budget counts evaluated leaves—not internal nodes.

- `max_expanded_leaves=1` evaluates only the Greedy leaf and reproduces the Greedy score.
- An integer `B > 1` permits additional leaves to be evaluated.
- `max_expanded_leaves=None` removes the leaf budget. Search continues until the lower bounds prove that no unexplored node can improve the incumbent, giving an exact nearest-neighbour result.

### 6.1 Step 1: initialise with the Greedy path

The algorithm first performs the same descent as `greedy_query`.

At each internal node it:

1. Calculates the lower bound and centre distance for every child.
2. Selects the child with the smallest `(lower_bound, center_distance)` pair.
3. Records all other children as unexplored sibling subtrees.

The selected path is not added to the frontier. It has already been visited and will not be expanded again.

Using the same child-selection and tie-breaking rule is important: it guarantees that B&B with a leaf budget of 1 begins with exactly the same leaf as Greedy.

### 6.2 Step 2: evaluate the initial leaf

The algorithm evaluates every reference point in the Greedy leaf and obtains the initial best squared distance:

$$
D^*_0=\min_{x_i\text{ in Greedy leaf}}\lVert q-x_i\rVert_2^2.
$$

It stores this value as `best_squared_distance`. Its square root is recorded as `initial_best_distance`.

The initial state is:

| Variable | Initial value | Meaning |
|---|---:|---|
| `best_squared_distance` | Minimum squared distance in the Greedy leaf | Current incumbent $D^*$ |
| `leaves_evaluated` | 1 | The Greedy leaf counts toward the budget |
| `candidates_evaluated` | Size of the Greedy leaf | Number of reference points whose distances were calculated |
| `sibling_entries` | Non-selected children along the Greedy path | Unexplored subtrees to consider |
| `subtrees_pruned` | 0 | Count of child subtrees rejected by the bound |
| `subtrees_expanded` | 0 | Count of internal nodes expanded during B&B |
| `budget_exhausted` | `False` | Changes to `True` only when the leaf budget stops the search |

### 6.3 Step 3: initialise the priority queue

Each recorded sibling is checked against the initial incumbent.

- If $\ell(q,u)^2 < D^*$, the node may contain a better reference point. It is inserted into the min-heap.
- Otherwise, the node is pruned immediately.

Each heap entry contains

```text
(lower_bound, center_distance, tie, node)
```

The heap uses `lower_bound` as the primary priority. `center_distance` resolves equal lower bounds. `tie`, generated by `itertools.count()`, ensures that the heap never needs to compare two `TreeNode` objects directly.

### 6.4 Step 4: process the most promising unexplored node

While the heap is not empty, the algorithm removes the entry with the smallest lower bound.

There are three important cases.

**Case A — the lower bound proves that the search is complete.**

If the smallest remaining lower bound satisfies

$$
\ell(q,u)^2\geq D^*,
$$

then every other heap entry has an equal or larger lower bound. None can improve the incumbent. The search is exact, so the frontier is cleared and the query finishes.

**Case B — the leaf budget has been reached.**

If the budget is set and `leaves_evaluated` is already equal to `B`, the algorithm stops before processing the popped node. That node is placed back into the heap so that `frontier_remaining` includes it.

The result is valid as an upper bound, but the search has not proved that it is the exact nearest-neighbour distance.

**Case C — the node can still improve the incumbent.**

The algorithm processes the node:

- If it is a leaf, the algorithm calculates distances to all points in that leaf, updates the candidate count, and updates the incumbent if a smaller distance is found.
- If it is an internal node, the algorithm calculates the lower bound for each child. Children that can still improve the incumbent are added to the heap; the others are pruned.

The process repeats until the frontier is empty, the lower bound proves that the remaining nodes cannot improve the incumbent, or the leaf budget is reached.

### 6.5 Pseudocode

The following pseudocode follows the implementation's control flow. `D` denotes `best_squared_distance`.

```text
adaptive_bnb_query(index, q, B):
    # B = None means exact search.
    # B counts evaluated leaves, including the initial Greedy leaf.

    node = root
    nodes_visited = 1
    sibling_entries = []

    # Follow the same path and tie-break rule as Greedy.
    while node is not a leaf:
        score every child by (lower_bound, center_distance)
        chosen_child = lexicographically smallest child
        add every non-chosen child to sibling_entries
        node = chosen_child
        nodes_visited += 1

    # The initial incumbent comes from the Greedy leaf.
    D = minimum squared distance in node
    initial_best_distance = sqrt(D)
    candidates_evaluated = number of points in node
    leaves_evaluated = 1

    frontier = empty min-heap
    for each sibling in sibling_entries:
        if lower_bound(sibling)^2 < D:
            push sibling into frontier
        else:
            subtrees_pruned += 1

    budget_exhausted = False

    while frontier is not empty:
        pop node with the smallest (lower_bound, center_distance)

        if lower_bound(node)^2 >= D:
            clear frontier
            break  # exact completion

        if B is not None and leaves_evaluated >= B:
            budget_exhausted = True
            push node back into frontier
            break

        nodes_visited += 1

        if node is a leaf:
            evaluate every point in the leaf
            candidates_evaluated += leaf size
            leaves_evaluated += 1
            D = min(D, minimum squared distance in the leaf)
        else:
            subtrees_expanded += 1
            for each child of node:
                if lower_bound(child)^2 < D:
                    push child into frontier
                else:
                    subtrees_pruned += 1

    return sqrt(D), search_complete=(not budget_exhausted)
```

### 6.6 How the search terminates

The order of the two checks inside the loop is important: the lower-bound check occurs before the budget check.

| Exit condition | Meaning | `budget_exhausted` | `search_complete` |
|---|---|---:|---:|
| Frontier becomes empty | There are no unexplored nodes left | `False` | `True` |
| Smallest lower bound is at least the incumbent | Every remaining node is unable to improve the result | `False` | `True` |
| Leaf budget is reached while a promising node remains | Search stopped before proving exactness | `True` | `False` |

Because the lower-bound check comes first, a query can still finish exactly when the budget has just been reached, provided the remaining frontier cannot improve the incumbent.

The initial Greedy leaf counts as the first evaluated leaf. Therefore, `B=1` returns the Greedy score without evaluating another leaf.

### 6.7 Returned statistics

`adaptive_bnb_query` and `inference_adaptive_bnb` report more than the anomaly score. These statistics help explain how much work the search performed.

| Field | Meaning |
|---|---|
| `anomaly_score` | Final score, $\sqrt{D^*}$ |
| `search_complete` | `True` when the algorithm proves exactness |
| `budget_exhausted` | `True` when the leaf budget stops the search |
| `nodes_visited` | Root, Greedy path, and processed frontier nodes |
| `leaves_evaluated` | Number of leaves whose points were evaluated, including the Greedy leaf |
| `candidates_evaluated` | Number of reference points whose distances were calculated; the most direct measure of distance-computation work |
| `initial_best_distance` | Greedy score before additional B&B exploration |
| `subtrees_pruned` | Number of child subtrees rejected during queue initialisation or node expansion |
| `subtrees_expanded` | Number of internal frontier nodes expanded |
| `frontier_remaining` | Number of heap entries remaining when the query ends |

`subtrees_pruned` does not include every node discarded at exact termination. When the smallest heap bound proves that all remaining entries are unable to improve the incumbent, the implementation clears the frontier; those cleared entries are not added to this counter. Interpret this statistic as the number of per-child bound rejections recorded during initialisation and expansion, not as the total number of nodes eliminated by all termination mechanisms.

![Adaptive B&B query flow](figures/flowchart.svg)

## 7. Computational cost

Let:

- $N$ be the number of reference vectors;
- $D$ be the feature dimension;
- $b$ be the maximum branching factor;
- $H$ be the maximum tree depth;
- $F$ be the number of entries in the search frontier;
- $C$ be the number of reference vectors actually evaluated in the leaves.

The main costs are:

| Operation | Approximate cost |
|---|---|
| Build the hierarchy | Depends on the recursive E-means calls; each level clusters subsets of the reference data. A rough upper-bound-style summary is $O(NDkeH)$, where $k$ is the cluster count and $e$ is the number of E-means epochs. |
| Greedy query | $O(DbH + DC)$, where $C$ is the size of the selected leaf. |
| B&B query | $O(DbH + F\log F + DC)$, including heap operations and distance calculations for evaluated candidates. |
| Store the index | $O(ND)$ for the reference data, plus node and index metadata. |

The actual query cost is most directly reflected by `candidates_evaluated`, because each candidate requires a distance calculation over `D` dimensions. `nodes_visited`, `subtrees_expanded`, and `subtrees_pruned` are useful diagnostics, but they do not all represent equal amounts of computation.

### 7.1 Budget-limited search

A query is **budget-limited** when it reaches `B` evaluated leaves while the frontier still contains a node whose lower bound could improve the incumbent.

In this case, the algorithm stops because of the budget—not because pruning has proven that the remaining search is unnecessary. Increasing `B` generally increases the number of evaluated leaves and candidates until the search can terminate by its lower bounds.

### 7.2 Bound-terminated search

A query is **bound-terminated** when the smallest lower bound in the frontier is at least the incumbent. At that point, every unexplored node is known to be unable to improve the current result. The query can stop with an exact nearest-neighbour distance, even if the frontier was not empty before the bound check.

This explains why a low exact-completion ratio does not, by itself, prove that no pruning is taking place. A query may prune several subtrees and still reach its leaf budget with other promising subtrees left in the frontier.

## 8. Relationship to existing methods

The implementation combines a hierarchy, a geometric lower bound, and a best-first search policy. These parts have connections to existing methods, but the algorithm should be described by what it actually does.

| Related method | Shared idea | Difference in this implementation |
|---|---|---|
| Ball tree | Uses a covering region to bound distances to points in a subtree | The regions are formed around E-means clusters, rather than through a conventional ball-tree construction procedure. |
| Branch-and-Bound | Maintains an incumbent and discards regions that cannot improve it | The lower bound is derived from each node's centroid and covering radius. |
| Alpha–beta pruning | Uses bounds to stop exploring branches that cannot affect the optimum | Alpha–beta is designed for minimax search with an $\alpha/\beta$ window. This implementation is a nearest-neighbour Branch-and-Bound search with a geometric lower bound. |
| Beam search | Prioritises promising alternatives while limiting search effort | This implementation uses a min-heap and a global limit on evaluated leaves. It does not retain a fixed-width beam at each depth. |
| Tree-based search | Narrows the search through a hierarchy | This is a multi-way hierarchy created by clustering, not a binary search tree over ordered keys. |

The roles are distinct:

1. **E-means clustering** creates the hierarchy and defines the subsets represented by each node.
2. **The covering radius** makes it possible to calculate a lower bound for each subset.
3. **Greedy descent** finds an initial candidate quickly.
4. **Best-first Branch-and-Bound** explores other subsets in order of their lower bounds and prunes those that cannot improve the incumbent.
5. **The leaf budget** limits the number of subsets that are searched directly.

## 9. Experimental results and interpretation

This section records the measured results supplied for the current implementation. These measurements are separate from the algorithm definition: they describe one memory bank, one feature representation, and one evaluation dataset.

### 9.1 Full-scale Greedy result

The full evaluation used:

| Item | Value |
|---|---:|
| Number of queries | 900,000 |
| Memory-bank size | 337,500 reference vectors |
| Feature dimension | 32 |
| Greedy inference time | 163.26 seconds |
| Mean candidates evaluated per query | 778.62 |
| ROC-AUC | 0.84417 |
| PR-AUC | 0.56651 |
| Average Precision | 0.56653 |

The mean number of candidates evaluated is approximately 0.231% of the memory-bank size. This corresponds to approximately 99.769% fewer candidate distance evaluations than examining all 337,500 reference vectors for every query.

### 9.2 Full-scale Greedy and B&B comparison

The following configurations were evaluated on the same 900,000 queries:

| Method | Runtime (s) | Mean leaves/query | Mean candidates/query | ROC-AUC | PR-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 163.26 | 1.00 | 778.62 | **0.84417** | **0.56651** | **0.56653** |
| B&B, `B=1` | 171.70 | 1.00 | 778.62 | 0.84417 | 0.56651 | 0.56653 |
| B&B, `B=2` | 253.48 | 2.00 | 1,550.09 | 0.84361 | 0.56421 | 0.56422 |
| B&B, `B=4` | 403.06 | 4.00 | 3,111.71 | 0.84234 | 0.56166 | 0.56168 |
| B&B, `B=8` | 713.67 | 8.00 | 6,229.74 | 0.84196 | 0.55614 | 0.55615 |

The `B=1` result matches Greedy because both methods use the same initial path and tie-breaking rule. B&B incurs some additional queue and bound-calculation overhead, so its runtime is slightly higher even though it evaluates the same leaf.

For this anomaly score and this evaluation set, increasing the B&B leaf budget increased computational work but did not improve ROC-AUC, PR-AUC, or AP. The ranking metrics decreased as more leaves were evaluated.

This result is not contradictory. B&B is trying to find a smaller nearest-neighbour distance. An anomaly detector, however, is evaluated on how well its scores rank anomalous samples above normal samples. A more exact nearest-neighbour distance is not guaranteed to produce a better anomaly ranking. Additional search can lower scores by different amounts for normal and anomalous queries, changing their relative ordering.

The measured results therefore support Greedy as the strongest operating point among the tested configurations. They do not prove that Greedy will be best for every dataset, feature representation, or anomaly-scoring function.

### 9.3 B&B pruning and completion statistics

The full-scale B&B runs also recorded pruning and search-completion statistics:

| Metric | `B=1` | `B=2` | `B=4` | `B=8` |
|---|---:|---:|---:|---:|
| Subtrees pruned | 4,234,141 | 4,248,178 | 4,324,914 | 4,768,267 |
| Subtrees expanded | 0 | 500,323 | 1,565,712 | 3,640,683 |
| Queries with at least one recorded prune | 899,974 | 899,977 | 899,993 | 900,000 |
| Completed exact searches | 0 | 0 | 25 | 3,168 |
| Exact-search ratio | 0% | 0% | 0.0028% | 0.352% |
| Mean frontier remaining | 15.21 | 15.68 | 16.72 | 18.87 |

These statistics show that pruning is active: almost every query records at least one rejected subtree. However, most queries still reach their leaf budget while potentially useful nodes remain in the frontier. In other words, the search prunes some regions but does not usually prove exactness within these small budgets.

The `exact_search_ratio` is the fraction of queries for which B&B completed with an exactness guarantee. It is not a measure of how many subtrees were pruned. A query may prune several subtrees and still be budget-limited.

### 9.4 A note about the exhaustive baseline implementation

The original `main.py` baseline used the expression

```python
distances = np.linalg.norm(memory_bank - query, axis=0)
```

For a memory bank with shape `(N, D)`, `axis=0` calculates one aggregate norm per feature dimension. It produces `D` values, not one distance for each of the `N` reference vectors. Taking the minimum of those values is therefore **not conventional exhaustive Euclidean 1-nearest-neighbour search**.

For conventional 1-NN with an `(N, D)` memory bank, the per-reference distances are calculated along `axis=1`:

```python
distances = np.linalg.norm(memory_bank - query, axis=1)
min_distance = np.min(distances)
```

Consequently, the earlier full-scale comparison against the original `axis=0` implementation should be described as a comparison against the **original `main.py` baseline**, not as evidence of superiority over standard exhaustive k-NN.

A corrected `axis=1` implementation was also tested on a 1,000-query sample. Its reported metrics were ROC-AUC 0.69637, PR-AUC 0.21716, and AP 0.22303, with an inference time of 35.954 seconds. These sample metrics must not be compared directly with the 900,000-query Greedy metrics. A fair comparison requires both methods to be evaluated on the same query indices and labels.

## 10. Key findings

The experiments support three separate conclusions.

**First, the hierarchical index reduces the number of reference vectors that Greedy needs to examine.** On the 900,000-query evaluation, Greedy examined an average of approximately 779 candidates per query from a memory bank of 337,500 vectors.

**Second, the current B&B refinement does not improve the measured anomaly ranking.** Higher leaf budgets increase the number of evaluated candidates and runtime, while ROC-AUC, PR-AUC, and AP decrease in the reported full-scale experiment.

**Third, the quality of the anomaly score and the accuracy of nearest-neighbour retrieval are different objectives.** Greedy may retain useful information about the selected local partition. Searching more partitions can find closer reference points but can also change the score ordering in a way that is less useful for anomaly detection.

For the current configuration and evaluation, Greedy is therefore the preferred operating point. B&B remains useful as a refinement and diagnostic experiment, particularly for studying the relationship between geometric bounds, search effort, and anomaly-score ranking.

## 11. Repository structure

| Path | Responsibility |
|---|---|
| `main.ipynb` | E-means index construction, search utilities, Greedy and B&B inference, and metric evaluation. |
| `main.py` | Original exhaustive baseline and evaluation helpers. |
| `docs/algorithm.md` | Detailed algorithm walkthrough, pseudocode, and design notes. |
| `figures/tree.svg` | Example hierarchical index structure. |
| `figures/pipeline.svg` | Offline index-construction flow. |
| `figures/flowchart.svg` | Query-time control flow. |
| `figures/search.svg` | Geometric lower bound and pruning illustration. |
| `figures/inspirations.svg` | Comparison with related search ideas. |
| `figures/emeans_overview.mp4` | Short animated overview of the algorithm. |
| `scripts/animate_emeans.py` | Manim script used to render `figures/emeans_overview.mp4`. |

## 12. References

1. J. L. Bentley. “Multidimensional binary search trees used for associative searching.” *Communications of the ACM*, 18(9):509–517, 1975.
2. D. E. Knuth and R. W. Moore. “An analysis of alpha-beta pruning.” *Artificial Intelligence*, 6(4):293–326, 1975.
3. B. T. Lowerre. *The Harpy Speech Recognition System*. PhD thesis, Carnegie Mellon University, 1976.
4. A. H. Land and A. G. Doig. “An automatic method of solving discrete programming problems.” *Econometrica*, 28(3):497–520, 1960.
5. S. M. Omohundro. *Five balltree construction algorithms*. Technical report, International Computer Science Institute, 1989.
6. J. Johnson, M. Douze, and H. Jégou. “Billion-scale similarity search with GPUs.” *IEEE Transactions on Big Data*, 7(3):535–547, 2021.
7. FAISS contributors. `faiss.contrib.e_means` (E-means and balanced E-means implementations).
