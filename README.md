# HIerarchical E-means Index for Fast 1-NN Anomaly Scoring

How do you find the nearest neighbour among **337,500 vectors** for **900,000 queries** without waiting like a night owl? This note walks through the idea, the math, and the code behind the hierarchical E-means index in `main.ipynb`.

![E-means Tree and Ball-Bound Pruning](figures/emeans_demo.gif)

---

## 1. The Problem: Brute Force Does Not Scale

Suppose we have a reference memory bank of normal embeddings

$$
X = \{x_i\}_{i=1}^{N}, \qquad x_i \in \mathbb{R}^{D}.
$$

When a new query $q \in \mathbb{R}^{D}$ arrives, Deep k-NN scores how anomalous it is by measuring the Euclidean distance to its closest normal neighbour:

$$
s(q) = \min_{1 \le i \le N} \lVert q - x_i \rVert_2 .
$$

The intuition is simple: if $q$ sits close to at least one normal embedding, $s(q)$ is small (normal); if $q$ sits far from every reference point, $s(q)$ is large (anomalous).

The brute-force baseline in `main.py` computes $\lVert q - x_i \rVert_2$ against every vector in $X$, costing $O(ND)$ per query. On the AgriFood dataset ($N = 337{,}500$, $D = 32$, and $Q = 900{,}000$ test queries), that requires

$$
Q \times N = 900{,}000 \times 337{,}500 = 3.0375 \times 10^{11} \text{ distance evaluations}.
$$

On my computer, brute-force inference took **28,853.1 s (~8 hours)**. To make inference practical without giving up geometric guarantees, we need a way to skip whole regions of $X$ that provably cannot contain the nearest neighbour.

---

## 2. The Core Idea: Let's Look at How Search Algorithms Work

Let's look at how **Best-First Search** (the core mechanism behind `A*` and Dijkstra) finds the best option without checking everything. Instead of inspecting every candidate one by one, it scores unexplored regions with an optimistic estimate, stores them in a priority queue, and always expands the most promising region next. The moment a real solution is found, any remaining region whose optimistic estimate is already worse than that solution cannot possibly win—so it is skipped without ever looking inside.

We can use that exact same exploration strategy for nearest-neighbour search. First, we group the 337,500 reference points into nested clusters—a multi-way **concept tree**—where each cluster $u$ is summarized by a center $c_u$ and a covering radius $r_u$ enclosing every point inside it. Querying $q$ then puts three pieces together:

1. **Hierarchical routing (from BSTs / Ball Trees):** Instead of scanning a flat list of 337,500 points, each tree level narrows the search across at most 8 cluster summaries.
2. **Best-First exploration (from `A*` / Dijkstra):** Using an admissible lower bound $\ell(q, u)$ on how close any point inside $u$ could possibly be to $q$, a min-heap always explores the most promising cluster next.
3. **Pruning & budget (from Alpha–Beta / Branch-and-Bound):** Once a leaf gives us a real candidate distance $d^*$ (with squared incumbent $D^* = (d^*)^2$), any cluster with $\ell(q, u)^2 \ge D^*$ can never beat what we already have, so we prune its entire subtree. And if we want strict runtime control, a leaf budget $B$ caps how many leaves we evaluate.

![Design inspirations](figures/inspirations.svg)

---

## 3. Building the Concept Tree with E-means

To make those ideas concrete, we build an `EMeansTreeIndex` offline once from $X$. Every node $u$ represents a subset $S_u \subseteq X$ and stores two geometric summaries:

- **Centroid** $c_u \in \mathbb{R}^{D}$: the representative centre of $S_u$ (the empirical mean at the root, or the cluster centroid returned by E-means for every child).
- **Covering radius** $r_u \in \mathbb{R}_{\ge 0}$: the distance from $c_u$ to the farthest point in $S_u$,

$$
r_u = \max_{x \in S_u} \lVert x - c_u \rVert_2 .
$$

By definition, every point in $u$'s subtree lies inside the closed ball $B(c_u, r_u)$:

$$
\lVert x - c_u \rVert_2 \le r_u \qquad \forall x \in S_u .
$$

![Sample concept tree](figures/tree.svg)

### Partitioning with E-means and Adaptive $k$

At each internal node, we split $S_u$ into $k$ compact child clusters using **E-means** (`faiss.contrib.e_means.NumpyEmeans`, 5 epochs, deterministic seed `seed + node_id`), an algorithm optimized directly from k-means.

Rather than forcing every node to split into a fixed number of children, `build_node` adapts $k$ to the current subset size $n = |S_u|$:

$$
k = \min\!\left(b_{\max},\; \max\!\left(2,\; \left\lceil \frac{n}{L_{\text{thresh}}} \right\rceil\right)\right),
$$

with defaults `branching_factor` $b_{\max} = 8$ and `leaf_size` $L_{\text{thresh}} = 1024$. At the root ($n = 337{,}500$), $\lceil 337{,}500 / 1024 \rceil = 330$, so the tree starts at $k = 8$. Deeper down, once a subset shrinks below $7{,}169$ points, $k$ automatically scales down (`7`, `6`, ..., down to `2`) so leaves stay balanced around $L_{\text{thresh}}$.

### When Does Recursion Stop?

A node becomes a **leaf** (storing `point_indices` instead of `children`) as soon as any of these four conditions holds:

1. $|S_u| \le L_{\text{thresh}}$ (`leaf_size = 1024`),
2. $\text{depth} \ge \text{max\_depth}$ (`max_depth = 4`),
3. $k \ge |S_u|$ (cannot split into more clusters than points), or
4. E-means collapses the subset into fewer than 2 non-empty clusters.

> **Why `leaf_size = 1024`?** This is a heuristic balance between routing overhead and linear scan cost:
> - **Too small**: creates too many tiny leaves and extra tree depth, making clustering and heap routing dominate runtime.
> - **Too large**: each leaf holds too many points to scan linearly, losing the speedup from clustering.
> - **Stop threshold, not a hard cap**: because `max_depth = 4` can stop recursion before a cluster shrinks to `1,024`, a leaf can occasionally exceed `1,024` points (measured max: `1,813`).

On the AgriFood memory bank ($N = 337{,}500, D = 32$), the whole tree builds in **12.099 s** with **646 nodes**, **460 leaves**, max depth **4**, and leaf sizes between **57** and **1,813** (mean **733.7**).

![Build flow](figures/pipeline.svg)

---

## 4. The Geometric Lower Bound (Why Pruning Is Safe)

Before we search, we need a fast test that answers: *"What is the absolute closest any point inside node $u$ could possibly be to query $q$?"*

Since every point $x \in S_u$ satisfies $\lVert x - c_u \rVert_2 \le r_u$, the reverse triangle inequality gives:

$$
\lVert q - x \rVert_2 \;\ge\; \lVert q - c_u \rVert_2 - \lVert x - c_u \rVert_2 \;\ge\; \lVert q - c_u \rVert_2 - r_u .
$$

To protect against `float32`/`float64` rounding error, `node_lower_bound` subtracts a tiny conservative margin $\epsilon$:

$$
\ell(q, u) = \max\!\left(0,\; \lVert q - c_u \rVert_2 - r_u - \epsilon\right), \qquad \epsilon = 10^{-6} \cdot \max\!\left(1,\; \lVert q - c_u \rVert_2,\; r_u\right).
$$

Because subtracting $\epsilon \ge 0$ only relaxes the bound, $\ell(q, u)$ is guaranteed never to overestimate $\min_{x \in S_u} \lVert q - x \rVert_2$.

### The Pruning Rule

Suppose we have already found a real reference point at squared distance $D^* = (d^*)^2$. Any subtree $u$ satisfying

$$
\ell(q, u)^2 \;\ge\; D^*
$$

cannot contain a strictly closer point, so we discard the entire subtree immediately. Comparing squared values inside the loop avoids repeated square roots; `sqrt(D*)` is computed only when returning the final score.

![Ball bound and best-first pruning](figures/search.svg)

---

## 5. Searching the Tree: Greedy First, Then Best-First B&B

The benchmark uses two search paths. Greedy inference routes queries in batches and evaluates each destination leaf as a group. Adaptive B&B remains a single-query best-first search that revisits promising siblings when its leaf budget $B$ allows.

1. **Batched Greedy (`inference_greedy`):** `_best_child_batch` evaluates child bounds for a query chunk at once, preserving the scalar rule $(\ell(q, u), \lVert q - c_u \rVert_2)$ and its center-distance tie-break. `_route_to_leaves` buckets queries by destination leaf; each leaf's contiguous `leaf_points` is then scored for the bucket with centroid-shifted float64 matrix multiplication. This returns the same greedy leaf decisions without a Python descent loop per query.
2. **Adaptive Best-First B&B (`adaptive_bnb_query`):** This path retains the scalar greedy initialization using `select_best_child` and `evaluate_leaf`. Siblings with $\ell^2 < D^*$ are pushed into a min-heap `frontier` ordered by $(\ell, \lVert q - c_u \rVert_2)$. In each iteration, we extract the best entry:
   - **Exact bound cutoff:** If $\ell^2 \ge D^*$, heap order proves every remaining node in `frontier` also fails the bound. We clear `frontier` and stop (`search_complete = True`).
   - **Budget cutoff:** If `leaves_evaluated >= B`, we push the entry back and stop (`budget_exhausted = True`).
   - **Process node:** If it is a leaf, we scan its points, update $D^*$, and increment `leaves_evaluated`. If it is an internal cluster, we expand its children and push those passing $\ell_{\text{child}}^2 < D^*$ onto `frontier`. (Notice that a cluster can have a mix of leaf children and sub-cluster children—the `is_leaf` check handles both seamlessly.)

```text
Algorithm: AdaptiveBestFirstSearch(root, data, q, B)
Input:  tree root, memory bank data, query q, leaf budget B (or ∞ for exact)
Output: anomaly score √best_dist_sq

1.  // Phase 1: Greedy descent for an initial incumbent
    node ← root
    skipped ← empty list
    while node is not a leaf:
        best_child ← child of node minimizing (LowerBound(q, child), ‖q − child.centroid‖₂)
        for each child ∈ node.children with child ≠ best_child:
            append (LowerBound(q, child), ‖q − child.centroid‖₂, child) to skipped
        node ← best_child

    best_dist_sq ← min_{i ∈ node.point_indices} ‖q − data[i]‖₂²
    leaves_evaluated ← 1

2.  // Phase 2: Seed min-heap frontier with surviving siblings
    frontier ← empty min-heap
    for each (lb, center_dist, child) ∈ skipped:
        if lb² < best_dist_sq:
            Push(frontier, (lb, center_dist, child))

3.  // Phase 3: Best-first Branch-and-Bound
    while frontier is not empty:
        (lb, center_dist, node) ← ExtractMin(frontier)

        if lb² ≥ best_dist_sq:            // All remaining entries cannot improve best_dist_sq
            clear frontier
            break                          // Exact optimum proven

        if leaves_evaluated ≥ B:           // Leaf budget reached
            Push(frontier, (lb, center_dist, node))
            break

        if node is a leaf:
            leaf_dist_sq ← min_{i ∈ node.point_indices} ‖q − data[i]‖₂²
            best_dist_sq ← min(best_dist_sq, leaf_dist_sq)
            leaves_evaluated ← leaves_evaluated + 1
        else:
            for each child ∈ node.children:
                child_lb ← LowerBound(q, child)
                if child_lb² < best_dist_sq:
                    Push(frontier, (child_lb, ‖q − child.centroid‖₂, child))

    return √best_dist_sq
```

*(In `main.ipynb`, the heap tuple also includes a monotonic tie-breaker `next(counter)` solely so Python never compares `TreeNode` objects directly.)*

### Three Ways a Query Terminates

| Exit | Condition | `budget_exhausted` | `search_complete` | `frontier_remaining` |
|---|---|---|---|---|
| **Frontier empty** | `frontier` is empty at loop top | `False` | `True` | `0` |
| **Bound cutoff** | Popped $\ell^2 \ge D^*$ | `False` | `True` | `0` (cleared) |
| **Budget reached** | `leaves_evaluated >= B` before processing | `True` | `False` | Includes pushed-back node |

Because the bound check runs **before** the budget check, a query proven exact right at its $B$-th leaf correctly reports `search_complete = True`. Since the greedy leaf counts as leaf `1`, `B = 1` evaluates the same selected leaf as Greedy. The batched DGEMM and scalar scan can differ only by floating-point rounding; their detection metrics match.

![Query control flow](figures/flowchart.svg)

---

## 6. Complexity & Benchmark Results

Let $b \le 8$ be the branching factor, $H \le 4$ the tree depth, $e = 5$ the E-means epochs, $F$ the frontier size, and $C$ the total reference points evaluated in leaves.

| Stage | Time / Distance Cost |
|---|---|
| **Index Build** | $O(N D \cdot k \cdot e \cdot H)$ |
| **Greedy Query ($B = 1$)** | $O(D \cdot b \cdot H + D \cdot L)$ per query, evaluated in batches |
| **Adaptive B&B Query** | $O(D \cdot b \cdot H + F \log F + D \cdot C)$ |

Per-query runtime is dominated by $C$ (`candidates_evaluated`), which behaves differently across two regimes:
- **Budget-bound (small $B$):** Search hits the leaf budget $B$ before the bound can terminate the loop, so $C \approx B \times \text{mean leaf size}$.
- **Bound-bound (large $B$ or exact):** $D^*$ tightens enough that $\ell^2 \ge D^*$ terminates the search early. On a 100-query exact-search check, exact B&B evaluated **94.0 leaves** (**71,845 candidates**) out of **460 leaves** (~80% leaf pruning) while matching brute-force distances to $1.6 \times 10^{-10}$.

### Full Test Set Benchmark ($Q = 900{,}000$ Queries)

Measured from `benchmark_results/full_test/model_metrics.csv`:

| Model | ROC-AUC | PR-AUC | Elapsed (s) | Avg Candidates | Speedup vs Deep k-NN | Candidate Reduction |
|---|---|---|---|---|---|---|
| Deep k-NN baseline | `0.7186` | `0.2382` | `28,853.1` | `337,500.0` | `1.0×` | `0.0%` |
| **E-means Greedy (`B=1`)** | **`0.8442`** | **`0.5665`** | **`6.36`** | **`778.6`** | **`4,537.4×`** | **`99.77%`** |
| Adaptive B&B (`B=1`) | `0.8442` | `0.5665` | `171.7` | `778.6` | `168.0×` | `99.77%` |
| Adaptive B&B (`B=2`) | `0.8436` | `0.5642` | `253.5` | `1,550.1` | `113.8×` | `99.54%` |
| Adaptive B&B (`B=4`) | `0.8423` | `0.5617` | `403.1` | `3,111.7` | `71.6×` | `99.08%` |
| Adaptive B&B (`B=8`) | `0.8420` | `0.5561` | `713.7` | `6,229.7` | `40.4×` | `98.15%` |

**Key takeaway:** On this 1-NN anomaly score, batched `B = 1` Greedy cuts candidate evaluations by **99.77%**, completes inference in **6.36 s** (a **4,537.4×** speedup over Deep k-NN), and achieves stronger anomaly separation than the brute-force baseline (ROC-AUC `0.8442` vs `0.7186`; PR-AUC `0.5665` vs `0.2382`). The tree shape and detection metrics are unchanged; the speedup comes from batched routing, leaf bucketing, and centroid-shifted BLAS scoring.

---

## 7. Code Reference

| File / Symbol | Role |
|---|---|
| `main.py` | Brute-force Deep k-NN baseline and ROC/F1 evaluation |
| `main.ipynb` | E-means tree index, Greedy & B&B query routines, and benchmarks |
| `fit_e_means` | Wrapper for `faiss.contrib.e_means.NumpyEmeans` |
| `TreeNode` / `EMeansTreeIndex` | Node (`centroid`, `radius`, `children`, `point_indices`, contiguous child summaries and leaf points) and index wrapper |
| `build_e_means_index` | Recursive offline builder with adaptive $k$ and stopping criteria |
| `node_lower_bound` | Computes $\ell(q, u)$ and center distance tie-breaker |
| `inference_greedy` / `greedy_query` | Batched Greedy inference and its single-query wrapper |
| `adaptive_bnb_query` | Single-query, budgeted best-first B&B search |
