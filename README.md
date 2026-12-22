# Hierarchical E-means Index for Fast 1-NN Anomaly Scoring

How do you find the nearest neighbour among **337,500 vectors** for **900,000 queries** without waiting like a night owl? This note walks through the idea, the math, and the code behind the hierarchical E-means index in `main.ipynb`.

![E-means Tree and Ball-Bound Pruning](figures/emeans_demo.gif)

---

## 1. The Problem: Brute Force Does Not Scale

Suppose we have a reference memory bank of normal embeddings

```math
X = \{x_i\}_{i=1}^{N}, \qquad x_i \in \mathbb{R}^{D}.
```

When a new query $`q \in \mathbb{R}^{D}`$ arrives, Deep k-NN scores how anomalous it is by measuring the Euclidean distance to its closest normal neighbour:

```math
s(q) = \min_{1 \le i \le N} \lVert q - x_i \rVert_2 .
```

The intuition is simple: if $`q`$ sits close to at least one normal embedding, $`s(q)`$ is small (normal); if $`q`$ sits far from every reference point, $`s(q)`$ is large (anomalous).

The brute-force baseline in `deep_knn_baseline.py` computes $`\lVert q - x_i \rVert_2`$ against every vector in $`X`$, costing $`O(ND)`$ per query. On the AgriFood dataset ($`N = 337{,}500`$, $`D = 32`$, and $`Q = 900{,}000`$ test queries), that requires

```math
Q \times N = 900{,}000 \times 337{,}500 = 3.0375 \times 10^{11} \text{ distance evaluations}.
```

On my computer, brute-force inference took **28,853.1 s (~8 hours)**. To make inference practical without giving up geometric guarantees, we need a way to skip whole regions of $`X`$ that provably cannot contain the nearest neighbour.

---

## 2. The Core Idea: Let's Look at How Search Algorithms Work

Let's look at how **Best-First Search** (the core mechanism behind `A*` and Dijkstra) finds the best option without checking everything. Instead of inspecting every candidate one by one, it scores unexplored regions with an optimistic estimate, stores them in a priority queue, and always expands the most promising region next. The moment a real solution is found, any remaining region whose optimistic estimate is already worse than that solution cannot possibly win—so it is skipped without ever looking inside.

We can use that exact same exploration strategy for nearest-neighbour search. First, we group the 337,500 reference points into nested clusters—a multi-way **concept tree**—where each cluster $`u`$ is summarized by a center $`c_u`$ and a covering radius $`r_u`$ enclosing every point inside it. Querying $`q`$ then puts three pieces together:

1. **Hierarchical routing (from BSTs / Ball Trees):** Instead of scanning a flat list of 337,500 points, each tree level narrows the search across at most 8 cluster summaries.
2. **Best-First exploration (from `A*` / Dijkstra):** Using an admissible lower bound $`\ell(q, u)`$ on how close any point inside $`u`$ could possibly be to $`q`$, a min-heap always explores the most promising cluster next.
3. **Pruning & budget (from Alpha–Beta / Branch-and-Bound):** Once a leaf gives us a real candidate distance $`d^*`$ (with squared incumbent $`D^* = (d^*)^2`$), any cluster with $`\ell(q, u)^2 \ge D^*`$ can never beat what we already have, so we prune its entire subtree. And if we want strict runtime control, a leaf budget $`B`$ caps how many leaves we evaluate.

![Design inspirations](figures/inspirations.svg)

---

## 3. Building the Concept Tree with E-means

To make those ideas concrete, we build an `EMeansTreeIndex` offline once from $`X`$. Every node $`u`$ represents a subset $`S_u \subseteq X`$ and stores two geometric summaries:

- **Centroid** $`c_u \in \mathbb{R}^{D}`$: the representative centre of $`S_u`$ (the empirical mean at the root, or the cluster centroid returned by E-means for every child).
- **Covering radius** $`r_u \in \mathbb{R}_{\ge 0}`$: the distance from $`c_u`$ to the farthest point in $`S_u`$,

```math
r_u = \max_{x \in S_u} \lVert x - c_u \rVert_2 .
```

By definition, every point in $`u`$'s subtree lies inside the closed ball $`B(c_u, r_u)`$:

```math
\lVert x - c_u \rVert_2 \le r_u \qquad \forall x \in S_u .
```

![Sample concept tree](figures/tree.svg)

### Partitioning with E-means and Adaptive $`k`$

At each internal node, we split $`S_u`$ into $`k`$ compact child clusters using **E-means** (`faiss.contrib.e_means.NumpyEmeans`, 5 epochs, deterministic seed `seed + node_id`), an algorithm optimized directly from k-means.

Rather than forcing every node to split into a fixed number of children, `build_node` adapts $`k`$ to the current subset size $`n = |S_u|`$:

```math
k = \min\!\left(b_{\max},\; \max\!\left(2,\; \left\lceil \frac{n}{L_{\text{thresh}}} \right\rceil\right)\right),
```

with defaults `branching_factor` $`b_{\max} = 8`$ and `leaf_size` $`L_{\text{thresh}} = 1024`$. At the root ($`n = 337{,}500`$), $`\lceil 337{,}500 / 1024 \rceil = 330`$, so the tree starts at $`k = 8`$. Deeper down, once a subset shrinks below $`7{,}169`$ points, $`k`$ automatically scales down (`7`, `6`, ..., down to `2`) so leaves stay balanced around $`L_{\text{thresh}}`$.

### When Does Recursion Stop?

A node becomes a **leaf** (storing `point_indices` instead of `children`) as soon as any of these four conditions holds:

1. $`|S_u| \le L_{\text{thresh}}`$ (`leaf_size = 1024`),
2. $`\text{depth} \ge \mathrm{max\_depth}`$ (`max_depth = 4`),
3. $`k \ge |S_u|`$ (cannot split into more clusters than points), or
4. E-means collapses the subset into fewer than 2 non-empty clusters.

> **Why `leaf_size = 1024`?** This is a heuristic balance between routing overhead and linear scan cost:
> - **Too small**: creates too many tiny leaves and extra tree depth, making clustering and heap routing dominate runtime.
> - **Too large**: each leaf holds too many points to scan linearly, losing the speedup from clustering.
> - **Stop threshold, not a hard cap**: because `max_depth = 4` can stop recursion before a cluster shrinks to `1,024`, a leaf can occasionally exceed `1,024` points (measured max: `1,813`).

On the AgriFood memory bank ($`N = 337{,}500, D = 32`$), the whole tree builds in **4.162 s** with **646 nodes**, **460 leaves**, max depth **4**, and leaf sizes between **57** and **1,813** (mean **733.7**).

![Build flow](figures/pipeline.svg)

---

## 4. The Geometric Lower Bound (Why Pruning Is Safe)

Before we search, we need a fast test that answers: *"What is the absolute closest any point inside node $`u`$ could possibly be to query $`q`$?"*

Since every point $`x \in S_u`$ satisfies $`\lVert x - c_u \rVert_2 \le r_u`$, the reverse triangle inequality gives:

```math
\lVert q - x \rVert_2 \;\ge\; \lVert q - c_u \rVert_2 - \lVert x - c_u \rVert_2 \;\ge\; \lVert q - c_u \rVert_2 - r_u .
```

To protect against `float32`/`float64` rounding error, `node_lower_bound` subtracts a tiny conservative margin $`\epsilon`$:

```math
\ell(q, u) = \max\!\left(0,\; \lVert q - c_u \rVert_2 - r_u - \epsilon\right), \qquad \epsilon = 10^{-6} \cdot \max\!\left(1,\; \lVert q - c_u \rVert_2,\; r_u\right).
```

Because subtracting $`\epsilon \ge 0`$ only relaxes the bound, $`\ell(q, u)`$ is guaranteed never to overestimate $`\min_{x \in S_u} \lVert q - x \rVert_2`$.

### The Pruning Rule

Suppose we have already found a real reference point at squared distance $`D^* = (d^*)^2`$. Any subtree $`u`$ satisfying

```math
\ell(q, u)^2 \;\ge\; D^*
```

cannot contain a strictly closer point, so we discard the entire subtree immediately. Comparing squared values inside the loop avoids repeated square roots; `sqrt(D*)` is computed only when returning the final score.

![Ball bound and best-first pruning](figures/search.svg)

---

## 5. Searching the Tree: Greedy First, Then Best-First B&B

Both search modes share the same root-to-leaf greedy initialization and geometric lower bound:

1. **Greedy Search (`B = 1`, `inference_greedy`):** `_greedy_phase1_torch` routes queries through the tree by partitioning them contiguously at each level and evaluating child lower bounds via centroid-shifted single-precision GEMM (`_child_bounds_torch`), preserving the $`(\ell(q, u), \lVert q - c_u \rVert_2)`$ selection rule. At each leaf, queries are scored against precomputed centroid-shifted leaf coordinates in cache-friendly chunks, avoiding catastrophic cancellation while utilizing multi-core BLAS throughput.
2. **Adaptive Best-First B&B (`inference_adaptive_bnb`):** For `B = 1`, search delegates directly to `inference_greedy` because evaluating a single leaf requires no heap expansion. For `B >= 2` (or exact search with `B = None`), Phase 1 reuses `_greedy_phase1_torch` to establish the initial incumbent $`D^*`$, `_collect_chunk_surviving_siblings` gathers siblings satisfying $`\ell^2 < D^*`$ in chunks, and each query with a non-empty min-heap `frontier` executes best-first branch-and-bound:
   - **Exact bound cutoff:** If $`\ell^2 \ge D^*`$, heap order proves every remaining node in `frontier` also fails the bound. We clear `frontier` and stop (`search_complete = True`).
   - **Budget cutoff:** If `leaves_evaluated >= B`, we push the entry back and stop (`budget_exhausted = True`).
   - **Process node:** If it is a leaf, `evaluate_leaf_node` scans its contiguous centroid-shifted points, updates $`D^*`$, and increments `leaves_evaluated`. If it is an internal cluster, `node_children_bounds` computes vectorized child bounds and pushes those passing $`\ell_{\text{child}}^2 < D^*`$ onto `frontier`.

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
| **Bound cutoff** | Popped $`\ell^2 \ge D^*`$ | `False` | `True` | `0` (cleared) |
| **Budget reached** | `leaves_evaluated >= B` before processing | `True` | `False` | Includes pushed-back node |

Because the bound check runs **before** the budget check, a query proven exact right at its $`B`$-th leaf correctly reports `search_complete = True`. Since the greedy leaf counts as leaf `1`, `B = 1` evaluates only that selected leaf with no heap overhead and is reported under `E-means Greedy (B=1)`.

![Query control flow](figures/flowchart.svg)

---

## 6. Complexity & Benchmark Results

Let $`b \le 8`$ be the branching factor, $`H \le 4`$ the tree depth, $`e = 5`$ the E-means epochs, $`F`$ the frontier size, and $`C`$ the total reference points evaluated in leaves.

| Stage | Time / Distance Cost |
|---|---|
| **Index Build** | $`O(N D \cdot k \cdot e \cdot H)`$ |
| **Greedy Query ($`B = 1`$)** | $`O(D \cdot b \cdot H + D \cdot L)`$ per query, evaluated in batches |
| **Adaptive B&B Query** | $`O(D \cdot b \cdot H + F \log F + D \cdot C)`$ |

Per-query runtime is dominated by $`C`$ (`candidates_evaluated`), which behaves differently across two regimes:
- **Budget-bound (small $`B`$):** Search hits the leaf budget $`B`$ before the bound can terminate the loop, so $`C \approx B \times \text{mean leaf size}`$.
- **Bound-bound (large $`B`$ or exact):** $`D^*`$ tightens enough that $`\ell^2 \ge D^*`$ terminates the search early. On a 100-query exact-search check, exact B&B evaluated **94.0 leaves** (**71,845 candidates**) out of **460 leaves** (~80% leaf pruning) while matching brute-force distances to $`1.6 \times 10^{-10}`$.

### Full Test Set Benchmark ($`Q = 900{,}000`$ Queries)

Measured on the full AgriFood test set (`benchmark_results/full_test/model_metrics.csv`):

| Model | ROC-AUC | PR-AUC | F1@TNR95 | Acc@TNR95 | Elapsed (s) | Avg Candidates | Speedup vs Deep k-NN | Candidate Reduction |
|---|---|---|---|---|---|---|---|---|
| Deep k-NN baseline | `0.8413` | `0.5426` | `0.5221` | `0.9239` | `28,853.1` | `337,500.0` | `1.0×` | `0.0%` |
| **E-means Greedy (`B=1`)** | **`0.8442`** | **`0.5665`** | **`0.5333`** | **`0.9251`** | **`1.19`** | **`778.6`** | **`24,150.4×`** | **`99.77%`** |
| Adaptive B&B (`B=2`) | `0.8436` | `0.5642` | `0.5310` | `0.9249` | `51.24` | `1,550.1` | `563.1×` | `99.54%` |
| Adaptive B&B (`B=4`) | `0.8423` | `0.5617` | `0.5272` | `0.9245` | `93.58` | `3,111.7` | `308.3×` | `99.08%` |
| Adaptive B&B (`B=8`) | `0.8420` | `0.5561` | `0.5257` | `0.9243` | `174.79` | `6,229.7` | `165.1×` | `98.15%` |

![Detection metrics at TNR = 0.95 and inference elapsed time](tnr95_and_elapsed.png)

**Key takeaway:** On AgriFood, `E-means Greedy (B=1)` reduces candidate evaluations by **99.77%**, finishes inference across all 900,000 queries in **1.19 s** (**24,150.4×** faster than the exact `axis=1` Deep k-NN brute-force baseline), and slightly outperforms exact 1-NN across all reported metrics (ROC-AUC `0.8442` vs `0.8413`, PR-AUC `0.5665` vs `0.5426`, F1@TNR95 `0.5333` vs `0.5221`, Acc@TNR95 `0.9251` vs `0.9239`). Increasing the leaf budget (`B = 2, 4, 8`) explores additional candidate leaves via per-query best-first heap expansion (`51.24 s` to `174.79 s`), converging monotonically toward the exact 1-NN baseline metrics. *(The Deep k-NN baseline elapsed time `28,853.1 s` is retained from the full-test `deep_knn_baseline.py` brute-force loop; `axis=0` and `axis=1` measure ~`6.4 s` vs ~`6.9 s` per 200 queries locally.)*

### Cross-Dataset Consistency Benchmark (OpenML Anomalies)

To test behavior outside the 32D AgriFood embedding bank, `benchmark_openml_anomalies.ipynb` evaluates the same tree index and search routines across six OpenML tabular anomaly datasets spanning $`N_{\text{train}} \in [2{,}948, 209{,}715]`$ and $`D \in [4, 400]`$ (`benchmark_results/openml_consistency/combined_metrics.csv`):

- **Protocol differences from AgriFood:** Each dataset uses a stratified 80/20 split (`X_train` retains the dataset's anomaly rate rather than normal-only references), features are standardized with `StandardScaler` fit on `X_train` only, and `leaf_size` scales as $`\min(1024, \max(64, \lfloor N_{\text{train}} / 32 \rfloor))`$ so smaller datasets still build multi-level trees (`55`–`305` leaves, depth `4`).

| Dataset ($`N_{\text{train}} \times D`$) | Model | ROC-AUC ($`\Delta`$) | PR-AUC ($`\Delta`$) | F1@TNR95 | Elapsed (s) | Speedup | Cand. Red. |
|---|---|---|---|---|---|---|---|
| **Annthyroid** (`5,760 × 6`) | Deep k-NN / `B=1` / `B=8` | `0.8096` / `0.8005` (`-0.0091`) / `0.8087` (`-0.0009`) | `0.2735` / `0.2671` / `0.2693` | `0.3415` / `0.3512` / `0.3267` | `0.46` / `0.03` / `0.51` | `1.0×` / `15.9×` / `0.90×` | `98.0%` / `85.2%` |
| **Satellite** (`4,080 × 36`) | Deep k-NN / `B=1` / `B=8` | `0.9219` / `0.9178` (`-0.0040`) / `0.9203` (`-0.0015`) | `0.3134` / `0.2510` / `0.3051` | `0.2857` / `0.2895` / `0.2769` | `0.62` / `0.02` / `0.34` | `1.0×` / `26.6×` / `1.8×` | `98.0%` / `85.0%` |
| **Shuttle** (`37,171 × 9`) | Deep k-NN / `B=1` / `B=8` | `0.7644` / `0.7549` (`-0.0095`) / `0.7664` (`+0.0020`) | `0.1085` / `0.0934` / `0.1061` | `0.1957` / `0.1816` / `0.1986` | `22.39` / `0.09` / `3.12` | `1.0×` / `258.4×` / `7.2×` | `98.2%` / `86.4%` |
| **Aloi** (`39,999 × 27`) | Deep k-NN / `B=1` / `B=8` | `0.7244` / `0.7238` (`-0.0006`) / `0.7241` (`-0.0003`) | `0.0921` / `0.0896` / `0.0927` | `0.1524` / `0.1578` / `0.1522` | `54.36` / `0.08` / `4.03` | `1.0×` / `678.8×` / `13.5×` | `97.9%` / `85.4%` |
| **Mulcross** (`209,715 × 4`) | Deep k-NN / `B=1` / `B=8` | `0.0105` / `0.0113` (`+0.0007`) / `0.0105` (`-0.0001`) | `0.0519` / `0.0519` / `0.0519` | `0.0000` / `0.0000` / `0.0000` | `427.52` / `0.35` / `16.43` | `1.0×` / `1,204.7×` / `26.0×` | `99.7%` / `97.3%` |
| **Speech** (`2,948 × 400`) | Deep k-NN / `B=1` / `B=8` | `0.6958` / `0.6070` (`-0.0888`) / `0.7137` (`+0.0179`) | `0.1248` / `0.0208` / `0.0378` | `0.1200` / `0.0476` / `0.1053` | `1.29` / `0.01` / `0.14` | `1.0×` / `189.5×` / `9.4×` | `97.7%` / `81.8%` |

![Cross-dataset consistency across OpenML anomaly benchmarks](benchmark_results/openml_consistency/consistency_summary.png)

Three findings emerge from the cross-dataset run that do not appear on AgriFood alone:

1. **Increasing the budget $`B`$ restores or improves detection quality when greedy misses neighbors:** Whereas on AgriFood `B=1` already sat slightly above exact 1-NN and larger $`B`$ moved down toward it, on OpenML benchmarks increasing $`B = 1 \to 2 \to 4 \to 8`$ raises detection scores as additional leaves are explored:
   - On **Speech** ($`D = 400`$), `Exact-Search Ratio` is `0.0000` for $`B \le 8`$ (distance concentration in 400D prevents early bound cutoffs), so `B=1` suffers `-0.0888` ROC-AUC and `-0.1039` PR-AUC. Raising $`B`$ recovers ROC-AUC monotonically (`0.6070 → 0.6690 → 0.6974 → 0.7137`, exceeding exact 1-NN `0.6958`), nearly doubles PR-AUC (`0.0208 → 0.0378`), and more than doubles F1@TNR95 (`0.0476 → 0.1053`), though PR-AUC remains `-0.0869` below brute force at $`B=8`$.
   - On **Satellite** ($`D = 36`$), PR-AUC recovers from `0.2510` (`B=1`) and `0.2250` (`B=2`) to `0.2859` (`B=4`) and `0.3051` (`B=8`, vs `0.3134` baseline).
   - On **Shuttle** and **Annthyroid**, ROC-AUC increases monotonically with $`B`$ (`0.7549 → 0.7664` and `0.8005 → 0.8087`), matching or exceeding exact 1-NN at $`B \ge 2`$ on Shuttle and at $`B = 8`$ on Annthyroid.
2. **Approximation accuracy under clustered anomalies (`Mulcross`):** Both exact Deep k-NN (`0.0105`) and the tree variants (`0.0104`–`0.0113`) score near zero ROC-AUC because its anomalies form dense clusters (`10%` of the training split), giving test anomalies closer training neighbors than normal points. Even so, the tree matches exact 1-NN scores within `0.00074` ROC-AUC and `1.0e-5` PR-AUC while cutting candidates by `97.3%–99.7%` and running `26.0×–1,204.7×` faster.
3. **Break-even scale for per-query `Adaptive B&B`:** `E-means Greedy (B=1)` stays faster than brute force on every dataset (`15.9×` to `1,204.7×`). By contrast, `Adaptive B&B (B=4, 8)` drops below `1×` on small low-dimensional banks such as `Annthyroid` (`0.91×`, `0.90×`) because per-query Python `heapq` overhead exceeds vectorized `np.linalg.norm` over `5,760 × 6` floats, whereas once $`N_{\text{train}} \ge 37{,}000`$ or $`D = 400`$ it sustains `7.2×–74.0×` speedups. Across all six datasets, batched `float32` GEMM vs scalar reference (`B=4`, 64-query check) stays within `3.4e-7` to `1.43e-5` max absolute difference.

---

## 7. Code Reference

| File / Symbol | Role |
|---|---|
| `deep_knn_baseline.py` | Brute-force Deep k-NN baseline and ROC/F1 evaluation |
| `main.ipynb` | E-means tree index, Greedy & Adaptive B&B routines, and full-test AgriFood benchmarks |
| `benchmark_openml_anomalies.ipynb` | Cross-dataset consistency benchmark across six OpenML tabular anomaly datasets |
| `fit_e_means` | Wrapper for `faiss.contrib.e_means.NumpyEmeans` |
| `TreeNode` / `EMeansTreeIndex` | Node summaries (`centroid`, `radius`, children, and contiguous centroid-shifted leaf/child arrays) and index wrapper |
| `build_e_means_index` | Recursive offline builder with adaptive $`k`$ and stopping criteria |
| `node_lower_bound` / `node_children_bounds` | Scalar and vectorized $`\ell(q, u)`$ lower-bound computation |
| `evaluate_leaf` / `evaluate_leaf_node` | Reference and contiguous centroid-shifted leaf distance scan |
| `inference_greedy` / `greedy_query` | Level-contiguous Greedy inference (`B=1`) and single-query wrapper |
| `inference_adaptive_bnb` / `adaptive_bnb_query` | Batched-Phase-1 Adaptive B&B inference and single-query reference |
| `laporan.pdf` | Indonesian technical report on methodology, complexity analysis, and AgriFood evaluation |
| `report_cross_dataset.pdf` | English technical report covering AgriFood and the six-dataset OpenML consistency benchmark |
| `tnr95_and_elapsed.png` | TNR = 0.95 detection metrics and elapsed-time comparison chart (AgriFood) |
| `benchmark_results/openml_consistency/consistency_summary.png` | Cross-dataset $`\Delta\text{ROC-AUC}`$, $`\Delta\text{PR-AUC}`$, speedup, and candidate reduction summary |
| `scripts/animate_emeans.py` / `figures/emeans_overview.mp4` | Manim overview animation generator and rendered video |
| `scripts/animate_emeans_gif.py` / `figures/emeans_demo.gif` | Demo GIF generator and rendered animation |                  
