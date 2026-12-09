"""Clean 32-second Manim overview of Adaptive E-means Concept Tree search."""

import numpy as np
from manim import *

BG_COLOR = "#0B1120"
SURFACE_COLOR = "#131C31"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
DOT_SLATE = "#64748B"

AMBER = "#F59E0B"
SKY = "#38BDF8"
EMERALD = "#10B981"
CORAL = "#F43F5E"
VIOLET = "#A78BFA"

FONT_MAIN = "Inter"


def make_label(text, size=24, color=TEXT_PRIMARY, weight=NORMAL):
    return Text(text, font=FONT_MAIN, font_size=size, color=color, weight=weight)


def make_badge(text, bg_color, text_color=TEXT_PRIMARY, font_size=20):
    lbl = make_label(text, size=font_size, color=text_color, weight=BOLD)
    box = RoundedRectangle(
        corner_radius=0.18,
        width=lbl.width + 0.42,
        height=lbl.height + 0.24,
        fill_color=bg_color,
        fill_opacity=0.92,
        stroke_width=0,
    )
    lbl.move_to(box.get_center())
    return VGroup(box, lbl)


class EmeansTreeOverview(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR
        rng = np.random.default_rng(42)

        # Shared header + bottom caption placeholders
        header = make_label("Brute-Force Deep k-NN", size=34, weight=BOLD).to_corner(UL, buff=0.55)
        subtitle = make_label(
            "337,500 reference embeddings vs. 900,000 queries",
            size=20,
            color=TEXT_MUTED,
        ).next_to(header, DOWN, aligned_edge=LEFT, buff=0.14)

        footer = make_label(
            "O(ND) per query  ·  303.75B distance checks (~8 hours)",
            size=22,
            color=CORAL,
            weight=MEDIUM,
        ).to_edge(DOWN, buff=0.45)

        # ------------------------------------------------------------------
        # BEAT 1: The Problem (Brute-Force Scan)
        # ------------------------------------------------------------------
        # 3 macro-clusters, each composed of 2 sub-clusters (for 2-layer E-means demo)
        macro_specs = [
            (np.array([-2.35, 0.85, 0.0]), [np.array([-0.42, 0.25, 0.0]), np.array([0.42, -0.25, 0.0])]),
            (np.array([0.25, -1.15, 0.0]), [np.array([-0.40, -0.22, 0.0]), np.array([0.42, 0.24, 0.0])]),
            (np.array([2.55, 0.65, 0.0]), [np.array([-0.38, 0.26, 0.0]), np.array([0.40, -0.24, 0.0])]),
        ]
        subcluster_dot_groups = []   # flat list of 6 leaf dot groups
        cluster_dot_groups = []      # 3 parent dot groups (each combines 2 sub-groups)
        all_dots = VGroup()

        for macro_center, sub_offsets in macro_specs:
            parent_grp = VGroup()
            for off in sub_offsets:
                pts = rng.normal(loc=0.0, scale=0.18, size=(16, 2))
                norms = np.linalg.norm(pts, axis=1, keepdims=True)
                pts = pts / np.maximum(norms / 0.38, 1.0)
                coords = np.column_stack([pts, np.zeros(len(pts))]) + macro_center + off
                sub_grp = VGroup(*[Dot(p, radius=0.044, color=DOT_SLATE, fill_opacity=0.88) for p in coords])
                subcluster_dot_groups.append(sub_grp)
                parent_grp.add(sub_grp)
                all_dots.add(*sub_grp)
            cluster_dot_groups.append(parent_grp)

        query_pos = np.array([-0.55, 0.95, 0.0])
        query_dot = Dot(query_pos, radius=0.09, color=AMBER)
        query_ring = Circle(radius=0.18, color=AMBER, stroke_width=2.5).move_to(query_pos)
        query_lbl = make_label("query q", size=20, color=AMBER, weight=BOLD).next_to(
            query_ring, UP, buff=0.1
        )
        query_grp = VGroup(query_ring, query_dot, query_lbl)

        self.play(
            FadeIn(header, shift=DOWN * 0.15),
            FadeIn(subtitle, shift=DOWN * 0.1),
            LaggedStart(*[GrowFromCenter(d) for d in all_dots], lag_ratio=0.008, run_time=1.3),
        )
        self.play(FadeIn(query_grp, scale=0.8), FadeIn(footer, shift=UP * 0.1), run_time=0.6)

        # Brute-force lines to every dot
        scan_lines = VGroup(
            *[
                Line(
                    query_pos,
                    d.get_center(),
                    stroke_width=0.9,
                    stroke_opacity=0.32,
                    color=CORAL,
                )
                for d in all_dots
            ]
        )
        self.play(
            LaggedStart(*[Create(ln) for ln in scan_lines], lag_ratio=0.006, run_time=1.5),
        )
        self.wait(0.8)

        # Clean up brute-force lines & query before building tree
        self.play(
            FadeOut(scan_lines),
            FadeOut(query_grp),
            FadeOut(footer),
            run_time=0.6,
        )

        # ------------------------------------------------------------------
        # BEAT 2: E-means Hierarchical Concept Tree (2 Recursive Layers)
        # ------------------------------------------------------------------
        new_header = make_label("E-means Concept Tree", size=34, weight=BOLD).to_corner(UL, buff=0.55)
        new_sub = make_label(
            "Layer 1 partitions X into k clusters; Layer 2 partitions each cluster again",
            size=20,
            color=TEXT_MUTED,
        ).next_to(new_header, DOWN, aligned_edge=LEFT, buff=0.14)

        cloud_group = VGroup(*cluster_dot_groups)
        self.play(
            Transform(header, new_header),
            Transform(subtitle, new_sub),
            cloud_group.animate.scale(0.84).move_to(np.array([-3.0, -0.1, 0.0])),
            run_time=0.9,
        )

        # Compute Layer-1 (parent) centers & enclosing radii
        cluster_colors = [EMERALD, SKY, CORAL]
        sub_colors = [
            ("#34D399", "#059669"),  # emerald children
            ("#7DD3FC", "#0284C7"),  # sky children
            ("#FDA4AF", "#E11D48"),  # coral children
        ]

        shifted_centers = []
        shifted_radii = []
        for parent_grp in cluster_dot_groups:
            pts = np.array([d.get_center() for sub in parent_grp for d in sub])
            c = pts.mean(axis=0)
            r = float(np.linalg.norm(pts - c, axis=1).max()) + 0.16
            shifted_centers.append(c)
            shifted_radii.append(r)

        # Right-side tree layout (Root -> Layer 1 -> Layer 2 Leaves)
        tree_root_pos = np.array([3.6, 1.75, 0.0])
        tree_c_pos = [
            np.array([1.7, 0.25, 0.0]),
            np.array([3.6, 0.25, 0.0]),
            np.array([5.5, 0.25, 0.0]),
        ]
        leaf_pos = [
            np.array([1.15, -1.35, 0.0]),
            np.array([2.25, -1.35, 0.0]),
            np.array([3.05, -1.35, 0.0]),
            np.array([4.15, -1.35, 0.0]),
            np.array([4.95, -1.35, 0.0]),
            np.array([6.05, -1.35, 0.0]),
        ]

        # Subtle depth labels on right of tree
        d0_lbl = make_label("d=0", size=15, color=DOT_SLATE).move_to(np.array([6.45, 1.75, 0.0]))
        d1_lbl = make_label("d=1", size=15, color=DOT_SLATE).move_to(np.array([6.45, 0.25, 0.0]))
        d2_lbl = make_label("d=2", size=15, color=DOT_SLATE).move_to(np.array([6.65, -1.35, 0.0]))

        root_node = Circle(
            radius=0.26, color=TEXT_PRIMARY, fill_color=SURFACE_COLOR, fill_opacity=1, stroke_width=2.5
        ).move_to(tree_root_pos)
        root_txt = make_label("X", size=18, weight=BOLD).move_to(tree_root_pos)

        # Root enclosing ball on left
        all_shifted_pts = np.array([d.get_center() for d in all_dots])
        root_c = all_shifted_pts.mean(axis=0)
        root_r = float(np.linalg.norm(all_shifted_pts - root_c, axis=1).max()) + 0.18
        root_ball = DashedVMobject(
            Circle(radius=root_r, color=TEXT_MUTED, stroke_width=1.8, stroke_opacity=0.55).move_to(root_c),
            num_dashes=42,
        )

        self.play(
            Create(root_ball),
            GrowFromCenter(root_node),
            FadeIn(root_txt),
            FadeIn(d0_lbl),
            run_time=0.65,
        )

        # --- Layer 1: Split X into k=3 parent clusters ---
        ball_fills = VGroup()
        ball_rings = VGroup()
        centroid_dots = VGroup()
        lvl1_edges = VGroup()
        lvl1_nodes = VGroup()
        dot_color_anims = []

        for parent_grp, col, c, r, tpos in zip(
            cluster_dot_groups, cluster_colors, shifted_centers, shifted_radii, tree_c_pos
        ):
            dot_color_anims.append(parent_grp.animate.set_color(col))
            ball = DashedVMobject(Circle(radius=r, color=col, stroke_width=2.5).move_to(c), num_dashes=28)
            ball_fill = Circle(radius=r, color=col, fill_color=col, fill_opacity=0.08, stroke_width=0).move_to(c)
            cdot = Dot(c, radius=0.065, color=col)
            ball_fills.add(ball_fill)
            ball_rings.add(ball)
            centroid_dots.add(cdot)

            edge = Line(tree_root_pos + DOWN * 0.26, tpos + UP * 0.24, color=TEXT_MUTED, stroke_width=2.1)
            cnode = Circle(
                radius=0.24, color=col, fill_color=SURFACE_COLOR, fill_opacity=1, stroke_width=2.8
            ).move_to(tpos)
            lvl1_edges.add(edge)
            lvl1_nodes.add(cnode)

        # Label c_1, r_1 on Cluster 0
        c0, r0 = shifted_centers[0], shifted_radii[0]
        r_vec = np.array([np.cos(0.75 * np.pi), np.sin(0.75 * np.pi), 0.0]) * r0
        r_line = Line(c0, c0 + r_vec, color=TEXT_PRIMARY, stroke_width=2.4)
        c_lbl = make_badge("c₁", SURFACE_COLOR, text_color=EMERALD, font_size=15).next_to(
            centroid_dots[0], DOWN, buff=0.14
        )
        r_lbl = make_badge("r₁", SURFACE_COLOR, text_color=TEXT_PRIMARY, font_size=15).next_to(
            c0 + r_vec, UL, buff=0.06
        )

        self.play(
            *dot_color_anims,
            FadeOut(root_ball),
            FadeIn(ball_fills),
            LaggedStart(*[Create(b) for b in ball_rings], lag_ratio=0.12),
            FadeIn(centroid_dots),
            Create(lvl1_edges),
            LaggedStart(*[GrowFromCenter(n) for n in lvl1_nodes], lag_ratio=0.12),
            FadeIn(d1_lbl),
            run_time=1.2,
        )
        self.play(Create(r_line), FadeIn(c_lbl), FadeIn(r_lbl), run_time=0.55)
        self.wait(0.4)

        # --- Layer 2: Split EACH Layer-1 cluster into its own sub-clusters ---
        sub_ball_circles = VGroup()
        sub_centroid_dots = VGroup()
        sub_color_anims = []
        leaf_edges = VGroup()
        leaf_nodes = VGroup()

        flat_sub_cols = [c for pair in sub_colors for c in pair]
        for idx, (sub_grp, scol, lpos) in enumerate(zip(subcluster_dot_groups, flat_sub_cols, leaf_pos)):
            parent_idx = idx // 2
            pts = np.array([d.get_center() for d in sub_grp])
            sc = pts.mean(axis=0)
            sr = float(np.linalg.norm(pts - sc, axis=1).max()) + 0.09

            sub_color_anims.append(sub_grp.animate.set_color(scol))
            s_ring = Circle(radius=sr, color=scol, stroke_width=2.2).move_to(sc)
            s_fill = Circle(radius=sr, color=scol, fill_color=scol, fill_opacity=0.13, stroke_width=0).move_to(sc)
            s_dot = Dot(sc, radius=0.052, color=scol)
            sub_ball_circles.add(VGroup(s_fill, s_ring))
            sub_centroid_dots.add(s_dot)

            edge = Line(
                tree_c_pos[parent_idx] + DOWN * 0.24,
                lpos + UP * 0.16,
                color=cluster_colors[parent_idx],
                stroke_width=1.9,
            )
            lnode = RoundedRectangle(
                corner_radius=0.06,
                width=0.44,
                height=0.30,
                color=scol,
                fill_color=SURFACE_COLOR,
                fill_opacity=1,
                stroke_width=2.3,
            ).move_to(lpos)
            leaf_edges.add(edge)
            leaf_nodes.add(lnode)

        # Label one child radius r_2 to show tighter inner balls
        pts_s0 = np.array([d.get_center() for d in subcluster_dot_groups[1]])
        sc0 = pts_s0.mean(axis=0)
        sr0 = float(np.linalg.norm(pts_s0 - sc0, axis=1).max()) + 0.09
        r2_vec = np.array([np.cos(-0.25 * np.pi), np.sin(-0.25 * np.pi), 0.0]) * sr0
        r2_line = Line(sc0, sc0 + r2_vec, color=TEXT_PRIMARY, stroke_width=2.0)
        r2_lbl = make_badge("r₂", SURFACE_COLOR, text_color="#059669", font_size=14).next_to(
            sc0 + r2_vec, DR, buff=0.05
        )

        tree_caption = make_label(
            "Built once in 12.1 s  ·  646 nodes, 460 leaves (max depth 4)",
            size=20,
            color=EMERALD,
            weight=MEDIUM,
        ).to_edge(DOWN, buff=0.45)

        self.play(
            ball_fills.animate.set_fill(opacity=0.04),
            ball_rings.animate.set_stroke(opacity=0.38),
            centroid_dots.animate.set_opacity(0.45),
            FadeOut(c_lbl),
            *sub_color_anims,
            LaggedStart(*[Create(sb) for sb in sub_ball_circles], lag_ratio=0.08),
            FadeIn(sub_centroid_dots),
            Create(leaf_edges),
            LaggedStart(*[GrowFromCenter(ln) for ln in leaf_nodes], lag_ratio=0.08),
            FadeIn(d2_lbl),
            run_time=1.35,
        )
        self.play(
            Create(r2_line),
            FadeIn(r2_lbl),
            FadeIn(tree_caption, shift=UP * 0.1),
            run_time=0.65,
        )
        self.wait(1.2)

        # Fade out Beat 2 elements cleanly
        beat2_all = VGroup(
            cloud_group,
            ball_fills,
            ball_rings,
            centroid_dots,
            sub_ball_circles,
            sub_centroid_dots,
            r_line,
            r_lbl,
            r2_line,
            r2_lbl,
            root_node,
            root_txt,
            lvl1_edges,
            lvl1_nodes,
            leaf_edges,
            leaf_nodes,
            d0_lbl,
            d1_lbl,
            d2_lbl,
            tree_caption,
        )
        self.play(FadeOut(beat2_all), run_time=0.6)

        # ------------------------------------------------------------------
        # BEAT 3: Greedy Incumbent + Geometric Lower Bound Pruning
        # ------------------------------------------------------------------
        beat3_header = make_label("Greedy + Ball-Bound Pruning", size=34, weight=BOLD).to_corner(UL, buff=0.55)
        beat3_sub = make_label(
            "Triangle inequality prunes subtrees that cannot beat incumbent d*",
            size=20,
            color=TEXT_MUTED,
        ).next_to(beat3_header, DOWN, aligned_edge=LEFT, buff=0.14)
        self.play(Transform(header, beat3_header), Transform(subtitle, beat3_sub), run_time=0.6)

        # Clean 2D geometric diagram centered slightly higher for generous bottom margin
        q_pt = np.array([-2.15, 0.0, 0.0])
        cA = np.array([-0.55, 1.15, 0.0])
        rA = 1.0
        x_best = np.array([-1.0, 0.88, 0.0])
        d_star = float(np.linalg.norm(x_best - q_pt))

        cC = np.array([-1.5, -1.45, 0.0])
        rC = 0.82  # intersects incumbent ball

        cB = np.array([3.35, 0.35, 0.0])
        rB = 1.12  # disjoint from incumbent ball

        # Query q
        q_dot = Dot(q_pt, radius=0.1, color=AMBER)
        q_lbl = make_label("q", size=22, color=AMBER, weight=BOLD).next_to(q_dot, LEFT, buff=0.16)

        # Clusters A, C, B
        ball_A_fill = Circle(radius=rA, color=SKY, fill_color=SKY, fill_opacity=0.12, stroke_width=0).move_to(cA)
        ball_A_ring = DashedVMobject(Circle(radius=rA, color=SKY, stroke_width=2.6).move_to(cA), num_dashes=28)
        dot_A = Dot(cA, radius=0.065, color=SKY)
        lbl_A = make_label("Cluster A", size=20, color=SKY, weight=BOLD).next_to(ball_A_ring, UP, buff=0.12)
        grp_A = VGroup(ball_A_fill, ball_A_ring, dot_A, lbl_A)

        ball_C_fill = Circle(radius=rC, color=EMERALD, fill_color=EMERALD, fill_opacity=0.10, stroke_width=0).move_to(cC)
        ball_C_ring = DashedVMobject(Circle(radius=rC, color=EMERALD, stroke_width=2.4).move_to(cC), num_dashes=24)
        dot_C = Dot(cC, radius=0.065, color=EMERALD)
        lbl_C = make_label("Cluster C", size=20, color=EMERALD, weight=BOLD).next_to(ball_C_ring, DOWN, buff=0.14)
        grp_C = VGroup(ball_C_fill, ball_C_ring, dot_C, lbl_C)

        ball_B_fill = Circle(radius=rB, color=CORAL, fill_color=CORAL, fill_opacity=0.12, stroke_width=0).move_to(cB)
        ball_B_ring = DashedVMobject(Circle(radius=rB, color=CORAL, stroke_width=2.6).move_to(cB), num_dashes=28)
        dot_B = Dot(cB, radius=0.065, color=CORAL)
        lbl_B = make_label("Cluster B", size=20, color=CORAL, weight=BOLD).next_to(ball_B_ring, UP, buff=0.12)
        cB_lbl = make_label("cB", size=18, color=CORAL, weight=BOLD).next_to(dot_B, DOWN, buff=0.1)
        grp_B = VGroup(ball_B_fill, ball_B_ring, dot_B, lbl_B, cB_lbl)

        self.play(
            FadeIn(q_dot), FadeIn(q_lbl),
            FadeIn(grp_A), FadeIn(grp_C), FadeIn(grp_B),
            run_time=0.9,
        )

        # Step 3a: Greedy picks A -> evaluates x* -> gets incumbent ball B(q, d*)
        x_dot = Dot(x_best, radius=0.08, color=TEXT_PRIMARY)
        d_line = Line(q_pt, x_best, color=AMBER, stroke_width=3.2)
        d_lbl = make_label("d*", size=21, color=AMBER, weight=BOLD).next_to(d_line.get_center(), UL, buff=0.08)

        incumbent_fill = Circle(radius=d_star, color=AMBER, fill_color=AMBER, fill_opacity=0.08, stroke_width=0).move_to(q_pt)
        incumbent_ring = Circle(radius=d_star, color=AMBER, stroke_width=2.6).move_to(q_pt)
        inc_lbl = make_label("Incumbent B(q, d*)", size=18, color=AMBER, weight=MEDIUM).next_to(
            incumbent_ring, LEFT, buff=0.16
        )

        self.play(
            GrowFromCenter(x_dot),
            Create(d_line),
            FadeIn(d_lbl),
            run_time=0.7,
        )
        self.play(
            Create(incumbent_ring),
            FadeIn(incumbent_fill),
            FadeIn(inc_lbl),
            run_time=0.8,
        )

        # Step 3b: Geometric test on Cluster B
        dir_qB = (cB - q_pt) / np.linalg.norm(cB - q_pt)
        edge_B = cB - dir_qB * rB

        q_to_cB = DashedLine(q_pt, cB, color=TEXT_MUTED, stroke_width=2.0)
        rad_B_line = Line(cB, cB + np.array([0.78, -0.84, 0.0]), color=CORAL, stroke_width=2.6)
        rad_B_lbl = make_label("rB", size=18, color=CORAL, weight=BOLD).next_to(rad_B_line.get_center(), UR, buff=0.06)

        lb_brace_line = Line(q_pt, edge_B, color=CORAL, stroke_width=4.0)
        lb_lbl = make_label("ℓ(q, B) = ‖q − cB‖ − rB", size=20, color=CORAL, weight=BOLD).next_to(
            lb_brace_line.point_from_proportion(0.68), DOWN, buff=0.22
        )

        self.play(Create(q_to_cB), Create(rad_B_line), FadeIn(rad_B_lbl), run_time=0.7)
        self.play(Create(lb_brace_line), FadeIn(lb_lbl), run_time=0.8)

        pruned_badge = make_badge("ℓ² ≥ D*  →  PRUNED", CORAL, font_size=19).next_to(ball_B_ring, DOWN, buff=0.25)
        keep_badge = make_badge("ℓ² < D*  →  KEEP", EMERALD, font_size=18).next_to(ball_C_ring, LEFT, buff=0.24)

        self.play(
            FadeIn(pruned_badge, scale=0.85),
            grp_B.animate.set_opacity(0.28),
            FadeIn(keep_badge, scale=0.85),
            run_time=0.9,
        )

        bnb_note = make_label(
            "Greedy stops at B = 1  ·  Adaptive B&B explores kept balls up to budget B",
            size=20,
            color=SKY,
            weight=MEDIUM,
        ).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(bnb_note, shift=UP * 0.1), run_time=0.6)
        self.wait(1.4)

        beat3_all = VGroup(
            q_dot, q_lbl, grp_A, grp_C, grp_B,
            x_dot, d_line, d_lbl, incumbent_fill, incumbent_ring, inc_lbl,
            q_to_cB, rad_B_line, rad_B_lbl, lb_brace_line, lb_lbl,
            pruned_badge, keep_badge, bnb_note,
        )
        self.play(FadeOut(beat3_all), run_time=0.6)

        # ------------------------------------------------------------------
        # BEAT 4: Full Test Benchmark Result (900,000 Queries)
        # ------------------------------------------------------------------
        beat4_header = make_label("Full Benchmark (900,000 Queries)", size=34, weight=BOLD).to_corner(UL, buff=0.55)
        beat4_sub = make_label(
            "AgriFood test set  ·  337,500 reference embeddings",
            size=20,
            color=TEXT_MUTED,
        ).next_to(beat4_header, DOWN, aligned_edge=LEFT, buff=0.14)
        self.play(Transform(header, beat4_header), Transform(subtitle, beat4_sub), run_time=0.6)

        # Hero metrics on top
        stat1_val = make_label("176.7×", size=54, color=EMERALD, weight=BOLD)
        stat1_lbl = make_label("Faster Inference", size=20, color=TEXT_MUTED).next_to(stat1_val, DOWN, buff=0.1)
        stat1 = VGroup(stat1_val, stat1_lbl).move_to(np.array([-2.8, 1.35, 0.0]))

        stat2_val = make_label("99.77%", size=54, color=SKY, weight=BOLD)
        stat2_lbl = make_label("Candidates Pruned", size=20, color=TEXT_MUTED).next_to(stat2_val, DOWN, buff=0.1)
        stat2 = VGroup(stat2_val, stat2_lbl).move_to(np.array([2.8, 1.35, 0.0]))

        self.play(FadeIn(stat1, shift=UP * 0.15), FadeIn(stat2, shift=UP * 0.15), run_time=0.8)

        # Two horizontal comparison bars (plenty of right margin)
        bar_x = -2.35
        bar_w_max = 5.0

        lbl_bf = make_label("Deep k-NN (Brute Force)", size=22, color=TEXT_PRIMARY, weight=MEDIUM).next_to(
            np.array([bar_x, -0.45, 0.0]), LEFT, buff=0.35
        )
        bar_bf = RoundedRectangle(
            corner_radius=0.12, width=bar_w_max, height=0.52,
            fill_color=CORAL, fill_opacity=0.88, stroke_width=0,
        ).align_to(np.array([bar_x, 0, 0]), LEFT).shift(DOWN * 0.45)
        val_bf = make_label("28,853 s  ·  AUC 0.719", size=20, color=CORAL, weight=BOLD).next_to(
            bar_bf, RIGHT, buff=0.22
        )

        lbl_tr = make_label("E-means Tree (B = 1)", size=22, color=TEXT_PRIMARY, weight=BOLD).next_to(
            np.array([bar_x, -1.45, 0.0]), LEFT, buff=0.35
        )
        lbl_tr.align_to(lbl_bf, RIGHT)
        bar_tr = RoundedRectangle(
            corner_radius=0.08, width=0.22, height=0.52,
            fill_color=EMERALD, fill_opacity=0.95, stroke_width=0,
        ).align_to(np.array([bar_x, 0, 0]), LEFT).shift(DOWN * 1.45)
        val_tr = make_label("163 s  ·  AUC 0.844", size=20, color=EMERALD, weight=BOLD).next_to(
            bar_tr, RIGHT, buff=0.22
        )

        self.play(
            FadeIn(lbl_bf), GrowFromEdge(bar_bf, LEFT), FadeIn(val_bf),
            run_time=0.9,
        )
        self.play(
            FadeIn(lbl_tr), GrowFromEdge(bar_tr, LEFT), FadeIn(val_tr),
            run_time=0.8,
        )
        self.wait(2.2)
