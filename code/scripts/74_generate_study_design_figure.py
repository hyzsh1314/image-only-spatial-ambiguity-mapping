"""Generate the revised study-design and grouped-nested-OOF Figure 1.

The figure is intentionally limited to cohort assembly, leakage controls, and
the principal validation protocol. Existing manuscript figures are never
overwritten. Source tables and a compact figure contract are copied to a new
major-revision experiment stage for traceability.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import patches


ROOT = Path(__file__).resolve().parents[2]
STAGE_A = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_a_grouped_four_way_split"
)
STAGE_O = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_o_frozen_spatial_ablation_grouped_nested_oof_protocol"
)
SOURCE_OUTPUT = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_u_revised_study_design_figure_final"
)
FIGURE_OUTPUT = (
    ROOT
    / "manuscript"
    / "figures"
    / "major_revision"
    / "spatial_ambiguity_python_v9_study_design"
)

INK = "#23313A"
MUTED = "#60717D"
LINE = "#C9D3D9"
BLUE = "#2C6EAA"
BLUE_FILL = "#EAF2FA"
AMBER = "#C47A12"
AMBER_FILL = "#FFF4E2"
TEAL = "#268E83"
TEAL_FILL = "#E8F5F2"
PURPLE = "#72508E"
PURPLE_FILL = "#F1ECF5"
GREY = "#77848D"
GREY_FILL = "#F1F3F4"
RED = "#B84B50"
RED_FILL = "#FAECEC"
WHITE = "#FFFFFF"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.linewidth": 0.7,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    edge: str,
    face: str,
    linewidth: float = 1.15,
    radius: float = 0.9,
    zorder: int = 2,
) -> patches.FancyBboxPatch:
    box = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.35,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = GREY,
    linewidth: float = 1.2,
    mutation_scale: float = 9,
    zorder: int = 3,
) -> None:
    ax.add_patch(
        patches.FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color=color,
            shrinkA=1,
            shrinkB=1,
            zorder=zorder,
        )
    )


def panel_heading(ax: plt.Axes, label: str, title: str, y: float) -> None:
    ax.text(
        1.8,
        y,
        label,
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax.text(
        5.4,
        y,
        title,
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        va="top",
    )


def centered_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 7.0,
    color: str = INK,
    weight: str = "normal",
    linespacing: float = 1.2,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=color,
        fontweight=weight,
        linespacing=linespacing,
        zorder=4,
    )


def load_source_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split_summary = pd.read_csv(STAGE_A / "ima_four_way_split_summary.csv")
    roles = split_summary[
        split_summary["class_label"].eq("all")
        & split_summary["disagreement_stratum"].eq("all")
    ][["split", "n_images", "n_groups", "n_image_fallback_rows"]].copy()

    audit = pd.read_csv(STAGE_A / "ima_cross_split_leakage_audit.csv")
    nested = pd.read_csv(STAGE_O / "fold_balance.csv")

    role_order = [
        "training",
        "model_selection_validation",
        "independent_calibration",
        "held_out_test",
    ]
    roles["split"] = pd.Categorical(roles["split"], role_order, ordered=True)
    roles = roles.sort_values("split").reset_index(drop=True)
    return roles, audit, nested


def validate_sources(
    roles: pd.DataFrame, audit: pd.DataFrame, nested: pd.DataFrame
) -> None:
    role_counts = dict(zip(roles["split"].astype(str), roles["n_images"]))
    expected = {
        "training": 1438,
        "model_selection_validation": 359,
        "independent_calibration": 358,
        "held_out_test": 239,
    }
    if role_counts != expected:
        raise ValueError(f"Unexpected four-role counts: {role_counts}")
    if sum(role_counts.values()) != 2394:
        raise ValueError("Ready cohort total is not 2,394 images.")

    principal_roles = {
        "training",
        "model_selection_validation",
        "independent_calibration",
    }
    if sum(role_counts[key] for key in principal_roles) != 2155:
        raise ValueError("Principal non-test cohort is not 2,155 images.")

    failing = audit[
        audit["audit_check"].isin(
            [
                "group_component_cross_split",
                "patient_id_cross_split",
                "lesion_id_cross_split",
                "exact_file_sha256_cross_split",
                "accepted_near_duplicate_cross_split",
            ]
        )
        & ~audit["status"].eq("PASS")
    ]
    if not failing.empty:
        raise ValueError("Leakage audit contains a failing row.")

    fold_totals = nested.groupby("outer_fold")["n_images"].sum().to_dict()
    if fold_totals != {0: 2155, 1: 2155, 2: 2155}:
        raise ValueError(f"Unexpected nested-fold totals: {fold_totals}")
    outer_tests = (
        nested[nested["nested_role"].eq("outer_test")]
        .sort_values("outer_fold")["n_images"]
        .tolist()
    )
    if outer_tests != [718, 718, 719] or sum(outer_tests) != 2155:
        raise ValueError(f"Unexpected OOF test counts: {outer_tests}")


def draw_role_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    label: str,
    count: int,
    *,
    edge: str,
    face: str,
) -> None:
    rounded_box(ax, x, y, width, 9.1, edge=edge, face=face, radius=0.55)
    centered_text(ax, x + width / 2, y + 5.9, label, size=6.7, weight="bold")
    centered_text(ax, x + width / 2, y + 2.7, f"n = {count:,}", size=7.4, color=edge)


def draw_figure(
    roles: pd.DataFrame, audit: pd.DataFrame, nested: pd.DataFrame
) -> plt.Figure:
    counts = dict(zip(roles["split"].astype(str), roles["n_images"]))
    fallback = int(
        audit.loc[
            audit["audit_check"].eq("image_fallback_group_rows"), "count"
        ].iloc[0]
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Panel a: cohort assembly and historical roles.
    panel_heading(ax, "a", "Cohort assembly and role isolation", 98)

    rounded_box(ax, 3.0, 78.0, 15.0, 10.7, edge=BLUE, face=BLUE_FILL)
    centered_text(ax, 10.5, 85.5, "IMA++ ready set", size=7.2, weight="bold")
    centered_text(ax, 10.5, 81.6, "2,394 images", size=8.4, color=BLUE, weight="bold")

    arrow(ax, (18.6, 83.4), (22.0, 83.4))
    rounded_box(ax, 22.5, 76.5, 24.5, 13.8, edge=PURPLE, face=PURPLE_FILL)
    centered_text(ax, 34.75, 86.7, "Frozen leakage audit", size=7.2, weight="bold")
    centered_text(
        ax,
        34.75,
        81.35,
        "Patient / lesion groups\nExact image hashes\nAccepted near-duplicates",
        size=6.1,
        color=MUTED,
        linespacing=1.15,
    )

    arrow(ax, (47.6, 83.4), (51.0, 83.4))
    role_y = 78.9
    role_x = [51.5, 63.0, 74.5, 86.0]
    labels = ["Training", "Model\nselection", "Independent\ncalibration", "Historical\nheld-out test"]
    keys = [
        "training",
        "model_selection_validation",
        "independent_calibration",
        "held_out_test",
    ]
    role_styles = [
        (BLUE, BLUE_FILL),
        (AMBER, AMBER_FILL),
        (TEAL, TEAL_FILL),
        (GREY, GREY_FILL),
    ]
    for x, label, key, (edge, face) in zip(
        role_x, labels, keys, role_styles
    ):
        draw_role_box(
            ax,
            x,
            role_y,
            10.2,
            label,
            int(counts[key]),
            edge=edge,
            face=face,
        )

    # Converge the first three original roles into the principal analysis.
    for x in (56.6, 68.1, 79.6):
        ax.plot([x, x], [78.6, 73.6], color=TEAL, linewidth=1.0)
    ax.plot([56.6, 79.6], [73.6, 73.6], color=TEAL, linewidth=1.0)
    arrow(ax, (68.1, 73.6), (68.1, 70.2), color=TEAL)
    rounded_box(ax, 55.0, 62.2, 26.2, 7.3, edge=TEAL, face=TEAL_FILL)
    centered_text(
        ax,
        68.1,
        65.85,
        "Principal grouped OOF cohort\n2,155 images\n1,977 frozen groups",
        size=6.35,
        weight="bold",
        linespacing=1.08,
    )

    arrow(ax, (91.1, 78.5), (91.1, 70.2), color=GREY)
    rounded_box(ax, 83.6, 62.2, 15.1, 7.3, edge=RED, face=RED_FILL)
    centered_text(
        ax,
        91.15,
        65.85,
        "Historical test excluded\nfrom principal OOF\nn = 239; exploratory only",
        size=5.35,
        color=RED,
        weight="bold",
        linespacing=1.08,
    )

    ax.text(
        3.0,
        60.0,
        (
            f"Identifier limitation: {fallback:,} images lacked usable patient/lesion IDs "
            "and therefore used image-level fallback groups; duplicate auditing was retained."
        ),
        fontsize=6.2,
        color=MUTED,
        va="top",
    )
    ax.plot([2.0, 98.0], [56.5, 56.5], color=LINE, linewidth=0.8)

    # Panel b: grouped nested out-of-fold protocol.
    panel_heading(ax, "b", "Frozen three-fold grouped nested out-of-fold validation", 54.5)
    ax.text(
        5.4,
        50.6,
        "Each fold uses disjoint frozen groups; only the locked outer-test predictions enter the pooled primary analysis.",
        fontsize=6.35,
        color=MUTED,
        va="top",
    )

    role_display = [
        ("outer_training", "Outer fitting", BLUE, BLUE_FILL),
        ("inner_validation", "Inner validation", AMBER, AMBER_FILL),
        ("outer_test", "Locked OOF test", TEAL, TEAL_FILL),
    ]
    fold_y = [38.7, 27.2, 15.7]
    for fold, y in enumerate(fold_y):
        fold_rows = nested[nested["outer_fold"].eq(fold)].set_index("nested_role")
        rounded_box(ax, 3.0, y, 8.0, 8.1, edge=GREY, face=WHITE, radius=0.55)
        centered_text(ax, 7.0, y + 4.05, f"Fold {fold + 1}", size=7.2, weight="bold")

        x_positions = [13.0, 36.2, 54.9]
        widths = [21.0, 16.6, 17.6]
        for x, width, (role, label, edge, face) in zip(
            x_positions, widths, role_display
        ):
            row = fold_rows.loc[role]
            rounded_box(ax, x, y, width, 8.1, edge=edge, face=face, radius=0.55)
            centered_text(
                ax,
                x + width / 2,
                y + 5.45,
                label,
                size=6.65,
                weight="bold",
            )
            centered_text(
                ax,
                x + width / 2,
                y + 2.55,
                f"{int(row['n_images']):,} images  •  {int(row['n_groups']):,} groups",
                size=5.95,
                color=edge,
            )
        arrow(ax, (72.9, y + 4.05), (77.0, y + 4.05), color=TEAL)

    # Pool only disjoint outer-test predictions.
    ax.plot([77.6, 77.6], [19.75, 42.75], color=TEAL, linewidth=1.1)
    rounded_box(ax, 79.0, 22.3, 18.8, 17.8, edge=TEAL, face=TEAL_FILL)
    centered_text(ax, 88.4, 35.8, "Pooled OOF evidence", size=7.3, weight="bold")
    centered_text(
        ax,
        88.4,
        30.6,
        "2,155 predictions\none per image",
        size=8.3,
        color=TEAL,
        weight="bold",
    )
    centered_text(
        ax,
        88.4,
        25.8,
        "spatial validation  •  ablation\nbudgeted allocation",
        size=5.9,
        color=MUTED,
    )

    # Leakage-control strip.
    strip_y = 3.7
    controls = [
        ("Group exclusive", "No group, hash, or accepted\nnear-duplicate crosses a role"),
        ("Fold local", "Target adjustment and virtual\nreader profiles use fitting data"),
        ("Mask free", "Outer-test masks are unavailable\nto model inference"),
        ("Prespecified", "Group bootstrap and Holm\nadjustment after OOF pooling"),
    ]
    control_x = [3.0, 27.7, 52.4, 77.1]
    for x, (title, detail) in zip(control_x, controls):
        ax.add_patch(
            patches.Circle(
                (x + 1.2, strip_y + 3.2),
                radius=1.15,
                facecolor=TEAL,
                edgecolor=TEAL,
                linewidth=0.8,
                zorder=3,
            )
        )
        centered_text(
            ax,
            x + 1.2,
            strip_y + 3.2,
            "✓",
            size=7.0,
            color=WHITE,
            weight="bold",
        )
        ax.text(
            x + 3.0,
            strip_y + 5.2,
            title,
            fontsize=6.25,
            color=INK,
            fontweight="bold",
            va="top",
        )
        ax.text(
            x + 3.0,
            strip_y + 2.6,
            detail,
            fontsize=5.3,
            color=MUTED,
            va="top",
            linespacing=1.15,
        )

    fig.subplots_adjust(left=0.012, right=0.988, top=0.985, bottom=0.02)
    return fig


def write_outputs(
    fig: plt.Figure,
    roles: pd.DataFrame,
    audit: pd.DataFrame,
    nested: pd.DataFrame,
) -> None:
    for output in (SOURCE_OUTPUT, FIGURE_OUTPUT):
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing output: {output}")
        output.mkdir(parents=True, exist_ok=True)

    roles.to_csv(SOURCE_OUTPUT / "figure_1_original_role_counts.csv", index=False)
    nested.to_csv(SOURCE_OUTPUT / "figure_1_nested_fold_counts.csv", index=False)
    audit.to_csv(SOURCE_OUTPUT / "figure_1_leakage_audit.csv", index=False)

    contract = {
        "figure": "Figure 1",
        "core_conclusion": (
            "The principal evidence comes from a frozen three-fold grouped nested "
            "OOF analysis over 2,155 non-test images in 1,977 leakage-audited "
            "groups; the 239 historically opened test images are exploratory only."
        ),
        "panel_a": "Cohort assembly, leakage audit, and original role isolation.",
        "panel_b": (
            "Fold-specific outer fitting, inner validation, locked outer testing, "
            "and pooling of exactly one OOF prediction per image."
        ),
        "human_masks_at_model_inference": False,
        "historically_opened_test_used_in_principal_analysis": False,
        "rendering_backend": "Python/Matplotlib",
    }
    (SOURCE_OUTPUT / "figure_1_contract.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )

    stem = FIGURE_OUTPUT / "figure_1_study_design_grouped_oof"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def main() -> int:
    configure_style()
    roles, audit, nested = load_source_tables()
    validate_sources(roles, audit, nested)
    figure = draw_figure(roles, audit, nested)
    write_outputs(figure, roles, audit, nested)
    print(f"Wrote revised Figure 1 to {FIGURE_OUTPUT}")
    print(f"Wrote traceable source package to {SOURCE_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
