"""Publication plots; numerical simulation and source data are supplied by the notebook.

Figures 1–5 and S1 reproduce the approved layouts (Figure 5 renumbers the
earlier sensitivity figure).
"""
import numpy as np
import sensitivity
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import routes

# Consistent with the main manuscript-figure palette.
INK = "#1c2b3a"
MUTED = "#536478"
LINE = "#cbd5df"
SOFT = "#f6f8fb"
BLUE = "#1768ac"     # BEC branch
BLUE_SOFT = "#eef5fc"
ORANGE = "#ba681e"   # FeNO branch
ORANGE_SOFT = "#fff6ec"
PURPLE = "#62559b"   # drug exposure/activity
PURPLE_SOFT = "#f4f1fb"
TEAL = "#237f75"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "svg.fonttype": "none",  # text remains editable in vector SVG
    "pdf.fonttype": 42,
})


def box(ax, x, y, w, h, title, lines, *, face="white", edge=LINE,
        title_color=INK, fontsize=9.7, title_size=12.0, pad=0.024):
    """Draw one concise text card in axes-fraction coordinates."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.35, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + pad, y + h - 0.062, title, ha="left", va="top",
            fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
    if lines:
        text = "\n".join(f"• {line}" for line in lines)
        ax.text(x + pad, y + h - 0.155, text, ha="left", va="top",
                fontsize=fontsize, color=INK, linespacing=1.68, zorder=3)
    return patch


def output_box(ax, x, y, w, h, title, units, *, face, edge, title_color):
    """Centered output card with deliberately generous padding."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.35, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.65, title,
            ha="center", va="center", fontsize=13.0,
            fontweight="bold", color=title_color, zorder=3)
    ax.text(x + w / 2, y + h * 0.35, units,
            ha="center", va="center", fontsize=10.4,
            color=INK, zorder=3)
    return patch


def arrow(ax, x1, y1, x2, y2, *, color=MUTED, lw=2.1, style="-|>"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
        color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=4,
        connectionstyle="arc3,rad=0",
    ))


def section_label(ax, x, label, *, color=MUTED):
    ax.text(x, 0.971, label, ha="left", va="top",
            color=color, fontsize=10, fontweight="bold", zorder=6)


def route_effect_table():
    """Read the implemented route effects; changes here follow routes.py."""
    specs = [
        ("ICS (low / medium / high)", routes.ICS(dose_category="low")),
        ("OCS", routes.OCS()),
        ("Benralizumab", routes.Benralizumab()),
        ("Mepolizumab", routes.Mepolizumab()),
        ("Depemokimab", routes.Depemokimab()),
        ("Dupilumab", routes.Dupilumab()),
        ("Tezepelumab", routes.Tezepelumab()),
    ]
    attributes = [
        "be_marrow_release_delta",
        "be_tissue_recruitment_delta",
        "be_depletion_delta",
        "feno_drive_delta",
    ]
    output = []
    for label, route in specs:
        values = [getattr(route, attr) for attr in attributes]
        # All three ICS categories use the same set of affected processes.
        if label.startswith("ICS"):
            for category in ("medium", "high"):
                variant = routes.ICS(dose_category=category)
                different = [getattr(variant, attr) for attr in attributes]
                assert [v != 0 for v in values] == [v != 0 for v in different], (
                    "ICS categories no longer share affected processes; update Figure 1."
                )
        output.append((label, values))
    return output


def create_figure_1(output_dir="manuscript_figures", show=True):
    """Two-row model architecture, with treatment effects in the manuscript table."""
    fig = plt.figure(figsize=(8.4, 8.67), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.4)
    ax.set_ylim(8.67, 0)
    ax.axis("off")

    ax.text(0.25, 0.22, "Figure 1 | Architecture of the asthma biomarker simulator",
            fontsize=15, fontweight="semibold", color=INK, va="top")
    ax.text(0.25, 0.59, "Daily time steps · route-specific exposure memory · separate BEC and FeNO dynamics",
            fontsize=11, color=MUTED, va="top")

    def heading(x, y, label):
        ax.text(x, y, label, fontsize=12.3, fontweight="bold", color=MUTED, va="top")

    def card(x, y, w, h, title, lines, face, edge, title_color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.10",
                                   facecolor=face, edgecolor=edge, linewidth=1.35, zorder=2))
        ax.text(x+0.20, y+0.15, title, fontsize=14.2, fontweight="bold",
                color=title_color, va="top", zorder=3)
        for i, line in enumerate(lines):
            ax.text(x+0.20, y+0.48+i*0.252, "• " + line, fontsize=12.5,
                    color=INK, va="top", zorder=3)

    def output(x, y, w, h, title, unit, face, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.10",
                                   facecolor=face, edgecolor=edge, linewidth=1.35, zorder=2))
        ax.text(x+w/2, y+h*0.37, title, fontsize=17, fontweight="bold", color=edge,
                ha="center", va="center", zorder=3)
        ax.text(x+w/2, y+h*0.66, unit, fontsize=13, color=INK,
                ha="center", va="center", zorder=3)

    def connect(x1, y1, x2, y2, color=INK):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                    mutation_scale=15, linewidth=1.8, color=color,
                    shrinkA=0, shrinkB=0, zorder=4))

    lx, lw = 0.25, 3.46
    rx, rw = 4.22, 3.66
    heading(lx, 0.93, "INPUTS")
    heading(rx, 0.93, "DAILY MODEL STATE")
    card(lx, 1.24, lw, 1.34, "Treatment schedule", [
        "ICS, OCS, five biologics", "Route-specific dose days", "Dosing frequency"],
        SOFT, "#b6c4d2")
    card(lx, 2.77, lw, 1.34, "Reference patient", [
        "Baseline BEC and FeNO", "Physiological rate parameters", "Current biomarker values"],
        SOFT, "#b6c4d2")
    card(rx, 1.24, rw, 2.87, "Daily state assembly", [
        "Route-specific exposure memory", "Exposure accumulation and decay", "Saturating drug activity",
        "Combined treatment modifiers", "Daily biomarker state updates"],
        PURPLE_SOFT, "#aaa0c8", PURPLE)
    connect(lx+lw+0.06, 1.91, rx-0.06, 1.91, INK)
    connect(lx+lw+0.06, 3.44, rx-0.06, 3.44, INK)

    heading(lx, 4.52, "OUTPUTS")
    heading(rx, 4.52, "BIOMARKER DYNAMICS")
    card(rx, 4.85, rw, 1.58, "BEC kinetics", ["Marrow release", "Tissue recruitment",
         "Natural death", "Drug-associated depletion"], BLUE_SOFT, BLUE, BLUE)
    card(rx, 6.62, rw, 1.34, "FeNO kinetics", ["Treatment-modified target",
         "First-order relaxation", "Shared response rate"], ORANGE_SOFT, ORANGE, ORANGE)
    output(lx, 5.05, lw, 1.18, "BEC", "cells/µL", BLUE_SOFT, BLUE)
    output(lx, 6.70, lw, 1.18, "FeNO", "ppb", ORANGE_SOFT, ORANGE)
    # The daily state branches independently into each biomarker update.
    # Route around the right edge to avoid crossing the BEC card.
    ax.plot([rx+rw/2, rx+rw/2, 8.18, 8.18], [4.11, 4.32, 4.32, 7.29],
            color=INK, linewidth=1.8, solid_capstyle="round", zorder=1)
    connect(8.18, 5.64, rx+rw+0.06, 5.64, INK)
    connect(8.18, 7.29, rx+rw+0.06, 7.29, INK)
    connect(rx-0.06, 5.64, lx+lw+0.06, 5.64, INK)
    connect(rx-0.06, 7.29, lx+lw+0.06, 7.29, INK)
    ax.text(0.25, 8.08, "Shared process effects combine multiplicatively; direct depletion is additive.",
            fontsize=11.2, color=MUTED, va="top")
    ax.text(0.25, 8.30, "Latent exposure/activity is not a measured drug or cytokine concentration.",
            fontsize=11.2, color=MUTED, va="top")
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    basename = dest / "Figure1_model_architecture_revised"
    fig.savefig(basename.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(basename.with_suffix(".svg"), facecolor="white")
    fig.savefig(basename.with_suffix(".pdf"), facecolor="white")
    print(f"Saved: {basename}.png / .svg / .pdf")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig

MODEL = "#1768ac"
OBS = "#d97718"
ALT = "#527a66"
NOTE = "#555555"


def polish(ax, xlabel="Day", ylabel=None):
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.16, lw=0.7)


def save_figure(fig, basename, output_dir):
    for suffix in ("png", "svg"):
        fig.savefig(Path(output_dir) / f"{basename}.{suffix}",
                    dpi=300, bbox_inches="tight", facecolor="white")
    print("Saved:", Path(output_dir) / f"{basename}.png", "and .svg")
    plt.show()
    plt.close(fig)




def figure2_dynamic(output_dir, ics_curves, benra_check, depe_check, dupi_check, ocs_check, SOLANA_BASELINE_BEC, SOLANA_DAY3_RATIO, SOLANA_DAY84_RATIO, SWIFT1_BASELINE_BEC, SWIFT1_WEEK2_RATIO, SWIFT1_WEEK52_RATIO, QUEST_WEEK4_BEC, QUEST_WEEK52_BEC, OCS_BEC_TARGET_RATIO, OCS_FENO_TARGET_RATIO, REFERENCE_BEC, REFERENCE_FENO, OCS_COURSE_DAYS, *, fenotype_day14_feno):
    """Illustrative response scenarios and known structural discrepancy."""
    fig2, axes = plt.subplots(3, 2, figsize=(10.6, 12.5))
    fig2.subplots_adjust(left=0.105, right=0.98, top=0.90, bottom=0.12, wspace=0.29, hspace=0.55)

    # A: ICS FeNO, treated for 56 days and then withdrawn, using the FENOtype
    # calibration baseline and the two day-14 fitting targets.
    ax = axes[0, 0]
    for category, label, style in (("low", "Low-dose ICS", "-"),
                                    ("medium", "Medium/high ICS*", "--")):
        f = ics_curves[category]
        ax.plot(np.arange(len(f)), f, lw=2, ls=style, label=label)
    ax.scatter([14, 14], [fenotype_day14_feno["low"], fenotype_day14_feno["medium"]],
               marker="s", color=OBS, s=42, label="Calibration", zorder=5)
    ax.axvline(56, ls=":", color=NOTE)
    ax.set_title("A  ICS: FeNO onset and\nwithdrawal")
    polish(ax, ylabel="FeNO (ppb)")
    ax.legend(fontsize=12, loc="center", bbox_to_anchor=(0.40, 0.72))

    # B: repeated-dose benralizumab; day 3 used for fitting, day 84 is a
    # within-SOLANA consistency check (not independent validation).
    ax = axes[0, 1]
    b = np.asarray(benra_check["repeated"], dtype=float)
    ax.plot(np.arange(len(b)), b, color=MODEL, lw=2, label="Model")
    ax.scatter([3], [SOLANA_BASELINE_BEC * SOLANA_DAY3_RATIO],
               marker="s", color=OBS, s=42, label="Calibration")
    ax.scatter([84], [SOLANA_BASELINE_BEC * SOLANA_DAY84_RATIO],
               marker="D", color=ALT, s=42, label="Within-study check")
    for d in (0, 28, 56):
        ax.axvline(d, ls=":", color=NOTE, alpha=.3)
    ax.set_title("B  Benralizumab: rapid\nBEC depletion")
    polish(ax, ylabel="BEC (cells/µL)")
    ax.legend(fontsize=12, loc="best")

    # C: depemokimab twice-yearly; early response is a same-study check and
    # SWIFT-1 week 52 was a fitting target.
    ax = axes[1, 0]
    b = np.asarray(depe_check[0], dtype=float)
    ax.plot(np.arange(len(b)), b, color=MODEL, lw=2, label="Model")
    ax.scatter([14], [SWIFT1_BASELINE_BEC * SWIFT1_WEEK2_RATIO],
               marker="D", color=ALT, s=42, label="Within-study check")
    ax.scatter([364], [SWIFT1_BASELINE_BEC * SWIFT1_WEEK52_RATIO],
               marker="s", color=OBS, s=42, label="Calibration")
    for d in (0, 182):
        ax.axvline(d, ls=":", color=NOTE, alpha=.3)
    ax.set_title("C  Depemokimab: sustained\nBEC reduction")
    polish(ax, ylabel="BEC (cells/µL)")
    ax.legend(fontsize=12, loc="best")

    # D: show the known failure to reproduce QUEST week-52 return toward baseline.
    ax = axes[1, 1]
    b = np.asarray(dupi_check[0], dtype=float)
    ax.plot(np.arange(len(b)), b, color=MODEL, lw=2, label="Model")
    ax.scatter([28], [QUEST_WEEK4_BEC], marker="s", color=OBS, s=42,
               label="Calibration")
    ax.scatter([364], [QUEST_WEEK52_BEC], marker="D", color=ALT, s=48,
               label="Within-study check")
    ax.set_title("D  Dupilumab: long-term\nBEC mismatch")
    polish(ax, ylabel="BEC (cells/µL)")
    ax.legend(fontsize=12, loc="best")

    # E/F: a ten-day oral corticosteroid course and recovery.
    for ax, values, target, label, panel in (
            (axes[2, 0], ocs_check[0], OCS_BEC_TARGET_RATIO * REFERENCE_BEC,
             "BEC (cells/µL)", "E  OCS: BEC suppression\nand recovery"),
            (axes[2, 1], ocs_check[1], OCS_FENO_TARGET_RATIO * REFERENCE_FENO,
             "FeNO (ppb)", "F  OCS: FeNO suppression\nand recovery")):
        values = np.asarray(values, dtype=float)
        ax.plot(np.arange(len(values)), values, color=MODEL, lw=2, label="Model")
        ax.scatter([OCS_COURSE_DAYS], [target], marker="s", s=42,
                   color=OBS, label="Calibration")
        ax.axvline(OCS_COURSE_DAYS, ls=":", color=NOTE, label="Course end")
        ax.set_title(panel)
        polish(ax, ylabel=label)
        ax.legend(fontsize=12, loc="best")

    for ax in axes.flat:
        ax.title.set_fontsize(14)
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.tick_params(labelsize=12)
    fig2.suptitle("Figure 2 | Treatment-specific BEC and FeNO dynamics", fontsize=15, y=0.98)
    fig2.text(0.5, 0.035,
              "Illustrative reference trajectories; fitting targets and within-study checks are marked separately.\n"
              "*Medium/high ICS share an assumed FeNO-effect coefficient.",
              ha="center", fontsize=12, color=NOTE)
    save_figure(fig2, "Figure2_dynamic_responses", output_dir)

def figure3_external(output_dir, ics_primary_checkpoints, primary_curves):
    """Compare continued-ICS predictions with seven source checkpoints."""
    external = ics_primary_checkpoints.copy()
    if len(external) != 7:
        raise ValueError(f'Expected seven continued-ICS external checkpoints, found {len(external)}')

    fig3, axs = plt.subplots(2, 2, figsize=(11.6, 9.5))
    fig3.subplots_adjust(left=0.105, right=0.895, top=0.83, bottom=0.17, wspace=0.58, hspace=0.50)


    def external_panel(ax, study, biomarker, normalized_trajectory, title):
        group = external.loc[(external['Study'] == study) &
                             (external['Biomarker'] == biomarker)].copy()
        if group.empty:
            raise ValueError(f'Missing continued-ICS comparison: {study}/{biomarker}')

        series = np.asarray(normalized_trajectory, dtype=float)
        if series.ndim != 1 or len(series) < 365 or not np.isfinite(series).all():
            raise ValueError(f'Invalid model trajectory for {study}/{biomarker}')
        if not np.isclose(series[0], 1.0, atol=1e-8, rtol=0):
            raise AssertionError(f'Expected normalized treatment-onset baseline: {study}/{biomarker}')

        baseline = float(group['Observed_study_baseline'].iloc[0])
        if baseline <= 0 or not np.allclose(group['Observed_study_baseline'], baseline):
            raise ValueError(f'Invalid or inconsistent study baselines for {study}/{biomarker}')

        # The model curve is from the explicitly continued-ICS simulation, not
        # from the original single-route dashboard trajectory.
        ax.plot(np.arange(len(series)) / 7, series, color=MODEL, lw=2,
                label='Model (continued ICS)')
        for checkpoint in group.itertuples():
            day = int(checkpoint.Day)
            predicted = float(series[day])
            if not np.isclose(predicted, checkpoint.Continued_ICS_model_ratio,
                              atol=1e-10, rtol=0):
                raise AssertionError('Curve/checkpoint disagreement: ' + checkpoint.Checkpoint)
        ax.scatter(group['Day']/7, group['Published_ratio'], s=68, marker='o',
                   facecolor=OBS, edgecolor='white', linewidth=0.8,
                   label='Published', zorder=5)

        ax.set_title(title, fontsize=14, pad=10)
        polish(ax, xlabel='Weeks after biologic initiation',
               ylabel='Fraction of study baseline')
        ax.set_xlim(-1, 54)
        ax.set_ylim(bottom=0)

        # The second y-axis is a baseline conversion of the SAME normalized data.
        unit = 'cells/µL' if biomarker == 'BEC' else 'ppb'
        right = ax.secondary_yaxis('right', functions=(
            lambda ratio, b=baseline: ratio * b,
            lambda absolute, b=baseline: absolute / b,
        ))
        right.set_ylabel(f'{biomarker} ({unit})', fontsize=13, labelpad=6)
        right.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        right.tick_params(axis='y', labelsize=12, pad=4)

        category = group['Assumed_ICS_category'].iloc[0]
        note_y = 0.48 if study in ("Chinese phase III mepolizumab", "SWIFT-2") else 0.035
        ax.text(0.035, note_y,
                f'Baseline: {baseline:g} {unit}\n{category.capitalize()}-dose ICS (scenario)',
                transform=ax.transAxes, ha='left', va='bottom', fontsize=11.5,
                color=NOTE,
                bbox={'facecolor':'white','edgecolor':'none','alpha':0.84,'pad':1.2})
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.tick_params(labelsize=12)


    external_panel(axs[0, 0], 'Chinese phase III mepolizumab', 'BEC',
                   primary_curves['Chinese phase III mepolizumab']['BEC'],
                   'A  Mepolizumab:\nChinese phase III (BEC)')
    external_panel(axs[0, 1], 'SWIFT-2', 'BEC',
                   primary_curves['SWIFT-2']['BEC'],
                   'B  Depemokimab:\nSWIFT-2 (BEC)')
    external_panel(axs[1, 0], 'PATHWAY', 'BEC',
                   primary_curves['PATHWAY']['BEC'],
                   'C  Tezepelumab:\nPATHWAY (BEC)')
    external_panel(axs[1, 1], 'PATHWAY', 'FeNO',
                   primary_curves['PATHWAY']['FeNO'],
                   'D  Tezepelumab:\nPATHWAY (FeNO)')

    fig3.suptitle('Figure 3 | Comparisons with independent-study checkpoints', fontsize=15, y=0.98)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig3.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.945),
                ncol=2, fontsize=12, frameon=False)
    fig3.text(0.5, 0.045,
              'Study-specific baselines, explicit continued ICS after a 112-day run-in.\n'
              'Chinese BEC: geometric means; PATHWAY: arithmetic means; '
              'SWIFT-2: within-arm reduction-derived ratio.\n'
              'ICS categories are representative scenarios; comparisons are descriptive.',
              ha='center', fontsize=12, color=NOTE)

    save_figure(fig3, 'Figure3_external_checks', output_dir)

def figure5_sensitivity(output_dir, results):
    """Plot the original local sensitivity examples, without recomputation/refitting."""
    PARAMETER_LABELS = {
        "patient.feno_response_rate": "FeNO response rate",
        "patient.bec_total_turnover": "BEC turnover rate",
        "patient.bec_recruitment_fraction": "BEC recruitment fraction",

        "ICS.feno_drive_delta": "ICS-induced FeNO\nsuppression",
        "ICS.be_marrow_release_delta": "ICS marrow-release suppression",
        "ICS.exposure_decay_rate": "ICS exposure\ndecay rate",
        "ICS.trigger_exposure": "ICS exposure\nper dose",

        "Depemokimab.exposure_decay_rate": "Drug exposure\ndecay rate",
        "Depemokimab.be_marrow_release_delta": "Marrow-release\nsuppression",
        "Depemokimab.trigger_exposure": "Drug exposure\nper dose",
    }


    def parameter_label(key):
        """Return a publication-friendly parameter label."""
        if key in PARAMETER_LABELS:
            return PARAMETER_LABELS[key]

        owner, _, name = key.partition(".")

        generic = {
            "feno_response_rate": "FeNO response rate",
            "bec_total_turnover": "BEC turnover rate",
            "bec_recruitment_fraction": "BEC recruitment fraction",
            "exposure_decay_rate": "Drug exposure\ndecay rate",
            "trigger_exposure": "Drug exposure\nper dose",
            "be_marrow_release_delta": "Marrow-release effect",
            "be_tissue_recruitment_delta": "Tissue recruitment effect",
            "be_depletion_delta": "Eosinophil depletion effect",
            "feno_drive_delta": "FeNO suppression",
        }

        label = generic.get(name, name.replace("_", " "))

        if owner in ("patient", "ICS", "Depemokimab"):
            return label

        return f"{owner}: {label}"


    # Figure layout

    fig4 = plt.figure(figsize=(11.6, 10.3), facecolor="white")

    grid4 = fig4.add_gridspec(
        2, 2,
        left=0.10,
        right=0.98,
        top=0.87,
        bottom=0.25,
        width_ratios=[1.0, 1.0],
        wspace=0.67,
        hspace=0.65,
    )

    axs = np.array([
        [fig4.add_subplot(grid4[i, j]) for j in range(2)]
        for i in range(2)
    ], dtype=object)


    # Sensitivity-band panel

    def band_panel(ax, result, parameter, biomarker, title):

        t = np.asarray(result.reference.day)

        reference = np.asarray(
            result.reference.measure(biomarker),
            dtype=float
        )

        curves = [reference]

        for side, ls in (
            ("lower", "--"),
            ("upper", ":"),
        ):

            varied = result.variants.get((parameter, side))

            if varied is not None:

                y = np.asarray(
                    varied.measure(biomarker),
                    dtype=float
                )

                curves.append(y)

                ax.plot(
                    t, y,
                    ls=ls,
                    lw=1.2,
                    color=ALT,
                    alpha=0.9,
                    label=f"{side.capitalize()} tested value"
                )

        if len(curves) < 2:
            raise ValueError(
                f"No usable sensitivity bounds for {parameter}"
            )

        # Pointwise envelope of reference and valid perturbations
        envelope = np.vstack(curves)

        ax.fill_between(
            t,
            envelope.min(axis=0),
            envelope.max(axis=0),
            color=MODEL,
            alpha=0.18,
            label="Sensitivity band"
        )

        ax.plot(
            t, reference,
            color=MODEL,
            lw=2.2,
            label="Reference"
        )

        ax.set_title(
            title + "\n" + parameter_label(parameter).replace("\n", " "),
            fontsize=14,
            pad=10
        )

        polish(
            ax,
            xlabel="Days after treatment start",
            ylabel=(
                "FeNO (ppb)"
                if biomarker == "FeNO"
                else "BEC (cells/µL)"
            )
        )

        ax.legend(
            fontsize=12,
            loc="best",
            frameon=False
        )

        # Explicitly mark missing/infeasible bounds
        invalid = [
            side
            for side in ("lower", "upper")
            if (parameter, side) not in result.variants
        ]

        if invalid:
            ax.text(
                0.98, 0.02,
                "One-sided: " + ", ".join(invalid) + " bound excluded",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=11
            )


    # Tornado plot panel

    def tornado_panel(
        ax,
        result,
        biomarker,
        day,
        title,
        top_n=6,
    ):

        table = sensitivity.tornado_effect_table(
            result,
            biomarker,
            endpoint_day=day,
            min_effect_pp=0.01
        )

        table = (
            table.loc[table["informative"]]
            .head(top_n)
            .iloc[::-1]
        )

        if table.empty:

            ax.text(
                0.5, 0.5,
                "No effects above plotting threshold",
                transform=ax.transAxes,
                ha="center",
                va="center"
            )

        else:

            for i, row in enumerate(table.itertuples()):

                # Hatching identifies exploratory mathematical tests
                # rather than literature-informed bounds.
                style = dict(
                    hatch="///" if row.evidence == "M" else "",
                    edgecolor=(
                        "#444444"
                        if row.evidence == "M"
                        else "none"
                    ),
                    linewidth=0.35
                )

                if np.isfinite(row.lower_effect_pp):

                    ax.barh(
                        i - 0.18,
                        row.lower_effect_pp,
                        height=0.32,
                        color=MODEL,
                        **style
                    )

                if np.isfinite(row.upper_effect_pp):

                    ax.barh(
                        i + 0.18,
                        row.upper_effect_pp,
                        height=0.32,
                        color=OBS,
                        **style
                    )

            # Human-readable labels without evidence-code suffixes
            ax.set_yticks(
                range(len(table)),
                [
                    parameter_label(row.parameter)
                    for row in table.itertuples()
                ]
            )

        ax.axvline(
            0,
            color=NOTE,
            lw=0.9
        )

        ax.set_title(
            title,
            fontsize=14,
            pad=10
        )

        polish(
            ax,
            xlabel="Change from reference (pp of baseline)"
        )

        ax.tick_params(
            axis="y",
            labelsize=11.5
        )


    # Select existing sensitivity results

    ics_sens = results["ICS low"]
    depe_sens = results["Depemokimab"]


    # Panel A: ICS FeNO response kinetics
    band_panel(
        axs[0, 0],
        ics_sens,
        "patient.feno_response_rate",
        "FeNO",
        "A  ICS: FeNO response kinetics"
    )


    # Panel B: ICS day-7 tornado
    tornado_panel(
        axs[0, 1],
        ics_sens,
        "FeNO",
        7,
        "B  ICS: parameter sensitivity\nat day 7"
    )


    # Panel C: Depemokimab exposure persistence
    band_panel(
        axs[1, 0],
        depe_sens,
        "Depemokimab.exposure_decay_rate",
        "BEC",
        "C  Depemokimab: exposure persistence"
    )


    # Panel D: Depemokimab day-182 tornado
    tornado_panel(
        axs[1, 1],
        depe_sens,
        "BEC",
        182,
        "D  Depemokimab: sensitivity\nat day 182"
    )


    for ax in axs.flat:
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.tick_params(axis="x", labelsize=12)
    for ax in axs[:, 0]:
        ax.tick_params(axis="y", labelsize=12)

    # Shared title and explanatory legend

    fig4.suptitle(
        "Figure 5 | Deterministic one-at-a-time sensitivity",
        fontsize=15,
        y=0.972
    )

    fig4.legend(
        handles=[
            Patch(
                facecolor=MODEL,
                label="Lower tested parameter value"
            ),
            Patch(
                facecolor=OBS,
                label="Upper tested parameter value"
            ),
            Patch(
                facecolor="white",
                hatch="///",
                edgecolor=NOTE,
                label="Exploratory mathematical ±10%"
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.155),
        ncol=3,
        fontsize=11.5,
        frameon=False
    )


    # Explanations of the bounds actually used in this figure

    fig4.text(
        0.5, 0.123,
        "Unhatched bars: literature-informed kinetic ranges "
        "or limits derived from published clinical responses.",
        ha="center",
        va="center",
        fontsize=11.5,
        color=NOTE
    )

    fig4.text(
        0.5, 0.083,
        "FeNO response and depemokimab exposure decay use kinetic ranges; "
        "ICS FeNO suppression uses response-derived limits.",
        ha="center",
        va="center",
        fontsize=11.5,
        color=NOTE
    )

    fig4.text(
        0.5, 0.043,
        "Shaded bands are deterministic, not confidence intervals. "
        "One parameter varied at a time; no refitting.",
        ha="center",
        va="center",
        fontsize=11.5,
        color=NOTE
    )


    # Save publication figure

    save_figure(
        fig4,
        "Figure5_sensitivity", output_dir
    )


def plot_comet(dat, observations, curves, traj, output, *, baseline_bec, nominal_trough):
    """Regenerate Figure 4 and Supplementary Figure S1 from experiment outputs."""
    out = Path(output)
    day = dat.day.to_numpy()
    obs = observations.query("arm == 'stop'").sort_values('day')
    idx = obs.day.to_numpy()
    observed = obs.published_LS_mean_BEC_cells_uL.to_numpy()
    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    ax.plot(day / 7, curves.nominal_simulator, label='Simulator', lw=2.2)
    ax.plot(day / 7, curves.nominal_delayed, '--', label='Delayed COSMOS')
    ax.plot(day / 7, curves.nominal_gradual, ':', label='Gradual COSMOS')
    ax.plot(day / 7, curves.nominal_immediate, '-.', label='Immediate recovery')
    ax.scatter(idx / 7, observed, c='black', s=24, label='COMET visits', zorder=4)
    ax.scatter([0], [baseline_bec], c='black', s=24, zorder=4)
    ax.set(xlabel='Weeks after randomization', ylabel='BEC (cells/µL)',
           xlim=(-0.7, 53), ylim=(0, 400))
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.suptitle('Figure 4 | BEC recovery after mepolizumab withdrawal', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out / 'Figure_4_COMET.png', dpi=300)
    fig.savefig(out / 'Figure_4_COMET.svg')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    for col in traj.columns[1:]:
        if col.startswith('trough_'):
            ax.plot(day / 7, traj[col], label=col.split('_')[1],
                    lw=2.3 if col == f'trough_{nominal_trough:.2f}' else 1.3)
    ax.scatter(idx / 7, observed, c='black', s=24, label='COMET visits', zorder=4)
    ax.set(xlabel='Weeks after randomization', ylabel='BEC (cells/µL)',
           xlim=(-0.7, 53), ylim=(0, 400))
    ax.legend(title='Trough convention', frameon=False, ncol=2, fontsize=8)
    fig.suptitle('Figure S1 | Calibration-equivalent BEC recovery', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out / 'Figure_S1_calibration_equivalent.png', dpi=300)
    fig.savefig(out / 'Figure_S1_calibration_equivalent.svg')
    plt.close(fig)
