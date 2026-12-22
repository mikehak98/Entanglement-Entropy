# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Plotting helpers for entanglement entropy results:

  - plot_convergence:        S vs x (N or a quantum-number cutoff) for
                              several n_b, on one axes
  - plot_convergence_pair:   the two-panel convergence figure (vs N, vs
                              quantum-number)
  - plot_final_result:       S(n_b) with the full area-law fit overlaid
  - plot_entropy_vs_n_b:     plot one or more entropy curves versus n_b
"""

import numpy as np
import matplotlib.pyplot as plt
from utils.area_law_fits import add_area_law_fit

def _label_panel(ax, label):
    ax.text(-0.1, 1.1, label, transform=ax.transAxes, fontsize=16,
             fontweight='bold', va='top', ha='right')


def plot_convergence(results, n_b_values, x_values, xlabel, title=None, ax=None, cutoff=None):
    """results: {x: {n_b: S}} as returned by convergence.convergence_in_N or
    convergence.convergence_in_qn. Plots S vs x for each n_b as its own line.

    cutoff, if given (e.g. the overall_cutoff returned by
    convergence.suggest_N_cutoff / suggest_qn_cutoff), is marked as a
    vertical dashed line."""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 6))

    x_values = list(x_values)
    for n_b in n_b_values:
        y = [results[x][n_b] for x in x_values]
        ax.plot(x_values, y, label=f'n_b = {n_b}')

    if cutoff is not None:
        ax.axvline(cutoff, color='k', linestyle='--', alpha=0.6,
                    label=f'suggested cutoff = {cutoff}')

    ax.set_xlabel(f'${xlabel}$')
    ax.set_ylabel('$S$')
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True)

    if own_fig:
        plt.tight_layout()
    return ax


def plot_convergence_pair(results_N, N_range, n_b_values_N,
                           results_qn, qn_range, n_b_values_qn,
                           N_label='N', qn_label='m', figsize=(14, 6),
                           N_cutoff=None, qn_cutoff=None):
    """Two-panel figure: (a) S vs N (checks lattice-size truncation),
    (b) per-mode S vs quantum number (checks quantum-number cutoff),
    matching the layout of the original convergence scripts.

    N_cutoff / qn_cutoff, if given, are marked as vertical dashed lines
    on the respective panel (see convergence.suggest_N_cutoff /
    suggest_qn_cutoff)."""
    fig, axs = plt.subplots(1, 2, figsize=figsize)

    for ax, label in zip(axs, ['(a)', '(b)']):
        _label_panel(ax, label)

    plot_convergence(results_N, n_b_values_N, N_range, xlabel=N_label,
                      title=f'Von Neumann entropy vs {N_label}', ax=axs[0],
                      cutoff=N_cutoff)
    plot_convergence(results_qn, n_b_values_qn, qn_range, xlabel=qn_label,
                      title=f'Per-mode entropy vs {qn_label} (cutoff check)', ax=axs[1],
                      cutoff=qn_cutoff)

    plt.tight_layout()
    return fig, axs


def plot_final_result(n_values, S_values, *, lattice, fit=True, figsize=(8, 6)):
    """Plot S(n_b) and, when requested, overlay the complete area-law fit.

    Returns ``(fig, ax, coefficients)``; coefficients is None if fit=False.
    """
    n_values = np.asarray(n_values, dtype=float)
    S_values = np.asarray(S_values, dtype=float)

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(n_values, S_values, s=10, alpha=0.5, label='data')
    ax.set_xlabel('$n_b$')
    ax.set_ylabel('$S$')
    ax.grid(True)

    coefficients = None
    if fit:
        coefficients, _ = add_area_law_fit(
            ax, n_values, S_values, lattice, label="Area-law fit"
        )

    ax.legend()
    plt.tight_layout()
    return fig, ax, coefficients


def plot_entropy_vs_n_b(n_b_values, series, title=None, figsize=(8, 6), ax=None):
    """Plot one or more S(n_b) curves.

    ``series`` maps legend labels to entropy sequences aligned with
    ``n_b_values``. Returns ``(fig, ax)`` when creating a figure, or
    ``(None, ax)`` when an axes is supplied.
    """
    n_b_values = list(n_b_values)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = None

    for label, entropy_values in series.items():
        values = np.asarray(entropy_values, dtype=float)
        if len(values) != len(n_b_values):
            raise ValueError(
                f"Series {label!r} has {len(values)} values for "
                f"{len(n_b_values)} n_b values."
            )
        ax.plot(n_b_values, values, marker='o', label=label)

    ax.set_xlabel(r'$n_b$')
    ax.set_ylabel('$S$')
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if series:
        ax.legend()
    if own_fig:
        fig.tight_layout()
    return fig, ax
