"""
Plotting helpers for entanglement entropy results:

  - fit_area_law:            fit S(n) = a*n + b*log(n) + c
  - plot_convergence:        S vs x (N or a quantum-number cutoff) for
                              several n_b, on one axes
  - plot_convergence_pair:   the two-panel convergence figure (vs N, vs
                              quantum-number), matching the original
                              scripts' layout
  - plot_final_result:       the two-panel "final result" figure: S(n_b)
                              with its area-law fit, plus the isolated
                              log term
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def _area_law_func(n, a, b, c):
    return a * n + b * np.log(n) + c


def fit_area_law(n_values, S_values):
    """Fit S(n) = a*n + b*log(n) + c (area-law + universal log term +
    constant). Returns (popt, pcov, func) where func(n, *popt) evaluates
    the fit."""
    popt, pcov = curve_fit(_area_law_func, n_values, S_values)
    return popt, pcov, _area_law_func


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


def plot_final_result(n_values, S_values, fit=True, figsize=(14, 6)):
    """Two-panel figure: (a) S(n) with a scatter of the data and, if
    fit=True, the a*n + b*log(n) + c fit overlaid; (b) the isolated
    b*log(n) universal term. Returns (fig, axs, popt) -- popt is None if
    fit=False."""
    n_values = np.asarray(n_values, dtype=float)
    S_values = np.asarray(S_values, dtype=float)

    fig, axs = plt.subplots(1, 2, figsize=figsize)
    for ax, label in zip(axs, ['(a)', '(b)']):
        _label_panel(ax, label)

    axs[0].scatter(n_values, S_values, s=10, alpha=0.5, label='data')
    axs[0].set_xlabel('$n$')
    axs[0].set_ylabel('$S$')
    axs[0].grid(True)

    popt = None
    if fit:
        popt, pcov, func = fit_area_law(n_values, S_values)
        axs[0].plot(n_values, func(n_values, *popt), 'r-', label='Fitted curve')
        print("Optimal parameters: a=%5.3f, b=%5.3f, c=%5.3f" % tuple(popt))

        axs[1].scatter(n_values, popt[1] * np.log(n_values), s=10, alpha=0.5, label='data')
        axs[1].set_xlabel('$n$')
        axs[1].set_ylabel(r'$\Delta S_{\log}$')
        axs[1].legend()
        axs[1].grid(True)
    else:
        axs[1].axis('off')

    axs[0].legend()
    plt.tight_layout()
    return fig, axs, popt
