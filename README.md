# Entanglement Entropy in Scalar Field Theories
A Python package for the numerical calculation of entanglement entropy in discretized quantum fields in their vacuum state. The package provides multiple computational approaches, including covariance-matrix and block-decomposition-based methods, alongside a collection of lattice models for free scalar fields in different geometries.

Designed with modularity and extensibility in mind, it allows users to readily combine existing methods and lattice models, as well as implement their own.

## Motivation for the package
The works of Bombelli et al. (1986) and Srednicki (1993) made groundbreaking contributions to establishing what is now known as the area law of entanglement entropy. Furthermore, they introduced intuitive computational frameworks for calculating entanglement entropy in quantum field theories, particularly for free scalar fields. Subsequent work by Casini and Huerta further systematized these approaches, highlighting how entanglement entropy can be expressed in terms of two-point correlation functions (propagators), while also investigating universal subleading contributions and their dependence on spatial geometry. 

My master's thesis (M. Hakvoort, 2024), while originally being more analytical in nature, came to rely strongly on the computational approaches discussed in the mentioned papers. However, to the best of my knowledge, none of the codebases are publicly available, and the few accessible related snippets are written solely for Mathematica.This package therefore aims to make approaches based on these formalisms accessible in Python for free scalar fields, providing a modular and extensible computational framework in which *both* different methods can be readily implemented, run and compared for various lattices, including the option of adding novel theories without too much effort. In short, it implements several lattices and the following methods:
1. A block-decomposition style method adhering to the derivation from Srednicki (1993);
2. Several permitted computational routes under the covariance-matrix based method sketched by Cassini & Huerta.

The methods are designed to accept drop-in lattices (i.e. discretized scalar fields) meeting the criteria mentioned in the docs and tutorial. Examples can be found in the documentation and tutorial notebook, as well as how to extend the package by introducing new lattices and computational methods.


## What the software provides
The main functionality of this package can be divided into *four* distinct modules:
- Lattice models of free scalar fields in one, two, and three spatial dimensions computing the coupling matrix and/or correlators required to compute the entanglement entropy.
- Block-decomposition and covariance-matrix based entropy calculations where supported by the lattice representation.
- Region-size sweeps, (automated) lattice-size and quantum-number convergence checks, and bounded automatic cutoff selection.
- Dimension-specific area-law fitting and plotting helpers.

The [tutorial notebook](tutorial/tutorial.ipynb) walks through the package workflows with simple, runnable examples. The [documentation](docs/index.md) describes the overall architecture, numerical implementation, APIs, and development procedures. Note that the tutorial notebook should provide enough context for a quick start.

## Installation

### Dependencies
The package requires:
- Python (>= 3.10)
- NumPy (>= 1.21)
- SciPy (>= 1.8)
- Matplotlib (>= 3.5)

### User installation
If you already have working installations of NumPy and SciPy, just install the package using `pip`:
```bash
pip install git+https://github.com/mikehak98/Entanglement-Entropy
```
Running the tutorial notebook requires Jupyter to be installed as well.

A more detailed installation instruction can be found in the documentation. 

## Development
Detailed guidelines for development, contributing and testing can be found in the documentation.

**Please note**: This package originated from my Master's thesis, 
and my research interests have since shifted towards other areas. 
Consequently, active development is currently limited. Nevertheless, 
if you have an idea for a useful extension, would like to contribute 
another method or lattice type, or are interested in expanding the 
package in any other way, please [get in touch](mailto:mikehakvoort@gmail.com) 
before opening a PR!

## Citation
In case you use decide to this package in a scientific publication (either for research or visualisation purposes), please consider citing the thesis this work was based on
```bibtex
@mastersthesis{hakvoort2024entanglement,
  title  = {Entanglement Entropy of Analogue Black Holes},
  author = {Hakvoort, Mike},
  school = {Utrecht University},
  year   = {2024}
}
```
**including** the publication from which the used computational method was extracted (see the start of this file).

## License

This project is licensed under the GNU General Public License v3.0
or later (GPL-3.0-or-later). See [LICENSE](LICENSE) for details.
