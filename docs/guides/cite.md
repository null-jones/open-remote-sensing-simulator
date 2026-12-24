# Cite ORSS

**At the end:** you have a reference for your paper or report, and you know what else to cite.

ORSS is written by the ORSS contributors. Its citation file is [`CITATION.cff`](../../CITATION.cff); GitHub shows it behind **Cite this repository**.

```bibtex
@software{orss,
  author = {{The ORSS contributors}},
  title  = {Open Remote Sensing Simulator (ORSS)},
  url    = {https://github.com/null-jones/open-remote-sensing-simulator},
  year   = {2026}
}
```

Say which version you used, so that others can repeat your work. `orss --version` prints it. From a source copy, also give the commit, which `git rev-parse --short HEAD` prints.

## The data in your picture

A picture made with ORSS also uses measured spectra, sunlight, gas lines and 3D models by other people. Each run writes `ATTRIBUTION.md` beside its results: cite what it lists, as its licences ask. For training sets, see [Licence and credit](datasets.md#licence-and-credit).

**Next:** [Remove ORSS or free disk space](remove.md)
