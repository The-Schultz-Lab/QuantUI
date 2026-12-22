"""Test doubles for Quantum ESPRESSO: a QEXSD XML writer and a fake pw.x.

The fake pw.x is a small Python script that reads the ``-in`` file, writes a
plausible ``tmp/quantui.save/data-file-schema.xml`` for the requested step and
prints ``JOB DONE``, so the whole SCF → bands → DOS workflow runs in CI
without Quantum ESPRESSO installed.
"""

from __future__ import annotations

import os
import stat
import sys
import textwrap
from pathlib import Path
from typing import List, Optional, Sequence

# Model band structure (Hartree), used by both the XML writer tests and the
# fake pw.x: an insulator with 8 electrons (4 valence bands) and an indirect
# gap — valence top at the first k-point, conduction bottom at 80 % of the list.
XML_TEMPLATE_HEAD = """<?xml version="1.0" encoding="UTF-8"?>
<qes:espresso xmlns:qes="http://www.quantum-espresso.org/ns/qes/qes-1.0">
  <general_info><creator NAME="PWSCF" VERSION="{version}">XML file</creator></general_info>
  <input><control_variables><calculation>{calculation}</calculation></control_variables></input>
  <output>
    <convergence_info><scf_conv>
      <convergence_achieved>{converged}</convergence_achieved>
      <n_scf_steps>{steps}</n_scf_steps>
      <scf_error>1.0E-10</scf_error>
    </scf_conv></convergence_info>
    <atomic_structure nat="2" alat="10.26">
    </atomic_structure>
    <dft><functional>PBE</functional></dft>
    <magnetization><lsda>{lsda}</lsda><total>{total_mag}</total><absolute>{abs_mag}</absolute></magnetization>
    <total_energy><etot>{etot}</etot></total_energy>
    <band_structure>
      <lsda>{lsda}</lsda>
      <noncolin>false</noncolin>
      <spinorbit>false</spinorbit>
      {nbnd_tags}
      <nelec>{nelec}</nelec>
      {fermi_tag}
      <nks>{nks}</nks>
      <occupations_kind>smearing</occupations_kind>
"""

XML_TEMPLATE_TAIL = """    </band_structure>
  </output>
</qes:espresso>
"""


def model_eigenvalues(nk: int, nbnd: int) -> List[List[float]]:
    """Insulator: 4 valence bands, indirect gap ≈ 0.1 Ha."""
    rows = []
    for i in range(nk):
        t = i / max(nk - 1, 1)
        row = []
        for b in range(nbnd):
            if b < 4:
                row.append(-0.5 + 0.1 * b - 0.05 * t)  # top valence at t=0
            else:
                row.append(0.0 + 0.05 * (b - 4) + 0.05 * (t - 0.8) ** 2)
        rows.append(row)
    return rows


def make_qe_xml(
    eigen_ha: Sequence[Sequence[Sequence[float]]],
    *,
    weights: Optional[Sequence[float]] = None,
    nelec: float = 8.0,
    fermi_ha: Optional[float] = -0.02,
    etot: float = -15.8,
    converged: bool = True,
    calculation: str = "scf",
    total_mag: float = 0.0,
    version: str = "7.5",
) -> str:
    """QEXSD-shaped XML for eigenvalues ``eigen_ha[spin][k][band]`` (Hartree)."""
    lsda = len(eigen_ha) == 2
    nk = len(eigen_ha[0])
    nbnd = len(eigen_ha[0][0])
    w = list(weights) if weights is not None else [2.0 / nk] * nk
    if lsda:
        nbnd_tags = f"<nbnd_up>{nbnd}</nbnd_up><nbnd_dw>{nbnd}</nbnd_dw>"
    else:
        nbnd_tags = f"<nbnd>{nbnd}</nbnd>"
    head = XML_TEMPLATE_HEAD.format(
        version=version,
        calculation=calculation,
        converged="true" if converged else "false",
        steps=7,
        lsda="true" if lsda else "false",
        total_mag=total_mag,
        abs_mag=abs(total_mag),
        etot=etot,
        nbnd_tags=nbnd_tags,
        nelec=nelec,
        fermi_tag=(
            "" if fermi_ha is None else f"<fermi_energy>{fermi_ha}</fermi_energy>"
        ),
        nks=nk,
    )
    body = []
    for ik in range(nk):
        vals = list(eigen_ha[0][ik]) + (list(eigen_ha[1][ik]) if lsda else [])
        body.append(
            f'      <ks_energies><k_point weight="{w[ik]}">{ik * 0.01} 0.0 0.0</k_point>'
            f"<npw>100</npw>"
            f'<eigenvalues size="{len(vals)}">{" ".join(repr(v) for v in vals)}</eigenvalues>'
            f"</ks_energies>\n"
        )
    return head + "".join(body) + XML_TEMPLATE_TAIL


FAKE_PW_SCRIPT = """\
import re, sys, pathlib
sys.path.insert(0, {tests_dir!r})
from periodic_fakes import make_qe_xml, model_eigenvalues

args = sys.argv[1:]
inp = pathlib.Path(args[args.index("-in") + 1]).read_text()
mode = {mode!r}
if mode == "error":
    print(" %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
    print("     Error in routine readpp (1):")
    print("     file Xx.UPF not found")
    print(" %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
    sys.exit(1)
if mode in ("diagfail", "notconv") and "calculation = 'scf'" not in inp and "'cg'" not in inp:
    print(" %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
    if mode == "diagfail":
        print("     Error in routine cdiaghg (32):")
        print("     S matrix not positive definite")
    else:
        print("     Error in routine c_bands (1):")
        print("     too many bands are not converged")
    print(" %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
    sys.exit(1)
if mode == "hang":
    import time
    print("starting", flush=True)
    time.sleep(60)
calc = re.search(r"calculation = '(\\w+)'", inp).group(1)
nbnd_m = re.search(r"nbnd = (\\d+)", inp)
nbnd = int(nbnd_m.group(1)) if nbnd_m else 6
if calc == "bands":
    nk = int(inp.split("K_POINTS crystal")[1].split()[0])
else:
    nk = 6 if calc == "scf" else 10
eig = model_eigenvalues(nk, nbnd)
spins = [eig, eig] if "nspin = 2" in inp else [eig]
out = pathlib.Path("tmp/quantui.save")
out.mkdir(parents=True, exist_ok=True)
(out / "data-file-schema.xml").write_text(
    make_qe_xml(spins, calculation=calc, converged=(mode != "unconverged"))
)
print("     Program PWSCF v.7.5 starts")
print("!    total energy              =     -31.6 Ry")
print("   JOB DONE.")
"""


def write_fake_pw(directory: Path, mode: str = "ok") -> Path:
    """Write an executable fake ``pw.x`` into *directory*; return its path.

    *mode*: ``ok``, ``error`` (pw.x error box, exit 1), ``unconverged``,
    ``diagfail`` / ``notconv`` (Davidson errors in the bands/nscf steps
    unless CG is set) or
    ``hang`` (sleeps, for cancellation tests).
    """
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "pw.x"
    body = FAKE_PW_SCRIPT.format(
        tests_dir=str(Path(__file__).resolve().parent), mode=mode
    )
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def write_fake_pseudos(directory: Path, elements: Sequence[str]) -> Path:
    """Empty UPF files named as in the SSSP efficiency table."""
    from quantui.periodic.pseudo import sssp_table

    directory.mkdir(parents=True, exist_ok=True)
    table = sssp_table()
    for el in elements:
        (directory / str(table[el]["filename"])).write_text("<UPF/>")
    return directory


def real_qe_available() -> bool:
    """pw.x and the SSSP pseudopotentials are both installed."""
    from quantui.periodic.pseudo import PseudoError, find_pseudo_dir
    from quantui.periodic.workflow import pw_command

    if os.environ.get("QUANTUI_DISABLE_QE"):
        return False
    if pw_command() is None:
        return False
    try:
        d = find_pseudo_dir()
    except PseudoError:
        return False
    return d is not None and any(p.name.startswith("Si.") for p in d.iterdir())
