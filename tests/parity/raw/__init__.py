"""Raw-engine recipes for the parity suite.

Each module here runs one engine the way a user would without QuantUI: it
writes the engine's own input file by hand (Psi4 input, pw.x/dos.x namelists,
an xyz file for the xtb program, a PyFock script), runs the engine's program
in a separate process, and parses that program's own output.

None of these modules may import QuantUI (``tests/parity/test_parity_static.py``
checks it), so a bug in QuantUI's input writing, unit conversions or parsing
cannot also be in the reference.
"""
