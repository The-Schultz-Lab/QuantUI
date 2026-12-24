# Platform Support

| Platform | Status | Notes |
| --- | --- | --- |
| **Linux** | :material-check-circle:{ .green } Full | PySCF via conda or pip; tested in CI |
| **macOS** | :material-check-circle:{ .green } Full | PySCF via conda (Apple silicon) or pip (Intel); tested in CI (Apple silicon) |
| **WSL (Windows)** | :material-check-circle:{ .green } Full | Same as Linux |
| **Windows native** | :material-alert-circle:{ .yellow } Partial | PyFock: neutral closed-shell PBE single points and optimizations |

!!! info "Windows users"
    `quantui[pyfock,ase,app]` (Python 3.11) covers PBE single points and optimizations. For everything else use [WSL 2](https://learn.microsoft.com/en-us/windows/wsl/install) or the [Apptainer container](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/README.md).

## Results from NCShare

Calculations run on NCShare are saved there (`~/.quantui/results`). To open them
in QuantUI on your own computer use **History → Move results between computers
(NCShare)**:

- **Zip (no setup):** *Export results (.zip)* on NCShare, download it, then
  *Import results (.zip)* locally.
- **SSH:** *Pull from NCShare* with your NCShare user ID fetches only the results
  you don't have yet. It needs an SSH key on your NCShare profile
  ([NCShare SSH setup](https://userguide-ncshare-ecc6bdce67bbc8824d266a93c0364c38a83c3cd660e75.gitlab.io/guides/setupssh));
  no password is stored.

Both merge without overwriting anything. From a terminal: `quantui export` and
`quantui pull` ([CLI reference](CLI.md#quantui-pull)).

## GPU offload

Optional, via [gpu4pyscf](https://github.com/pyscf/gpu4pyscf) on a CUDA GPU (`quantui[gpu-cuda12x]` or `quantui[gpu-cuda13x]`, matching your driver). `QUANTUI_DISABLE_GPU=1` forces CPU. PyFock has its own CuPy GPU path (`quantui[pyfock,pyfock-gpu-cuda12x]` or `-cuda13x`). Check them with:

```bash
quantui gpu check                 # gpu4pyscf
quantui gpu check --engine pyfock # PyFock
```

See the [CLI reference](CLI.md#quantui-gpu-check).
