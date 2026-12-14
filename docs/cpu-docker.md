# CPU benchmark Docker image

`docker/cpu/Dockerfile` builds the single CPU benchmark image (Ubuntu 24.04,
Rust stable, Julia `1.13.5`, Python 3 + venv, OpenBLAS, MKL, AOCL 6.0.0,
PyTorch CPU, JAX CPU). Julia is installed from the pinned official release
tarball (verified by sha256) with no Julia packages baked in;
`JULIA_DEPOT_PATH` is set to `/opt/julia-depot:` (user depot `/opt/julia-depot`
plus Julia's bundled stdlib depot) so container runs can mount a host cache
over `/opt/julia-depot` (for example `-v <cache>:/opt/julia-depot`) and instantiate
each benchmark repository's committed `Manifest.toml`.
Source repos are mounted at `/work`, not baked in. Default command is `/bin/bash`
(`CMD`, not `ENTRYPOINT`, so `docker run <image> bash -lc '...'` works).

## Publishing

Images are built and pushed to Docker Hub (`shinaoka/tenferro-bench-cpu`)
exclusively by `.github/workflows/docker-cpu-image.yml` on `main` under dated
tags `cpu-YYYYMMDD` (never pushed from a host, and no separate `-julia` tag).
The workflow pulls the pushed image back by digest and runs the smoke check
(`cargo --version`, `rustc --version`, `julia --version`).

Published image (pre-workflow recipe): `shinaoka/tenferro-bench-cpu:cpu-20261120`
(`sha256:739c9caac797ba944b611581ebd3a9c6d82575a55d56bdbcbba2a2e3eade5914`).
The new `cpu-YYYYMMDD` tag and digest (including Julia `1.13.5`) will be
recorded here once `.github/workflows/docker-cpu-image.yml` completes its first
push from `main`.

> Note: `shinaoka/tenferro-bench-cpu:cpu-20261120-julia`
> (`sha256:14e6b8b99973d583518fbb96952a9486815c3fd90919c5e9dd35428734b03dfb`)
> was built outside this repository before this Dockerfile included Julia.

## Local verification

Local build (tag locally only; do not push from a host):

```bash
docker build -t tenferro-bench-cpu:local docker/cpu
docker run --rm tenferro-bench-cpu:local \
  bash -lc 'cargo --version && rustc --version && julia --version'
```

Pin only the measured container, never `dockerd`:

```bash
docker run --rm --cpuset-cpus=4-11 -v <tensor4all>:/work -w /work/colmat-rs <image> \
  bash -lc 'cargo test -p colmat --lib --release'
```

Initial container smoke (not a benchmark run) recorded in issue #502; Julia
inclusion and workflow publishing tracked in issue #625.
