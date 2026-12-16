# CPU benchmark Docker image

The single CPU benchmark image is defined by [`cpu/Dockerfile` in
`tensor4all/docker-images`](https://github.com/tensor4all/docker-images/blob/main/cpu/Dockerfile).
GitHub Actions in `tensor4all/docker-images` builds and pushes the image; this repository does not build it.

- Published image: `shinaoka/tenferro-bench-cpu:cpu-20261215`
- Digest (from the [`docker-images` README](https://github.com/tensor4all/docker-images#published-tags-and-digests)): `sha256:49ae13ac96ee130891d455d594ab7178a43fe897de55dbe2122c31335a88fb73`

The recipe includes Julia 1.13.5 but no Julia packages. Each benchmark repository
instantiates its own committed `Manifest.toml`. The image sets
`JULIA_DEPOT_PATH=/opt/julia-depot:`; mount an external cache at `/opt/julia-depot`
to persist packages across runs. Mount source repositories at `/work`; they are
not baked into the image.

For reproducibility, use the digest rather than the tag. For example, a
version-only smoke check (not a benchmark):

```bash
docker run --rm \
  -v <repo-root>:/work -w /work \
  -v <julia-depot-cache>:/opt/julia-depot \
  shinaoka/tenferro-bench-cpu@sha256:49ae13ac96ee130891d455d594ab7178a43fe897de55dbe2122c31335a88fb73 \
  bash -lc 'cargo --version && rustc --version && julia --version'
```

For new runs, use `shinaoka/tenferro-bench-cpu:cpu-20261215@sha256:49ae13ac96ee130891d455d594ab7178a43fe897de55dbe2122c31335a88fb73`.
Preserve the original image identity in historical run records.
