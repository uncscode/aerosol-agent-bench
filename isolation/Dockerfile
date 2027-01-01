# The build context is created by isolation.images, never the checkout.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV HOME=/tmp/home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue NUMBA_CACHE_DIR=/tmp/numba \
    NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib
COPY site/ /usr/local/lib/python3.12/site-packages/
COPY runner.py /opt/bench/runner.py
WORKDIR /work
USER 10001:10001
