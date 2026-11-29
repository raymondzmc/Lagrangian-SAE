# The image the experiments were developed in, with the two tools the scripts need.
# Docker:       docker build -t lsae scripts/cluster && docker run --gpus all --ipc=host -it -v $PWD:/workspace/lsae -w /workspace/lsae lsae bash
# Singularity:  singularity build lsae.sif docker://pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime   (git and curl are then needed on the host or via apt in a writable overlay)
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
RUN apt-get update -qq && apt-get install -y -qq git curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /workspace/lsae
