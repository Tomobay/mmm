FROM python:3.11-slim

# PyMC/PyTensor compile C at runtime; provide a toolchain.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir -e .

COPY . .

# Reproducible default run: synthetic data -> train -> optimize -> artifacts.
# Override at run time, e.g. `docker run img python scripts/run_demo.py --outdir /out`.
CMD ["python", "scripts/run_demo.py", "--quick", "--outdir", "/app/artifacts"]
