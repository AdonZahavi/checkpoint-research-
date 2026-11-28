FROM python:3.12-bookworm@sha256:4209fae09a3e20afd863e528bfddc235da5fd5977983e1996cd54cc9a72e6267
COPY .deps/pythia-7105170f6c35fb14ce2ec9806160c1ecb4b1c102 /opt/pythia
RUN make -C /opt/pythia/scripts snapshot.so && \
    pip install --no-cache-dir -r /opt/pythia/requirements.txt numpy==1.26.4 scipy==1.17.1 scikit-learn==1.5.0
ENV PYTHONPATH=/opt/pythia PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /lab
