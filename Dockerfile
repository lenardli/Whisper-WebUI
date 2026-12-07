FROM debian:bookworm-slim AS builder

RUN apt-get update && \
    apt-get install -y curl git python3 python3-pip && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/* && \
    mkdir -p /Whisper-WebUI

WORKDIR /Whisper-WebUI

COPY requirements.txt .

RUN pip3 install --break-system-packages -U -r requirements.txt --timeout 120


FROM debian:bookworm-slim AS runtime

RUN apt-get update && \
    apt-get install -y curl ffmpeg python3 openssl && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

WORKDIR /Whisper-WebUI

COPY . .
COPY --from=builder /usr/local /usr/local

RUN sed -i '76s/weights_only=weights_only,/weights_only=False,/' /usr/local/lib/python3.11/dist-packages/lightning_fabric/utilities/cloud_io.py

VOLUME [ "/Whisper-WebUI/models" ]
VOLUME [ "/Whisper-WebUI/outputs" ]

# Keep any paths injected by NVIDIA Container Toolkit at runtime.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/dist-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

# Certificate SAN is built at startup from SSL_HOST (set by docker-start.sh).
ENTRYPOINT [ "python3", "docker_entrypoint.py"]
