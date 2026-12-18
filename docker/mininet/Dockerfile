FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        iperf3 \
        iproute2 \
        iputils-ping \
        mininet \
        net-tools \
        python3-matplotlib \
        python3-numpy \
        python3-scipy && \
    rm -rf /var/lib/apt/lists/*

ENTRYPOINT []