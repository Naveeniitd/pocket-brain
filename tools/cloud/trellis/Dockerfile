# Image-to-3D generator for one object photo: microsoft/TRELLIS (MIT; image encoder DINOv2, Apache-2.0; no gated models).
# Same packages as the repository's setup.sh (--basic --xformers --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast),
# on CUDA 12.1 + PyTorch 2.4.0, kernels compiled for the L4 only (sm_89). Attention runs on xformers (README: ATTN_BACKEND=xformers),
# so flash-attn is not built. The build needs no GPU. Use: tools/cloud/trellis/run.sh
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=4 PIP_NO_CACHE_DIR=1 \
    ATTN_BACKEND=xformers SPCONV_ALGO=native
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python3.10-dev python3-pip git ninja-build \
        build-essential libgl1 libglib2.0-0 libegl1 libgles2 libxrender1 libxext6 libsm6 ffmpeg \
    && rm -rf /var/lib/apt/lists/* && ln -sf /usr/bin/python3 /usr/bin/python
RUN pip install --upgrade pip setuptools wheel
RUN pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
RUN pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
RUN pip install "numpy<2" pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy ninja rembg onnxruntime \
        trimesh open3d xatlas pyvista pymeshfix igraph transformers \
    && pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
RUN pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
RUN pip install spconv-cu120
RUN git clone --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git /tmp/ext/diffoctreerast \
    && pip install --no-build-isolation /tmp/ext/diffoctreerast
RUN git clone https://github.com/autonomousvision/mip-splatting.git /tmp/ext/mip-splatting \
    && pip install --no-build-isolation /tmp/ext/mip-splatting/submodules/diff-gaussian-rasterization/
RUN git clone -b v0.3.3 https://github.com/NVlabs/nvdiffrast.git /tmp/ext/nvdiffrast \
    && pip install --no-build-isolation /tmp/ext/nvdiffrast
RUN pip install "numpy<2" && python -c "import torch, xformers, spconv, kaolin, diffoctreerast, diff_gaussian_rasterization, nvdiffrast.torch, utils3d; print('imports ok', torch.__version__)"
WORKDIR /trellis
