CUDA  ?= /usr/local/cuda-13.2
NVCC  ?= $(CUDA)/bin/nvcc
FLAGS := -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -Xcompiler -Wno-psabi
LIBS  := -L$(CUDA)/lib64 -Xlinker -rpath=$(CUDA)/lib64 -lcublas -ldl
BINS  := bin/roofline bin/baseline bin/kernel bin/decode_roofline bin/decode_baseline bin/decode_kernel

all: $(BINS)
bin/roofline: roofline/roofline.cu
bin/baseline: baseline/qwen3-8b-mlp-prefill.cu
bin/kernel: kernels/qwen3-8b-mlp-prefill.cu
bin/decode_roofline: roofline/decode.cu
bin/decode_baseline: baseline/qwen3-8b-mlp-decode.cu
bin/decode_kernel: kernels/qwen3-8b-mlp-decode.cu
bin/decode_baseline bin/decode_kernel: common/decode.h
$(BINS): common/harness.h common/ptx.h
	@mkdir -p bin
	$(NVCC) $(FLAGS) $(filter %.cu,$^) -o $@ $(LIBS)
clean:
	rm -rf bin
.PHONY: all clean
