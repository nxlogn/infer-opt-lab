import time
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def test_1_cuda():
    print("=== [1/4] PyTorch CUDA Check ===")
    assert torch.cuda.is_available(), "CUDA is not available!"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"Device: {name}, capability: sm_{cap[0]}{cap[1]}")
    print(f"VRAM free/total: {free_b / 1024**2:.0f} MiB / {total_b / 1024**2:.0f} MiB")
    print("PASS\n")


def test_2_matmul():
    print("=== [2/4] GPU MatMul Check ===")
    n = 4096
    a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    # warmup
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = (2 * n**3) / dt / 1e12
    print(f"BF16 {n}x{n} matmul: {dt * 1000:.2f} ms ({tflops:.1f} TFLOPS), sample={c[0, 0].item():.4f}")
    del a, b, c
    torch.cuda.empty_cache()
    print("PASS\n")


def test_3_triton():
    print("=== [3/4] Triton Vector Add Check ===")
    size = 1 << 20
    x = torch.rand(size, device="cuda", dtype=torch.float32)
    y = torch.rand(size, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(size, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, out, size, BLOCK_SIZE=1024)
    torch.cuda.synchronize()
    max_diff = (out - (x + y)).abs().max().item()
    assert max_diff < 1e-6, f"Triton mismatch: {max_diff}"
    print(f"Triton vector add (N={size}): max_diff={max_diff:.2e}")
    del x, y, out
    torch.cuda.empty_cache()
    print("PASS\n")


def test_4_vllm():
    print("=== [4/4] vLLM Small Model Inference Check ===")
    from vllm import LLM, SamplingParams

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    llm = LLM(
        model=model_id,
        gpu_memory_utilization=0.55,
        max_model_len=2048,
    )
    params = SamplingParams(temperature=0.0, max_tokens=48)
    prompts = ["Explain PagedAttention in LLM inference in two concise sentences:"]
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    dt = time.perf_counter() - t0
    text = outputs[0].outputs[0].text.strip()
    n_tok = len(outputs[0].outputs[0].token_ids)
    print(f"Model: {model_id}")
    print(f"Generated {n_tok} tokens in {dt:.2f}s ({n_tok / dt:.1f} tok/s):")
    print(text)
    print("PASS\n")


if __name__ == "__main__":
    test_1_cuda()
    test_2_matmul()
    test_3_triton()
    test_4_vllm()
    print("ALL 4 SMOKE TESTS PASSED!")
