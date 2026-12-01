LAUNCH_T0=1796153228
[2026-12-01 14:30:30] server_args={'model_path': '<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe', 'tokenizer_path': '<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load
[2026-12-01 14:30:48] SSD Stream enabled: backing=<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe/ple/layer-0.bin sha256=b070f9644adf93794d8a1030584ab705809387e64396a9327a68fa3a3a6666b3 size=47.68 GiB staging_slots=4 staging_per_slot=32.00 MiB capacity=209715 rows page_pool=32.00 MiB registered_buffers=True graph_overlap=True
[2026-12-01 14:35:37] Loaded 1 immutable SSD Stream table(s)
[2026-12-01 14:36:12] Load weight end. elapsed=308.43 s, type=Qwen4ExpForConditionalGeneration, quant=modelopt_fp4, quant_algo=NVFP4, avail mem=22.04 GB, mem usage=70.73 GB.
[2026-12-01 14:38:12] Load weight end. elapsed=114.76 s, type=Qwen4ExpForCausalLMMTP, quant=modelopt_fp4, quant_algo=NVFP4, avail mem=14.91 GB, mem usage=7.09 GB.
[2026-12-01 14:38:13] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 884672, K size: 5.06 GB, V size: 5.06 GB
[2026-12-01 14:38:13] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 884672, K size: 0.42 GB, V size: 0.42 GB
[2026-12-01 14:38:29] SSD Stream RAM table: deferred load begin (47.68 GiB, hugepage=True) [MemAvail=56.68GiB Anon=4.59GiB AnonHuge=0.00GiB Cached=56.34GiB VmHWM=7.40GiB]
[2026-12-01 14:40:00] SSD Stream RAM table: loaded 47.68 GiB in 87.77s (0.58 GB/s) [MemAvail=8.94GiB Anon=52.27GiB AnonHuge=29.31GiB Cached=8.82GiB VmHWM=50.45GiB]
[2026-12-01 14:44:01] max_total_num_tokens=884672, chunked_prefill_size=4096, max_prefill_tokens=16384, max_running_requests=4, context_len=262144, available_gpu_mem=3.55 GB
[2026-12-01 14:44:01] Engine startup timings (s): load_weight=423.19, kv_cache_allocation=2.58, scheduler_e2e=762.44, cuda_graph={prefill=0.00, decode=0.00, target_verify=73.02, draft_prefill=0.00, draft_decode=5.50, draft_extend=0.78}, tokenizer_e2e=770.89
