LAUNCH_T0=1796150833
[2026-12-01 13:48:26] SSD Stream enabled: backing=<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe/ple/layer-0.bin sha256=b070f9644adf93794d8a1030584ab705809387e64396a9327a68fa3a3a6666b3 size=47.68 GiB staging_slots=2 staging_per_slot=16.00 MiB capacity=104857 rows page_pool=32.00 MiB regist
[2026-12-01 13:51:46] Load weight end. elapsed=193.18 s, type=Qwen4ExpForConditionalGeneration, quant=modelopt_fp4, quant_algo=NVFP4, avail mem=12.95 GB, mem usage=79.82 GB.
[2026-12-01 13:53:59] Load weight end. elapsed=125.20 s, type=Qwen4ExpForCausalLMMTP, quant=modelopt_fp4, quant_algo=NVFP4, avail mem=5.95 GB, mem usage=7.06 GB.
[2026-12-01 13:54:00] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 204800, K size: 1.17 GB, V size: 1.17 GB
[2026-12-01 13:54:00] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 204800, K size: 0.10 GB, V size: 0.10 GB
[2026-12-01 14:09:32] max_total_num_tokens=204800, chunked_prefill_size=4096, max_prefill_tokens=16384, max_running_requests=4, context_len=262144, available_gpu_mem=3.51 GB
[2026-12-01 14:09:33] Engine startup timings (s): load_weight=318.38, kv_cache_allocation=2.88, scheduler_e2e=1210.60, cuda_graph={prefill=0.00, decode=0.00, target_verify=5.67, draft_prefill=0.00, draft_decode=727.80, draft_extend=1.41}, tokenizer_e2e=1216.23
1
[2026-12-01 14:09:33] INFO:     Applicat
== greedy start 1796152241
== greedy end 1796152329 rc=0
{
 "code": {
  "n": 6,
  "median_tps": 325.2,
  "min_tps": 301.48,
  "max_tps": 341.32,
  "median_completion_tokens": 1500.0,
  "median_ms_round": 10.759,
  "min_ms_round": 10.407,
  "max_ms_round": 11.722,
  "median_accept": 3.555
 },
 "prose": {
  "n": 6,
  "median_tps": 200.4,
  "min_tps": 190.12,
  "max_tps": 212.57,
  "median_completion_tokens": 1500.0,
  "median_ms_round": 11.123,
  "min_ms_round": 10.478,
  "max_ms_round": 11.561,
  "median_accept": 2.213
 }
}
== sampled start 1796152329
== sampled end 1796152465 rc=0
{
 "code": {
  "n": 6,
  "median_tps": 293.8,
  "min_tps": 287.84,
  "max_tps": 329.48,
  "median_completion_tokens": 1500.0,
  "median_ms_round": 11.11,
  "min_ms_round": 10.507,
  "max_ms_round": 11.721,
  "median_accept": 3.382
 },
 "prose": {
  "n": 6,
  "median_tps": 179.2,
  "min_tps": 173.39,
  "max_tps": 189.35,
  "median_completion_tokens": 1500.0,
  "median_ms_round": 11.169,
  "min_ms_round": 11.057,
  "max_ms_round": 11.214,
  "median_accept": 2.007
 }
}
