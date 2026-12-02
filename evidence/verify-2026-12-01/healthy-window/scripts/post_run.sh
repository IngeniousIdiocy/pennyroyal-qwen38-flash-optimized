source <scripts>/env.sh
echo "post start $(et)"
for s in greedy sampled default; do bash <scripts>/bench.sh hw_post text $s --base-url http://127.0.0.1:8001; done
bash <scripts>/bench.sh hw_post longctx greedy --base-url http://127.0.0.1:8001
bash <scripts>/bench.sh hw_post mm default --base-url http://127.0.0.1:8001
journalctl -u <prod-unit> --since '-40 min' --no-pager | grep -E 'POST' | grep -vE 'flush_cache|127.0.0.1:5[0-9]{4} - "POST /(generate|v1/chat)' | tail -5
echo "post end $(et)"
