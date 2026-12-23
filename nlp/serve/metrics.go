package serve

import (
	"fmt"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

var latencyBounds = [...]time.Duration{
	5 * time.Millisecond, 10 * time.Millisecond, 25 * time.Millisecond,
	50 * time.Millisecond, 100 * time.Millisecond, 250 * time.Millisecond,
	500 * time.Millisecond, time.Second, 2 * time.Second, 5 * time.Second,
	10 * time.Second, 30 * time.Second,
}

type latencyHistogram struct {
	counts [len(latencyBounds) + 1]atomic.Uint64
	nanos  atomic.Uint64
}

func (h *latencyHistogram) observe(d time.Duration) {
	h.nanos.Add(uint64(d))
	for i, bound := range latencyBounds {
		if d <= bound {
			h.counts[i].Add(1)
			return
		}
	}
	h.counts[len(latencyBounds)].Add(1)
}

func (h *latencyHistogram) write(w http.ResponseWriter, name string) {
	fmt.Fprintf(w, "# TYPE %s histogram\n", name)
	var n uint64
	for i, bound := range latencyBounds {
		n += h.counts[i].Load()
		fmt.Fprintf(w, "%s_bucket{le=\"%g\"} %d\n", name, bound.Seconds(), n)
	}
	n += h.counts[len(latencyBounds)].Load()
	fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n%s_count %d\n%s_sum %g\n", name, n, name, n, name, float64(h.nanos.Load())/1e9)
}

type serverMetrics struct {
	requests     atomic.Uint64
	promptTokens atomic.Uint64
	outputTokens atomic.Uint64
	ttft         latencyHistogram
	itl          latencyHistogram
}

func (s *server) metrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	var m gpu.BatchMetrics
	if s.cfg.Metrics != nil {
		m = s.cfg.Metrics()
	}
	for _, gauge := range []struct {
		name  string
		value int
	}{
		{"goai_requests_waiting", m.Waiting}, {"goai_requests_running", m.Running}, {"goai_kv_tokens", m.KVTokens},
	} {
		fmt.Fprintf(w, "# TYPE %s gauge\n%s %d\n", gauge.name, gauge.name, gauge.value)
	}
	for _, counter := range []struct {
		name  string
		value uint64
	}{
		{"goai_requests_total", s.stats.requests.Load()},
		{"goai_prefill_tokens_total", m.PrefillTokens},
		{"goai_prefill_tokens_reused_total", m.PrefillTokensReused},
		{"goai_prefix_cache_hits_total", m.PrefixCacheHits},
		{"goai_mtp_pauses_total", m.MTPPauses},
		{"goai_expert_hits_total", m.Experts.Hits},
		{"goai_expert_misses_total", m.Experts.Misses},
		{"goai_expert_read_bytes_total", m.Experts.BytesRead},
		{"goai_ngram_rows_total", uint64(m.NGramReads.Rows)},
		{"goai_prompt_tokens_total", s.stats.promptTokens.Load()},
		{"goai_generation_tokens_total", s.stats.outputTokens.Load()},
	} {
		fmt.Fprintf(w, "# TYPE %s counter\n%s %d\n", counter.name, counter.name, counter.value)
	}
	for _, counter := range []struct {
		name  string
		value time.Duration
	}{
		{"goai_expert_read_wait_seconds_total", m.Experts.ReadWait},
		{"goai_ngram_read_seconds_total", m.NGramReads.Time},
		{"goai_ngram_read_wait_seconds_total", m.NGramReads.Wait},
	} {
		fmt.Fprintf(w, "# TYPE %s counter\n%s %g\n", counter.name, counter.name, counter.value.Seconds())
	}
	var prefixHitRatio float64
	if work := float64(m.PrefillTokens) + float64(m.PrefillTokensReused); work > 0 {
		prefixHitRatio = float64(m.PrefillTokensReused) / work
	}
	fmt.Fprintf(w, "# TYPE goai_prefix_cache_token_hit_ratio gauge\ngoai_prefix_cache_token_hit_ratio %g\n", prefixHitRatio)
	s.stats.ttft.write(w, "goai_time_to_first_token_seconds")
	s.stats.itl.write(w, "goai_inter_token_latency_seconds")
}
