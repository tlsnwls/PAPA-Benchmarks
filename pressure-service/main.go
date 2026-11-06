package main

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var (
	burnIterations = getEnvInt("BURN_ITERATIONS", 650_000)
	maxInflight    = getEnvInt("MAX_INFLIGHT", 2_000)
	safeLimitMB    = getEnvInt("SAFE_LIMIT_MB", 350)
	writeTimeoutS  = getEnvInt("WRITE_TIMEOUT_SECONDS", 30)
	readTimeoutS   = getEnvInt("READ_TIMEOUT_SECONDS", 5)
	idleTimeoutS   = getEnvInt("IDLE_TIMEOUT_SECONDS", 30)
	listenPort     = getEnvInt("PORT", 8080)
	sem            = make(chan struct{}, maxInflight)
)

const (
	blockMB           = 5
	cgroupCurrentPath = "/sys/fs/cgroup/memory.current"
)

var (
	memBallast [][]byte
	memMu      sync.Mutex
	targetRSS  int64

	requestsTotal    uint64
	requestsOK       uint64
	requestsRejected uint64
	inflight         int64
)

func getEnvInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func cgroupCurrentMB() (float64, error) {
	data, err := os.ReadFile(cgroupCurrentPath)
	if err != nil {
		return 0, err
	}
	bytes, err := strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
	if err != nil {
		return 0, err
	}
	return float64(bytes) / (1024 * 1024), nil
}

func ballastMB() int {
	memMu.Lock()
	defer memMu.Unlock()
	return len(memBallast) * blockMB
}

func allocBlock() []byte {
	b := make([]byte, blockMB*1024*1024)
	for i := 0; i < len(b); i += 4096 {
		b[i] = 1
	}
	return b
}

func memController() {
	const tolerance = 10
	for {
		target := atomic.LoadInt64(&targetRSS)
		cur, err := cgroupCurrentMB()
		if err != nil {
			time.Sleep(500 * time.Millisecond)
			continue
		}

		if cur >= float64(safeLimitMB) {
			memMu.Lock()
			if len(memBallast) > 0 {
				memBallast = memBallast[:len(memBallast)-1]
			}
			memMu.Unlock()
			debug.FreeOSMemory()
			time.Sleep(200 * time.Millisecond)
			continue
		}

		diff := float64(target) - cur
		if diff > tolerance {
			memMu.Lock()
			memBallast = append(memBallast, allocBlock())
			memMu.Unlock()
		} else if diff < -tolerance {
			memMu.Lock()
			if len(memBallast) > 0 {
				memBallast = memBallast[:len(memBallast)-1]
			}
			memMu.Unlock()
			debug.FreeOSMemory()
		}
		time.Sleep(100 * time.Millisecond)
	}
}

func heavyHandler(w http.ResponseWriter, _ *http.Request) {
	atomic.AddUint64(&requestsTotal, 1)
	select {
	case sem <- struct{}{}:
		atomic.AddInt64(&inflight, 1)
		defer func() {
			atomic.AddInt64(&inflight, -1)
			<-sem
		}()
	default:
		atomic.AddUint64(&requestsRejected, 1)
		http.Error(w, "overloaded", http.StatusServiceUnavailable)
		return
	}

	val := 0.0001
	for i := 0; i < burnIterations; i++ {
		val += math.Sqrt(float64(i) + val)
	}
	atomic.AddUint64(&requestsOK, 1)
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(fmt.Sprintf("CPU burn done (val=%f)", val)))
}

func setMemHandler(w http.ResponseWriter, r *http.Request) {
	target := 0
	if v := r.URL.Query().Get("mb"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			target = n
		}
	}
	if target > safeLimitMB-blockMB {
		target = safeLimitMB - blockMB
	}
	atomic.StoreInt64(&targetRSS, int64(target))
	cur, _ := cgroupCurrentMB()
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(fmt.Sprintf("set target=%d (cur~%.0fMB)", target, cur)))
}

func freeMemHandler(w http.ResponseWriter, _ *http.Request) {
	atomic.StoreInt64(&targetRSS, 0)
	memMu.Lock()
	memBallast = nil
	memMu.Unlock()
	debug.FreeOSMemory()
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("freed"))
}

func memStatHandler(w http.ResponseWriter, _ *http.Request) {
	cur, err := cgroupCurrentMB()
	curStr := "?"
	if err == nil {
		curStr = fmt.Sprintf("%.0f", cur)
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(fmt.Sprintf(
		"cgroup_current=%sMB,target=%dMB,ballast~%dMB,safeLimit=%dMB",
		curStr, atomic.LoadInt64(&targetRSS), ballastMB(), safeLimitMB,
	)))
}

func statsHandler(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	payload := map[string]any{
		"burn_iterations":   burnIterations,
		"max_inflight":      maxInflight,
		"inflight":          atomic.LoadInt64(&inflight),
		"requests_total":    atomic.LoadUint64(&requestsTotal),
		"requests_ok":       atomic.LoadUint64(&requestsOK),
		"requests_rejected": atomic.LoadUint64(&requestsRejected),
	}
	_ = json.NewEncoder(w).Encode(payload)
}

func healthHandler(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("OK"))
}

func main() {
	fmt.Printf(
		"Heavy API trackA-v9 (BURN=%d, MAX_INFLIGHT=%d, SAFE=%dMB)\n",
		burnIterations, maxInflight, safeLimitMB,
	)
	go memController()

	mux := http.NewServeMux()
	mux.HandleFunc("/burn", heavyHandler)
	mux.HandleFunc("/set-mem", setMemHandler)
	mux.HandleFunc("/free-mem", freeMemHandler)
	mux.HandleFunc("/mem-stat", memStatHandler)
	mux.HandleFunc("/stats", statsHandler)
	mux.HandleFunc("/", healthHandler)

	srv := &http.Server{
		Addr:         fmt.Sprintf(":%d", listenPort),
		Handler:      mux,
		ReadTimeout:  time.Duration(readTimeoutS) * time.Second,
		WriteTimeout: time.Duration(writeTimeoutS) * time.Second,
		IdleTimeout:  time.Duration(idleTimeoutS) * time.Second,
	}
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		panic(err)
	}
}
