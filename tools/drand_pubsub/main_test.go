package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"

	libp2p "github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/p2p/transport/tcp"
	ma "github.com/multiformats/go-multiaddr"
	"google.golang.org/protobuf/encoding/protowire"
)

const (
	testQuicknetRound = uint64(34685812)
	testQuicknetSig   = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
)

func encodeBeaconPacket(rnd uint64, sig []byte) []byte {
	var b []byte
	b = protowire.AppendTag(b, 1, protowire.VarintType)
	b = protowire.AppendVarint(b, rnd)
	b = protowire.AppendTag(b, 2, protowire.BytesType)
	b = protowire.AppendBytes(b, sig)
	return b
}

func TestRoundWindowForwardBoundedAndNoReplay(t *testing.T) {
	rw := newRoundWindow()
	for r := uint64(1000); r < 1500; r++ {
		if !rw.accept(r) {
			t.Fatalf("expected round %d accepted", r)
		}
		if rw.accept(r) {
			t.Fatalf("expected duplicate round %d rejected", r)
		}
	}
	if len(rw.seen) > 256 {
		t.Fatalf("seen map grew too large: %d", len(rw.seen))
	}
	if rw.accept(1000) {
		t.Fatalf("expected stale replayed round 1000 rejected")
	}
}

func TestRoundWindowDescendingHistoricalBounded(t *testing.T) {
	rw := newRoundWindow()
	if !rw.accept(34000000) {
		t.Fatalf("expected initial round accepted")
	}
	// Valid descending historical rounds older than maxRound-128 must be rejected immediately.
	for r := uint64(33999800); r > 33999000; r-- {
		if rw.accept(r) {
			t.Fatalf("expected old historical round %d rejected", r)
		}
	}
	if len(rw.seen) != 1 {
		t.Fatalf("expected seen map size 1, got %d", len(rw.seen))
	}
}

func TestRoundWindowSmallAndOutOfOrder(t *testing.T) {
	rw := newRoundWindow()
	for _, r := range []uint64{10, 5, 100, 50, 1, 100, 50} {
		_ = rw.accept(r)
	}
	if rw.maxRound != 100 {
		t.Fatalf("expected maxRound 100, got %d", rw.maxRound)
	}
	// Within 128 window, round 75 is still accepted once.
	if !rw.accept(75) || rw.accept(75) {
		t.Fatalf("expected round 75 accepted exactly once")
	}
}

func TestRoundWindowMaxUint64(t *testing.T) {
	rw := newRoundWindow()
	maxR := uint64(math.MaxUint64)
	if !rw.accept(maxR) {
		t.Fatalf("expected MaxUint64 accepted")
	}
	if !rw.accept(maxR - 128) {
		t.Fatalf("expected MaxUint64-128 accepted")
	}
	if rw.accept(maxR - 129) {
		t.Fatalf("expected MaxUint64-129 rejected")
	}
}

func TestFilterNonEmpty(t *testing.T) {
	got := filterNonEmpty([]string{"", "  ", " a.example ", "", "b.example"})
	want := []string{"a.example", "b.example"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("filterNonEmpty = %v, want %v", got, want)
	}
	if got := filterNonEmpty([]string{""}); len(got) != 0 {
		t.Fatalf("expected empty slice, got %v", got)
	}
}

func TestHostTCPOnly(t *testing.T) {
	h, err := newHost()
	if err != nil {
		t.Fatalf("newHost: %v", err)
	}
	defer h.Close()

	if addrs := h.Addrs(); len(addrs) != 0 {
		t.Fatalf("expected no listen addrs, got %v", addrs)
	}

	srv, err := libp2p.New(
		libp2p.NoTransports,
		libp2p.Transport(tcp.NewTCPTransport),
		libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"),
	)
	if err != nil {
		t.Fatalf("tcp server libp2p.New: %v", err)
	}
	defer srv.Close()

	for _, tc := range []struct {
		addr string
		want bool
	}{
		{"/ip4/127.0.0.1/tcp/44544", true},
		{"/ip4/127.0.0.1/udp/44544/webrtc-direct", false},
		{"/ip4/127.0.0.1/udp/44544/quic-v1", false},
		{"/ip4/127.0.0.1/udp/44544/quic-v1/webtransport", false},
		{"/ip4/127.0.0.1/tcp/44544/ws", false},
	} {
		maddr, err := ma.NewMultiaddr(tc.addr)
		if err != nil {
			t.Fatalf("NewMultiaddr(%q): %v", tc.addr, err)
		}
		if got := h.Network().CanDial(srv.ID(), maddr); got != tc.want {
			t.Fatalf("CanDial(%q) = %v, want %v", tc.addr, got, tc.want)
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := h.Connect(ctx, peer.AddrInfo{ID: srv.ID(), Addrs: srv.Addrs()}); err != nil {
		t.Fatalf("expected TCP loopback connect to succeed: %v", err)
	}
}

func TestResolveDNSAddrsParallel(t *testing.T) {
	h1, err := libp2p.New(libp2p.NoListenAddrs, libp2p.NoTransports)
	if err != nil {
		t.Fatalf("libp2p.New h1: %v", err)
	}
	defer h1.Close()
	h2, err := libp2p.New(libp2p.NoListenAddrs, libp2p.NoTransports)
	if err != nil {
		t.Fatalf("libp2p.New h2: %v", err)
	}
	defer h2.Close()

	txt1 := "dnsaddr=/ip4/127.0.0.1/tcp/44544/p2p/" + h1.ID().String()
	txt2 := "dnsaddr=/ip4/127.0.0.1/tcp/44545/p2p/" + h2.ID().String()

	lookup := func(ctx context.Context, name string) ([]string, error) {
		time.Sleep(120 * time.Millisecond)
		switch name {
		case "_dnsaddr.h1.example":
			return []string{txt1, "unrelated=ignored"}, nil
		case "_dnsaddr.h2.example":
			return nil, errors.New("simulated timeout")
		case "_dnsaddr.h3.example":
			// Duplicate h1 plus new h2 -> deduplication preserves first occurrence.
			return []string{txt1, txt2}, nil
		default:
			return nil, errors.New("unknown")
		}
	}

	t0 := time.Now()
	got := resolveDNSAddrsWith(context.Background(), []string{"h1.example", "h2.example", "h3.example"}, lookup, io.Discard)
	elapsed := time.Since(t0)

	// 3 * 120ms serial would take >= 360ms; parallel must finish near ~120ms.
	if elapsed >= 280*time.Millisecond {
		t.Fatalf("resolveDNSAddrsWith appears serial: took %v", elapsed)
	}
	if len(got) != 2 || got[0].ID != h1.ID() || got[1].ID != h2.ID() {
		t.Fatalf("unexpected resolved peers: %+v", got)
	}
}

func TestVerifyQuicknetSigAndDecode(t *testing.T) {
	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		t.Fatalf("loadQuicknetKeys: %v", err)
	}
	sigBytes, err := hex.DecodeString(testQuicknetSig)
	if err != nil {
		t.Fatalf("DecodeString: %v", err)
	}
	if !verifyQuicknetSig(testQuicknetRound, sigBytes, &pkAff, &negG2Gen) {
		t.Fatalf("expected valid quicknet signature for round %d", testQuicknetRound)
	}
	fv, err := newFixedRoundVerifier(testQuicknetRound, &pkAff, &negG2Gen)
	if err != nil || fv == nil {
		t.Fatalf("newFixedRoundVerifier failed: %v", err)
	}
	if !fv.verify(testQuicknetRound, sigBytes) {
		t.Fatalf("expected fixedRoundVerifier to accept valid signature")
	}

	badSig := append([]byte(nil), sigBytes...)
	badSig[0] ^= 0xff
	if verifyQuicknetSig(testQuicknetRound, badSig, &pkAff, &negG2Gen) {
		t.Fatalf("expected tampered signature rejected")
	}
	if fv.verify(testQuicknetRound, badSig) {
		t.Fatalf("expected fixedRoundVerifier to reject tampered signature")
	}
	if verifyQuicknetSig(testQuicknetRound+1, sigBytes, &pkAff, &negG2Gen) {
		t.Fatalf("expected wrong round rejected")
	}
	if fv.verify(testQuicknetRound+1, sigBytes) {
		t.Fatalf("expected fixedRoundVerifier to reject wrong round")
	}
	// Regression: prior invalid/tampered calls must not mutate fv.lines and poison a valid retry.
	if !fv.verify(testQuicknetRound, sigBytes) {
		t.Fatalf("expected fixedRoundVerifier to remain valid after rejected signatures")
	}

	pkt := encodeBeaconPacket(testQuicknetRound, sigBytes)
	rnd, gotSig, err := decodeBeaconPacket(pkt)
	if err != nil {
		t.Fatalf("decodeBeaconPacket: %v", err)
	}
	if rnd != testQuicknetRound || !bytes.Equal(gotSig, sigBytes) {
		t.Fatalf("decoded mismatch: rnd=%d sig=%x", rnd, gotSig)
	}
}

func TestBeaconProcessorSyncAndOptimistic(t *testing.T) {
	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		t.Fatalf("loadQuicknetKeys: %v", err)
	}
	sigBytes, _ := hex.DecodeString(testQuicknetSig)
	pkt := encodeBeaconPacket(testQuicknetRound, sigBytes)
	badSig := append([]byte(nil), sigBytes...)
	badSig[0] ^= 0xff
	badPkt := encodeBeaconPacket(testQuicknetRound, badSig)
	rx := time.Unix(quicknetGenesis+(int64(testQuicknetRound)-1)*quicknetPeriod, 123_000_000)

	// 1. Default sync mode: rejects invalid sig, emits 1 verified line (without "verified" field).
	var syncOut, syncErr bytes.Buffer
	bpSync := newBeaconProcessor(&pkAff, &negG2Gen, testQuicknetRound, 1, false, &syncOut, &syncErr)
	if bpSync.handlePacket(badPkt, "pubsub/peer", rx) {
		t.Fatalf("expected bad packet not to complete sync processor")
	}
	if syncOut.Len() != 0 {
		t.Fatalf("expected no output for invalid sig in sync mode, got %q", syncOut.String())
	}
	if !bpSync.handlePacket(pkt, "pubsub/peer", rx) {
		t.Fatalf("expected valid packet to satisfy targetRound")
	}
	bpSync.waitAsync()
	lines := strings.Split(strings.TrimSpace(syncOut.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 line in sync mode, got %d: %q", len(lines), syncOut.String())
	}
	if strings.Contains(lines[0], `"verified"`) {
		t.Fatalf("expected sync mode to preserve default JSON schema without verified field: %s", lines[0])
	}

	// 2. Opt-in optimistic mode: emits immediate verified=false, then async verified=true;
	// invalid sig emits verified=false ONLY, never marks target done, and never poisons rw.seen.
	var optOut, optErr bytes.Buffer
	bpOpt := newBeaconProcessor(&pkAff, &negG2Gen, testQuicknetRound, 0, true, &optOut, &optErr)
	if bpOpt.handlePacket(badPkt, "pubsub/badpeer", rx) {
		t.Fatalf("forged optimistic packet must not report done before verification")
	}
	bpOpt.waitAsync()
	select {
	case <-bpOpt.doneCh:
		t.Fatalf("doneCh must not close on forged optimistic packet")
	default:
	}
	// Good packet for the same round should still be accepted and close doneCh once verified.
	if bpOpt.handlePacket(pkt, "pubsub/goodpeer", rx) {
		t.Fatalf("optimistic handlePacket should signal completion via doneCh only after verify")
	}
	bpOpt.waitAsync()
	select {
	case <-bpOpt.doneCh:
	default:
		t.Fatalf("expected doneCh closed after verified optimistic packet")
	}

	optLines := strings.Split(strings.TrimSpace(optOut.String()), "\n")
	if len(optLines) != 3 {
		t.Fatalf("expected 3 lines (bad false, good false, good true), got %d:\n%s", len(optLines), optOut.String())
	}
	var b0, b1, b2 beaconOut
	_ = json.Unmarshal([]byte(optLines[0]), &b0)
	_ = json.Unmarshal([]byte(optLines[1]), &b1)
	_ = json.Unmarshal([]byte(optLines[2]), &b2)
	if b0.Verified == nil || *b0.Verified || b1.Verified == nil || *b1.Verified {
		t.Fatalf("expected first two lines verified=false: %+v %+v", b0, b1)
	}
	if b2.Verified == nil || !*b2.Verified || b2.Round != testQuicknetRound {
		t.Fatalf("expected third line verified=true for round %d: %+v", testQuicknetRound, b2)
	}

	// 3. Flood 5000 distinct invalid signatures for the same round: drain in batches so every
	// entry enters optSeen and verify FIFO ring eviction keeps len == optSeenCap (4096).
	bpFlood := newBeaconProcessor(&pkAff, &negG2Gen, 0, 0, true, io.Discard, io.Discard)
	var firstKey, lastKey string
	for i := 0; i < 5000; i++ {
		s := make([]byte, 48)
		s[0] = byte(i)
		s[1] = byte(i >> 8)
		s[2] = 0x55
		if i == 0 {
			firstKey = string(s)
		}
		if i == 4999 {
			lastKey = string(s)
		}
		bpFlood.handlePacket(encodeBeaconPacket(testQuicknetRound, s), "pubsub/flood", rx)
		if (i+1)%optVerifySlots == 0 {
			bpFlood.waitAsync()
		}
	}
	bpFlood.waitAsync()
	bpFlood.mu.Lock()
	optLen := len(bpFlood.optSeen)
	_, hasFirst := bpFlood.optSeen[firstKey]
	_, hasLast := bpFlood.optSeen[lastKey]
	bpFlood.mu.Unlock()
	if optLen != optSeenCap {
		t.Fatalf("expected optSeen at steady FIFO cap %d, got %d", optSeenCap, optLen)
	}
	if hasFirst || !hasLast {
		t.Fatalf("FIFO eviction mismatch: hasFirst=%v hasLast=%v", hasFirst, hasLast)
	}
}

func BenchmarkVerifyQuicknetSigFixed(b *testing.B) {
	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		b.Fatalf("loadQuicknetKeys: %v", err)
	}
	fv, err := newFixedRoundVerifier(testQuicknetRound, &pkAff, &negG2Gen)
	if err != nil {
		b.Fatalf("newFixedRoundVerifier: %v", err)
	}
	sigBytes, _ := hex.DecodeString(testQuicknetSig)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if !fv.verify(testQuicknetRound, sigBytes) {
			b.Fatal("fixed verify failed")
		}
	}
}

func BenchmarkVerifyQuicknetSig(b *testing.B) {
	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		b.Fatalf("loadQuicknetKeys: %v", err)
	}
	sigBytes, _ := hex.DecodeString(testQuicknetSig)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if !verifyQuicknetSig(testQuicknetRound, sigBytes, &pkAff, &negG2Gen) {
			b.Fatal("verify failed")
		}
	}
}

func BenchmarkBeaconSyncVerifyPath(b *testing.B) {
	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		b.Fatalf("loadQuicknetKeys: %v", err)
	}
	sigBytes, _ := hex.DecodeString(testQuicknetSig)
	pkt := encodeBeaconPacket(testQuicknetRound, sigBytes)
	rx := time.Now()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		bp := newBeaconProcessor(&pkAff, &negG2Gen, 0, 0, false, io.Discard, io.Discard)
		if bp.handlePacket(pkt, "pubsub/bench", rx) {
			b.Fatal("unexpected done")
		}
	}
}

func BenchmarkBeaconOptimisticCriticalPath(b *testing.B) {
	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		b.Fatalf("loadQuicknetKeys: %v", err)
	}
	sigBytes, _ := hex.DecodeString(testQuicknetSig)
	pkt := encodeBeaconPacket(testQuicknetRound, sigBytes)
	rx := time.Now()
	bp := newBeaconProcessor(&pkAff, &negG2Gen, 0, 0, true, io.Discard, io.Discard)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if i > 0 && i%optVerifySlots == 0 {
			b.StopTimer()
			bp.waitAsync()
			b.StartTimer()
		}
		bp.mu.Lock()
		bp.optSeen = map[string]uint64{}
		bp.optRing = bp.optRing[:0]
		bp.optHead = 0
		bp.rw.seen = map[uint64]bool{}
		bp.rw.maxRound = 0
		bp.mu.Unlock()
		if bp.handlePacket(pkt, "pubsub/bench", rx) {
			b.Fatal("unexpected done")
		}
	}
	b.StopTimer()
	bp.waitAsync()
}
