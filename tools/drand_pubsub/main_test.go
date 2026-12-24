package main

import (
	"context"
	"math"
	"reflect"
	"testing"
	"time"

	libp2p "github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/p2p/transport/tcp"
	ma "github.com/multiformats/go-multiaddr"
)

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
