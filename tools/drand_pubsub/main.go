package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-381"
	libp2p "github.com/libp2p/go-libp2p"
	pubsub "github.com/libp2p/go-libp2p-pubsub"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/p2p/transport/tcp"
	ma "github.com/multiformats/go-multiaddr"
	"google.golang.org/protobuf/encoding/protowire"
)

const (
	quicknetChain   = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
	quicknetPubKey  = "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
	quicknetDST     = "BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"
	quicknetGenesis = int64(1692803367)
	quicknetPeriod  = int64(3)
)

func loadQuicknetKeys() (bls.G2Affine, bls.G2Affine, error) {
	var pkAff, negG2Gen bls.G2Affine
	pkBytes, err := hex.DecodeString(quicknetPubKey)
	if err != nil {
		return pkAff, negG2Gen, fmt.Errorf("bad quicknet pubkey hex: %w", err)
	}
	if _, err := pkAff.SetBytes(pkBytes); err != nil || !pkAff.IsInSubGroup() {
		return pkAff, negG2Gen, fmt.Errorf("invalid quicknet G2 pubkey: %v", err)
	}
	_, _, _, g2Gen := bls.Generators()
	negG2Gen.Neg(&g2Gen)
	return pkAff, negG2Gen, nil
}

type fixedRoundVerifier struct {
	round     uint64
	lines     [2][len(bls.LoopCounter) - 1]bls.LineEvaluationAff
	invTarget bls.GT
}

func newFixedRoundVerifier(round uint64, pkAff, negG2Gen *bls.G2Affine) (*fixedRoundVerifier, error) {
	if round == 0 {
		return nil, nil
	}
	var rbuf [8]byte
	binary.BigEndian.PutUint64(rbuf[:], round)
	msgHash := sha256.Sum256(rbuf[:])
	hPt, err := bls.HashToG1(msgHash[:], []byte(quicknetDST))
	if err != nil {
		return nil, err
	}
	gt, err := bls.Pair([]bls.G1Affine{hPt}, []bls.G2Affine{*pkAff})
	if err != nil {
		return nil, err
	}
	var invTarget bls.GT
	invTarget.Inverse(&gt)
	return &fixedRoundVerifier{
		round:     round,
		lines:     bls.PrecomputeLines(*negG2Gen),
		invTarget: invTarget,
	}, nil
}

func (fv *fixedRoundVerifier) verify(round uint64, sigBytes []byte) bool {
	if fv == nil || round != fv.round || len(sigBytes) != 48 {
		return false
	}
	var sigAff bls.G1Affine
	if _, err := sigAff.SetBytes(sigBytes); err != nil {
		return false
	}
	if sigAff.IsInfinity() {
		return false
	}
	// gnark-crypto's MillerLoopFixedQ mutates lines in place; copy onto stack so concurrent
	// or prior invalid-signature checks can never corrupt fv.lines.
	localLines := [1][2][len(bls.LoopCounter) - 1]bls.LineEvaluationAff{fv.lines}
	f, err := bls.MillerLoopFixedQ([]bls.G1Affine{sigAff}, localLines[:])
	if err != nil {
		return false
	}
	res := bls.FinalExponentiation(&f)
	return res.Equal(&fv.invTarget)
}

type beaconRawTracer struct {
	topicName string
	onPacket  func(data []byte, from peer.ID, rx time.Time)
}

func (t *beaconRawTracer) OnNewOutboundStream(peer.ID, protocol.ID)       {}
func (t *beaconRawTracer) OnClosedOutboundStream(peer.ID)                  {}
func (t *beaconRawTracer) AddPeer(peer.ID, protocol.ID)                    {}
func (t *beaconRawTracer) RemovePeer(peer.ID)                              {}
func (t *beaconRawTracer) Join(string)                                     {}
func (t *beaconRawTracer) Leave(string)                                    {}
func (t *beaconRawTracer) Graft(peer.ID, string)                           {}
func (t *beaconRawTracer) Prune(peer.ID, string)                           {}
func (t *beaconRawTracer) ValidateMessage(*pubsub.Message)                 {}
func (t *beaconRawTracer) DeliverMessage(*pubsub.Message)                  {}
func (t *beaconRawTracer) RejectMessage(*pubsub.Message, string)           {}
func (t *beaconRawTracer) DuplicateMessage(*pubsub.Message)                {}
func (t *beaconRawTracer) ThrottlePeer(peer.ID)                            {}
func (t *beaconRawTracer) SendRPC(*pubsub.RPC, peer.ID)                    {}
func (t *beaconRawTracer) SendRPCCompleted(*pubsub.RPC, peer.ID, time.Duration) {}
func (t *beaconRawTracer) DropRPC(*pubsub.RPC, peer.ID)                    {}
func (t *beaconRawTracer) UndeliverableMessage(*pubsub.Message)            {}
func (t *beaconRawTracer) RecvRPC(rpc *pubsub.RPC) {
	if rpc == nil || t.onPacket == nil {
		return
	}
	rx := time.Now()
	for _, msg := range rpc.GetPublish() {
		if msg != nil && msg.GetTopic() == t.topicName && len(msg.GetData()) > 0 {
			t.onPacket(msg.GetData(), rpc.From(), rx)
		}
	}
}

// verifyQuicknetSig cryptographically verifies a drand quicknet (bls-unchained-g1-rfc9380)
// 48-byte G1 signature against the official quicknet G2 public key.
func verifyQuicknetSig(round uint64, sigBytes []byte, pkAff *bls.G2Affine, negG2Gen *bls.G2Affine) bool {
	if len(sigBytes) != 48 || round == 0 {
		return false
	}
	var sigAff bls.G1Affine
	if _, err := sigAff.SetBytes(sigBytes); err != nil {
		return false
	}
	if sigAff.IsInfinity() {
		return false
	}
	var rbuf [8]byte
	binary.BigEndian.PutUint64(rbuf[:], round)
	msgHash := sha256.Sum256(rbuf[:])
	hPt, err := bls.HashToG1(msgHash[:], []byte(quicknetDST))
	if err != nil {
		return false
	}
	ok, err := bls.PairingCheck(
		[]bls.G1Affine{sigAff, hPt},
		[]bls.G2Affine{*negG2Gen, *pkAff},
	)
	return err == nil && ok
}

// Minimal protobuf decoder for drand.BeaconPacket { uint64 round = 1; bytes signature = 2; }
func decodeBeaconPacket(b []byte) (round uint64, sig []byte, err error) {
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return 0, nil, protowire.ParseError(n)
		}
		b = b[n:]
		switch {
		case num == 1 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return 0, nil, protowire.ParseError(m)
			}
			round = v
			b = b[m:]
		case num == 2 && typ == protowire.BytesType:
			v, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return 0, nil, protowire.ParseError(m)
			}
			sig = append([]byte(nil), v...)
			b = b[m:]
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return 0, nil, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	if round == 0 || len(sig) != 48 {
		return 0, nil, fmt.Errorf("incomplete beacon packet: round=%d siglen=%d", round, len(sig))
	}
	return round, sig, nil
}

type roundWindow struct {
	seen     map[uint64]bool
	maxRound uint64
}

func newRoundWindow() *roundWindow {
	return &roundWindow{seen: map[uint64]bool{}}
}

func (rw *roundWindow) accept(rnd uint64) bool {
	if rw.maxRound > 128 && rnd < rw.maxRound-128 {
		return false
	}
	if rw.seen[rnd] {
		return false
	}
	rw.seen[rnd] = true
	if rnd > rw.maxRound {
		rw.maxRound = rnd
	}
	if len(rw.seen) > 256 && rw.maxRound > 128 {
		cutoff := rw.maxRound - 128
		for k := range rw.seen {
			if k < cutoff {
				delete(rw.seen, k)
			}
		}
	}
	return true
}

func filterNonEmpty(hosts []string) []string {
	var out []string
	for _, h := range hosts {
		h = strings.TrimSpace(h)
		if h != "" {
			out = append(out, h)
		}
	}
	return out
}

type txtLookupFn func(ctx context.Context, name string) ([]string, error)

func resolveDNSAddrsWith(ctx context.Context, hosts []string, lookup txtLookupFn, errOut io.Writer) []peer.AddrInfo {
	clean := filterNonEmpty(hosts)
	if len(clean) == 0 {
		return nil
	}
	perHost := make([][]peer.AddrInfo, len(clean))
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	for idx, h := range clean {
		wg.Add(1)
		go func(i int, host string) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			dctx, dcancel := context.WithTimeout(ctx, 5*time.Second)
			txts, err := lookup(dctx, "_dnsaddr."+host)
			dcancel()
			if err != nil {
				if errOut != nil {
					fmt.Fprintf(errOut, "[pubsub] TXT _dnsaddr.%s err: %v\n", host, err)
				}
				return
			}
			var parsed []peer.AddrInfo
			for _, txt := range txts {
				if !strings.HasPrefix(txt, "dnsaddr=") {
					continue
				}
				addrStr := strings.TrimPrefix(txt, "dnsaddr=")
				maddr, err := ma.NewMultiaddr(addrStr)
				if err != nil {
					continue
				}
				ai, err := peer.AddrInfoFromP2pAddr(maddr)
				if err != nil {
					continue
				}
				parsed = append(parsed, *ai)
			}
			perHost[i] = parsed
		}(idx, h)
	}
	wg.Wait()

	var out []peer.AddrInfo
	seen := map[peer.ID]bool{}
	for _, list := range perHost {
		for _, ai := range list {
			if seen[ai.ID] {
				continue
			}
			seen[ai.ID] = true
			out = append(out, ai)
		}
	}
	return out
}

func resolveDNSAddrs(ctx context.Context, hosts []string) []peer.AddrInfo {
	return resolveDNSAddrsWith(ctx, hosts, net.DefaultResolver.LookupTXT, os.Stderr)
}

type beaconOut struct {
	Round      uint64  `json:"round"`
	Signature  string  `json:"signature"`
	Randomness string  `json:"randomness"`
	Source     string  `json:"source"`
	RxMs       int64   `json:"rx_ms"`
	OffsetMs   float64 `json:"offset_ms"`
	Verified   *bool   `json:"verified,omitempty"`
}

type beaconProcessor struct {
	pkAff       *bls.G2Affine
	negG2Gen    *bls.G2Affine
	fixedVerify *fixedRoundVerifier
	targetRound uint64
	count       int
	optimistic  bool
	out         io.Writer
	errOut      io.Writer
	outRegular  bool

	mu        sync.Mutex
	rw        *roundWindow
	optSeen   map[string]uint64
	optRing   []string
	optHead   int
	emitted   int
	verifyWG  sync.WaitGroup
	verifySem chan struct{}
	doneCh    chan struct{}
	doneOnce  sync.Once
}

const (
	optSeenCap     = 4096
	optVerifySlots = 8
)

func newBeaconProcessor(pkAff, negG2Gen *bls.G2Affine, targetRound uint64, count int, optimistic bool, out, errOut io.Writer) *beaconProcessor {
	var fv *fixedRoundVerifier
	if targetRound > 0 {
		var err error
		fv, err = newFixedRoundVerifier(targetRound, pkAff, negG2Gen)
		if err != nil && errOut != nil {
			fmt.Fprintf(errOut, "[pubsub] fixedRoundVerifier init failed (falling back): %v\n", err)
		}
	}
	outReg := false
	if f, ok := out.(*os.File); ok {
		if st, err := f.Stat(); err == nil && st.Mode().IsRegular() {
			outReg = true
		}
	}
	return &beaconProcessor{
		pkAff:       pkAff,
		negG2Gen:    negG2Gen,
		fixedVerify: fv,
		targetRound: targetRound,
		count:       count,
		optimistic:  optimistic,
		out:         out,
		errOut:      errOut,
		outRegular:  outReg,
		rw:          newRoundWindow(),
		optSeen:     map[string]uint64{},
		optRing:     make([]string, 0, optSeenCap),
		verifySem:   make(chan struct{}, optVerifySlots),
		doneCh:      make(chan struct{}),
	}
}

func (bp *beaconProcessor) verifySig(rnd uint64, sig []byte) bool {
	if bp.fixedVerify != nil && rnd == bp.fixedVerify.round {
		return bp.fixedVerify.verify(rnd, sig)
	}
	return verifyQuicknetSig(rnd, sig, bp.pkAff, bp.negG2Gen)
}

func (bp *beaconProcessor) markDone() {
	bp.doneOnce.Do(func() {
		close(bp.doneCh)
	})
}

func (bp *beaconProcessor) waitAsync() {
	bp.verifyWG.Wait()
}

func (bp *beaconProcessor) emitJSON(b beaconOut) {
	enc, _ := json.Marshal(b)
	bp.mu.Lock()
	defer bp.mu.Unlock()
	fmt.Fprintln(bp.out, string(enc))
	if bp.outRegular {
		if f, ok := bp.out.(*os.File); ok {
			_ = f.Sync()
		}
	}
}

// handlePacket processes one raw beacon payload. Returns true when target/count stop criteria are reached.
func (bp *beaconProcessor) handlePacket(data []byte, source string, rx time.Time) bool {
	return bp.handlePacketWithSlot(data, source, rx, false)
}

func (bp *beaconProcessor) handlePacketWithSlot(data []byte, source string, rx time.Time, slotHeld bool) bool {
	releaseSlot := func() {
		if slotHeld {
			<-bp.verifySem
			slotHeld = false
		}
	}
	defer releaseSlot()
	rnd, sig, err := decodeBeaconPacket(data)
	if err != nil {
		return false
	}
	if bp.targetRound > 0 && rnd != bp.targetRound {
		return false
	}
	bp.mu.Lock()
	if bp.rw.maxRound > 128 && rnd < bp.rw.maxRound-128 {
		bp.mu.Unlock()
		return false
	}
	if bp.rw.seen[rnd] {
		bp.mu.Unlock()
		return false
	}
	if bp.optimistic {
		sigKey := string(sig)
		if _, dup := bp.optSeen[sigKey]; dup {
			bp.mu.Unlock()
			return false
		}
		// Bound concurrent BLS12-381 verifications BEFORE mutating optSeen so a saturated
		// verifier never poisons dedup and suppresses a genuine beacon retry.
		if !slotHeld {
			select {
			case bp.verifySem <- struct{}{}:
			default:
				bp.mu.Unlock()
				if bp.errOut != nil {
					fmt.Fprintf(bp.errOut, "[pubsub] DROPPED unverified packet for round %d from %s (verifier busy)\n", rnd, source)
				}
				return false
			}
		} else {
			// Transfer ownership of the already-acquired verifySem slot to the async goroutine.
			slotHeld = false
		}
		if len(bp.optSeen) >= optSeenCap && len(bp.optRing) > 0 {
			// Fixed-size FIFO ring eviction preserves recent dedup entries under single-round floods.
			oldest := bp.optRing[bp.optHead]
			bp.optRing[bp.optHead] = sigKey
			bp.optHead = (bp.optHead + 1) % len(bp.optRing)
			if oldest != sigKey {
				delete(bp.optSeen, oldest)
			}
		} else {
			bp.optRing = append(bp.optRing, sigKey)
		}
		bp.optSeen[sigKey] = rnd
		bp.mu.Unlock()

		sigHex := hex.EncodeToString(sig)
		hsum := sha256.Sum256(sig)
		randHex := hex.EncodeToString(hsum[:])
		t0 := quicknetGenesis + int64(rnd-1)*quicknetPeriod
		offMs := float64(rx.UnixNano()-t0*1e9) / 1e6
		f := false
		bp.emitJSON(beaconOut{
			Round:      rnd,
			Signature:  sigHex,
			Randomness: randHex,
			Source:     source,
			RxMs:       rx.UnixMilli(),
			OffsetMs:   offMs,
			Verified:   &f,
		})

		bp.verifyWG.Add(1)
		go func() {
			defer bp.verifyWG.Done()
			defer func() { <-bp.verifySem }()
			if !bp.verifySig(rnd, sig) {
				if bp.errOut != nil {
					fmt.Fprintf(bp.errOut, "[pubsub] REJECTED invalid BLS signature (async) for round %d from %s\n", rnd, source)
				}
				return
			}
			bp.mu.Lock()
			accepted := bp.rw.accept(rnd)
			done := false
			if accepted {
				bp.emitted++
				done = (bp.targetRound > 0 && rnd == bp.targetRound) || (bp.count > 0 && bp.emitted >= bp.count)
			}
			bp.mu.Unlock()
			if !accepted {
				return
			}
			t := true
			bp.emitJSON(beaconOut{
				Round:      rnd,
				Signature:  sigHex,
				Randomness: randHex,
				Source:     source,
				RxMs:       rx.UnixMilli(),
				OffsetMs:   offMs,
				Verified:   &t,
			})
			if done {
				bp.markDone()
			}
		}()
		return false
	}
	bp.mu.Unlock()

	if !bp.verifySig(rnd, sig) {
		if bp.errOut != nil {
			fmt.Fprintf(bp.errOut, "[pubsub] REJECTED invalid BLS signature for round %d from %s\n", rnd, source)
		}
		return false
	}
	bp.mu.Lock()
	if !bp.rw.accept(rnd) {
		bp.mu.Unlock()
		return false
	}
	bp.emitted++
	done := (bp.targetRound > 0 && rnd == bp.targetRound) || (bp.count > 0 && bp.emitted >= bp.count)
	bp.mu.Unlock()

	hsum := sha256.Sum256(sig)
	t0 := quicknetGenesis + int64(rnd-1)*quicknetPeriod
	offMs := float64(rx.UnixNano()-t0*1e9) / 1e6
	bp.emitJSON(beaconOut{
		Round:      rnd,
		Signature:  hex.EncodeToString(sig),
		Randomness: hex.EncodeToString(hsum[:]),
		Source:     source,
		RxMs:       rx.UnixMilli(),
		OffsetMs:   offMs,
	})
	return done
}

// newHost creates a client-only libp2p host restricted to TCP so unused
// outbound transports (WebRTC/DTLS/STUN, QUIC, WebSocket, WebTransport) are
// disabled.
func newHost() (host.Host, error) {
	return libp2p.New(
		libp2p.NoListenAddrs,
		libp2p.NoTransports,
		libp2p.Transport(tcp.NewTCPTransport),
	)
}

func run() int {
	targetRound := flag.Uint64("round", 0, "exit immediately after emitting this specific round (0 = stream)")
	count := flag.Int("count", 0, "stop after emitting N beacons (0 = unlimited)")
	relays := flag.String("relays", "api2.drand.sh,api.drand.sh,api3.drand.sh", "comma-separated dnsaddr relay hosts")
	timeout := flag.Duration("timeout", 0, "optional max runtime before exiting (e.g. 60s)")
	optimistic := flag.Bool("optimistic", false, "opt-in: emit decoded beacon immediately with verified=false and verify BLS12-381 asynchronously")
	flag.Parse()

	pkAff, negG2Gen, err := loadQuicknetKeys()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] %v\n", err)
		return 1
	}

	var ctx context.Context
	var cancel context.CancelFunc
	if *timeout > 0 {
		ctx, cancel = context.WithTimeout(context.Background(), *timeout)
	} else {
		ctx, cancel = context.WithCancel(context.Background())
	}
	defer cancel()

	h, err := newHost()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] libp2p.New: %v\n", err)
		return 1
	}
	defer h.Close()

	topicName := "/drand/pubsub/v0.0.0/" + quicknetChain
	bp := newBeaconProcessor(&pkAff, &negG2Gen, *targetRound, *count, *optimistic, os.Stdout, os.Stderr)
	var tracerClosed sync.Mutex
	tracerStop := false

	gsParams := pubsub.DefaultGossipSubParams()
	gsParams.D = 14
	gsParams.Dlo = 8
	gsParams.Dhi = 20
	gsParams.Dlazy = 12
	gsParams.HeartbeatInterval = 150 * time.Millisecond
	tracer := &beaconRawTracer{
		topicName: topicName,
		onPacket: func(data []byte, from peer.ID, rx time.Time) {
			// Never block GossipSub processLoop on pairing verification: decode cheaply here and
			// dispatch bounded verification asynchronously so forged packets cannot stall heartbeats.
			rnd, _, err := decodeBeaconPacket(data)
			if err != nil || (*targetRound > 0 && rnd != *targetRound) {
				return
			}
			tracerClosed.Lock()
			if tracerStop {
				tracerClosed.Unlock()
				return
			}
			select {
			case bp.verifySem <- struct{}{}:
				cp := append([]byte(nil), data...)
				bp.verifyWG.Add(1)
				tracerClosed.Unlock()
				go func() {
					defer bp.verifyWG.Done()
					if bp.handlePacketWithSlot(cp, "pubsub-rpc/"+from.ShortString(), rx, true) {
						bp.markDone()
					}
				}()
			default:
				tracerClosed.Unlock()
			}
		},
	}
	defer func() {
		tracerClosed.Lock()
		tracerStop = true
		tracerClosed.Unlock()
		bp.waitAsync()
	}()
	ps, err := pubsub.NewGossipSub(ctx, h, pubsub.WithGossipSubParams(gsParams), pubsub.WithRawTracer(tracer))
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] NewGossipSub: %v\n", err)
		return 1
	}

	topic, err := ps.Join(topicName)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] Join: %v\n", err)
		return 1
	}
	sub, err := topic.Subscribe()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] Subscribe: %v\n", err)
		return 1
	}

	hosts := strings.Split(*relays, ",")
	peers := resolveDNSAddrs(ctx, hosts)
	if len(peers) == 0 {
		fmt.Fprintf(os.Stderr, "[pubsub] no peers resolved from %s\n", *relays)
		return 2
	}
	go func() {
		var wg sync.WaitGroup
		var mu sync.Mutex
		connected := 0
		for _, ai := range peers {
			wg.Add(1)
			go func(ai peer.AddrInfo) {
				defer wg.Done()
				cctx, ccancel := context.WithTimeout(ctx, 6*time.Second)
				defer ccancel()
				if err := h.Connect(cctx, ai); err != nil {
					fmt.Fprintf(os.Stderr, "[pubsub] connect %s failed: %v\n", ai.ID.ShortString(), err)
					return
				}
				mu.Lock()
				connected++
				mu.Unlock()
				fmt.Fprintf(os.Stderr, "[pubsub] connected %s (%v)\n", ai.ID.ShortString(), ai.Addrs)
			}(ai)
		}
		wg.Wait()
		fmt.Fprintf(os.Stderr, "[pubsub] ready: %d/%d relays connected, topic=%s\n", connected, len(peers), topicName)
	}()

	// Warm up pairing path with a valid compressed G1 point (no unbounded GC disable).
	if *targetRound > 0 {
		_, _, g1Gen, _ := bls.Generators()
		gb := g1Gen.Bytes()
		_ = bp.verifySig(*targetRound, gb[:])
	}
	// Wake sub.Next when raw tracer or async optimistic verification satisfies target/count.
	go func() {
		select {
		case <-bp.doneCh:
			cancel()
		case <-ctx.Done():
		}
	}()
	for {
		msg, err := sub.Next(ctx)
		if err != nil {
			select {
			case <-bp.doneCh:
				return 0
			default:
			}
			fmt.Fprintf(os.Stderr, "[pubsub] sub.Next: %v\n", err)
			return 0
		}
		rx := time.Now()
		if bp.handlePacket(msg.Data, "pubsub/"+msg.ReceivedFrom.ShortString(), rx) {
			return 0
		}
	}
}

func main() {
	os.Exit(run())
}
