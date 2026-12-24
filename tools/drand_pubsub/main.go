package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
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
	if !sigAff.IsInSubGroup() || sigAff.IsInfinity() {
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

func resolveDNSAddrs(ctx context.Context, hosts []string) []peer.AddrInfo {
	var out []peer.AddrInfo
	seen := map[peer.ID]bool{}
	for _, h := range filterNonEmpty(hosts) {
		dctx, dcancel := context.WithTimeout(ctx, 5*time.Second)
		txts, err := net.DefaultResolver.LookupTXT(dctx, "_dnsaddr."+h)
		dcancel()
		if err != nil {
			fmt.Fprintf(os.Stderr, "[pubsub] TXT _dnsaddr.%s err: %v\n", h, err)
			continue
		}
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
			if err != nil || seen[ai.ID] {
				continue
			}
			seen[ai.ID] = true
			out = append(out, *ai)
		}
	}
	return out
}

type beaconOut struct {
	Round      uint64  `json:"round"`
	Signature  string  `json:"signature"`
	Randomness string  `json:"randomness"`
	Source     string  `json:"source"`
	RxMs       int64   `json:"rx_ms"`
	OffsetMs   float64 `json:"offset_ms"`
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

func main() {
	targetRound := flag.Uint64("round", 0, "exit immediately after emitting this specific round (0 = stream)")
	count := flag.Int("count", 0, "stop after emitting N beacons (0 = unlimited)")
	relays := flag.String("relays", "api2.drand.sh,api.drand.sh,api3.drand.sh", "comma-separated dnsaddr relay hosts")
	timeout := flag.Duration("timeout", 0, "optional max runtime before exiting (e.g. 60s)")
	flag.Parse()

	pkBytes, err := hex.DecodeString(quicknetPubKey)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] bad quicknet pubkey hex: %v\n", err)
		os.Exit(1)
	}
	var pkAff bls.G2Affine
	if _, err := pkAff.SetBytes(pkBytes); err != nil || !pkAff.IsInSubGroup() {
		fmt.Fprintf(os.Stderr, "[pubsub] invalid quicknet G2 pubkey: %v\n", err)
		os.Exit(1)
	}
	_, _, _, g2Gen := bls.Generators()
	var negG2Gen bls.G2Affine
	negG2Gen.Neg(&g2Gen)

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
		os.Exit(1)
	}
	defer h.Close()

	gsParams := pubsub.DefaultGossipSubParams()
	gsParams.D = 14
	gsParams.Dlo = 8
	gsParams.Dhi = 20
	gsParams.Dlazy = 12
	ps, err := pubsub.NewGossipSub(ctx, h, pubsub.WithGossipSubParams(gsParams))
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] NewGossipSub: %v\n", err)
		os.Exit(1)
	}

	topicName := "/drand/pubsub/v0.0.0/" + quicknetChain
	topic, err := ps.Join(topicName)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] Join: %v\n", err)
		os.Exit(1)
	}
	sub, err := topic.Subscribe()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[pubsub] Subscribe: %v\n", err)
		os.Exit(1)
	}

	hosts := strings.Split(*relays, ",")
	peers := resolveDNSAddrs(ctx, hosts)
	if len(peers) == 0 {
		fmt.Fprintf(os.Stderr, "[pubsub] no peers resolved from %s\n", *relays)
		os.Exit(2)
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

	emitted := 0
	rw := newRoundWindow()
	for {
		msg, err := sub.Next(ctx)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[pubsub] sub.Next: %v\n", err)
			return
		}
		rx := time.Now()
		rnd, sig, err := decodeBeaconPacket(msg.Data)
		if err != nil {
			continue
		}
		if *targetRound > 0 && rnd != *targetRound {
			continue
		}
		if rw.maxRound > 128 && rnd < rw.maxRound-128 {
			continue
		}
		if rw.seen[rnd] {
			continue
		}
		if !verifyQuicknetSig(rnd, sig, &pkAff, &negG2Gen) {
			fmt.Fprintf(os.Stderr, "[pubsub] REJECTED invalid BLS signature for round %d from %s\n",
				rnd, msg.ReceivedFrom.ShortString())
			continue
		}
		if !rw.accept(rnd) {
			continue
		}
		hsum := sha256.Sum256(sig)
		t0 := quicknetGenesis + int64(rnd-1)*quicknetPeriod
		offMs := float64(rx.UnixNano()-t0*1e9) / 1e6
		out := beaconOut{
			Round:      rnd,
			Signature:  hex.EncodeToString(sig),
			Randomness: hex.EncodeToString(hsum[:]),
			Source:     "pubsub/" + msg.ReceivedFrom.ShortString(),
			RxMs:       rx.UnixMilli(),
			OffsetMs:   offMs,
		}
		enc, _ := json.Marshal(out)
		fmt.Println(string(enc))
		os.Stdout.Sync()
		emitted++
		if (*targetRound > 0 && rnd == *targetRound) || (*count > 0 && emitted >= *count) {
			return
		}
	}
}
