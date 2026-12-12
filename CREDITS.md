# Credits & References

- **[ecdlp.live](https://ecdlp.live)** — Public daily elliptic-curve discrete-logarithm benchmark and challenge specifications.
- **League of Entropy / [drand](https://drand.love)** — Public `quicknet` unchained BLS12-381 randomness beacon and libp2p GossipSub network.
- **Paul C. van Oorschot & Michael J. Wiener** — *Parallel Collision Search with Cryptanalytic Applications* (Journal of Cryptology, 1999), the parallel distinguished-point collision search used in `bn96` and `eccp109`.
- **Daniel J. Bernstein & Tanja Lange** — *Computing Small Discrete Logarithms Faster* (INDOCRYPT 2012), the precomputed Pollard's rho method used across `pre.c`, `pre64.cu`, `pre80.cu`, `pre96.cu`, `bn96`, and `eccp109`.
- **RFC 9380** — *Hashing to Elliptic Curves* (`SSWU` / `SVDW` challenge derivation in `derive_q.py` and `submit_bn96.py`).
- **ConsenSys `gnark-crypto` & `go-libp2p`** — BLS12-381 signature verification and GossipSub networking in `tools/drand_pubsub`.
