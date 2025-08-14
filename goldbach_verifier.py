
#!/usr/bin/env python3
"""
goldbach_verifier.py — Self-contained Goldbach verifier you can run locally.

Two modes:
  --mode mr     : Deterministic 64-bit Miller–Rabin. Constant memory, simple & fast.
  --mode sieve  : Segmented sieve. Bounded RAM per segment; good for large exhaustive ranges.

Examples:
  python goldbach_verifier.py --start 1000000 --end 2000000 --mode mr
  python goldbach_verifier.py --start 4 --end 100000000 --mode sieve --segment-size 50000000 --out pairs.csv

No external packages needed (pure standard library).
"""

import argparse, math, time, csv, sys
from typing import List, Tuple, Optional, Dict

# -------------------- Deterministic Miller–Rabin (64-bit) --------------------
def _mr_round(a: int, d: int, n: int, s: int) -> bool:
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = (x * x) % n
        if x == n - 1:
            return True
    return False

def is_prime_mr(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
    if n in small:
        return True
    for p in small:
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # Deterministic for all 64-bit integers with these bases
    for a in (2, 3, 5, 7, 11, 13, 17):
        if a % n and not _mr_round(a, d, n, s):
            return False
    return True

# -------------------- Simple sieve to build base primes --------------------
def simple_sieve(limit: int) -> List[int]:
    if limit < 2:
        return []
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(4, limit + 1, 2):
        sieve[i] = 0
    r = int(math.isqrt(limit))
    for p in range(3, r + 1, 2):
        if sieve[p]:
            step = p * 2
            start = p * p
            sieve[start:limit + 1:step] = b"\x00" * (((limit - start)//step) + 1)
    return [2] + [i for i in range(3, limit + 1, 2) if sieve[i]]

# -------------------- Segmented sieve for [low, high] --------------------
def segmented_sieve(low: int, high: int, base_primes: List[int]) -> bytearray:
    size = max(0, high - low + 1)
    flags = bytearray(b"\x01") * size
    # handle < 2
    if low == 0:
        if size > 0: flags[0] = 0
        if size > 1: flags[1] = 0
    elif low == 1 and size > 0:
        flags[0] = 0
    for p in base_primes:
        p2 = p * p
        if p2 > high:
            break
        start = max(p2, ((low + p - 1) // p) * p)
        for m in range(start, high + 1, p):
            flags[m - low] = 0
    return flags

# -------------------- mod-6 candidate residues --------------------
def residues_for(N: int):
    r = N % 6
    if r == 0:
        return (1, 5)
    if r == 2:
        return (1,)  # plus p=3 branch
    if r == 4:
        return (5,)  # plus p=3 branch
    raise ValueError("N must be even")

def start_at_or_below_with_residue(upper: int, r: int, m: int = 6) -> int:
    return upper - ((upper - r) % m)

# -------------------- Goldbach search (MR) --------------------
def goldbach_pair_mr(N: int) -> Optional[Tuple[int, int]]:
    if N == 4:
        return (2, 2)
    if N == 6:
        return (3, 3)
    r = N % 6
    if r in (2, 4):
        q = N - 3
        if q >= 3 and is_prime_mr(q):
            return (3, q)
    half = N // 2
    for res in residues_for(N):
        p = start_at_or_below_with_residue(half, res, 6)
        while p >= 3:
            q = N - p
            if is_prime_mr(p) and is_prime_mr(q):
                return (p, q)
            p -= 6
    return None

# -------------------- Goldbach search (segmented sieve) --------------------
def goldbach_pair_segmented(N: int, base_primes: List[int], segment_size: int) -> Optional[Tuple[int, int]]:
    if N == 4:
        return (2, 2)
    if N == 6:
        return (3, 3)

    cache: Dict[Tuple[int, int], bytearray] = {}

    def is_prime_in_segment(n: int) -> bool:
        seg_low = (n // segment_size) * segment_size
        seg_high = seg_low + segment_size - 1
        key = (seg_low, seg_high)
        ba = cache.get(key)
        if ba is None:
            ba = segmented_sieve(seg_low, seg_high, base_primes)
            cache[key] = ba
        return ba[n - seg_low] == 1

    r = N % 6
    if r in (2, 4):
        q = N - 3
        if q >= 3 and is_prime_in_segment(3) and is_prime_in_segment(q):
            return (3, q)

    half = N // 2
    for res in residues_for(N):
        p = start_at_or_below_with_residue(half, res, 6)
        while p >= 3:
            q = N - p
            if is_prime_in_segment(p) and is_prime_in_segment(q):
                return (p, q)
            p -= 6
    return None

# -------------------- Main driver --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True, help="Start even N (>=4).")
    ap.add_argument("--end", type=int, required=True, help="End even N (>=start).")
    ap.add_argument("--mode", choices=["mr", "sieve"], default="mr", help="Primality backend.")
    ap.add_argument("--segment-size", type=int, default=50_000_000, help="Segment span for sieve mode (integers per window).")
    ap.add_argument("--out", type=str, default="", help="Optional CSV output for (N,p,q).")
    ap.add_argument("--progress-every", type=int, default=200000, help="Print progress every k even N.")
    args = ap.parse_args()

    startN = max(4, args.start - (args.start % 2))  # ensure even
    endN = args.end if args.end % 2 == 0 else args.end - 1
    if endN < startN:
        print("Empty range.", file=sys.stderr)
        sys.exit(1)

    writer = None
    f = None
    if args.out:
        f = open(args.out, "w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(["N", "p", "q", "N%6", "p%6", "q%6", "midgap"])

    t0 = time.time()

    base_primes: List[int] = []
    if args.mode == "sieve":
        root = int(math.isqrt(endN)) + 1
        base_primes = simple_sieve(root)
        print(f"[sieve] base primes up to sqrt(end)={root}: {len(base_primes)} primes", flush=True)

    checked = 0
    first_fail = None
    max_midgap = 0
    max_midgap_N = None

    for N in range(startN, endN + 1, 2):
        if args.mode == "mr":
            pq = goldbach_pair_mr(N)
        else:
            pq = goldbach_pair_segmented(N, base_primes, args.segment_size)

        if pq is None:
            first_fail = N
            print(f"[FAIL] No pair for N={N}", flush=True)
            break

        p, q = pq
        checked += 1

        midgap = abs(p - N/2)
        if midgap > max_midgap:
            max_midgap = midgap
            max_midgap_N = N

        if writer:
            writer.writerow([N, p, q, N % 6, p % 6, q % 6, int(midgap)])

        if args.progress_every and (checked % args.progress_every == 0):
            elapsed = time.time() - t0
            print(f"[{args.mode}] {checked} evens (up to N={N}) in {elapsed:.1f}s", flush=True)

    if f:
        f.close()

    elapsed = time.time() - t0
    print("---- Summary ----")
    print(f"Range: [{startN}, {endN}] (even only)")
    print(f"Mode: {args.mode}")
    print(f"Checked even N: {checked}")
    print(f"All passed: {first_fail is None}")
    if first_fail is not None:
        print(f"First failure N: {first_fail}")
    print(f"Max |p - N/2|: {int(max_midgap)} at N={max_midgap_N}")
    print(f"Elapsed: {elapsed:.2f}s")

if __name__ == "__main__":
    main()
