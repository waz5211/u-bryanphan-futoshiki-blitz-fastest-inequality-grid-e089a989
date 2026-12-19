import os
import sys

# Futoshiki solver.
#
# Each cell keeps a bitmask of its still-possible values (bit v-1 = value v).
# A work queue propagates every domain shrink:
#   * a cell reduced to one value removes that value from its row and column;
#   * for an inequality a < b, a keeps only values below b's largest possible
#     value and b keeps only values above a's smallest possible value
#     (this carries bounds through empty cells, so long chains tighten fast).
# When the queue drains, rows and columns are scanned for hidden singles
# (a value that fits in only one cell of the row/column), which are assigned
# and propagated in turn.  Search then branches on the open cell with the
# fewest remaining values (ties: most inequality neighbours), copying the
# small domain list for each guess.

# Tables per grid size, built once and reused across the batch:
#   peers[n][cell]      -> tuple of other cells in its row and column
#   units[n]            -> tuple of rows then columns, each a tuple of cells
#   less_mask[n][k]     -> bits of values < k      (k in 1..n+1)
#   greater_mask[n][k]  -> bits of values > k      (k in 0..n)
_TABLES = {}


def tables(n):
    t = _TABLES.get(n)
    if t is None:
        peers = []
        for r in range(n):
            for c in range(n):
                ps = [r * n + cc for cc in range(n) if cc != c]
                ps += [rr * n + c for rr in range(n) if rr != r]
                peers.append(tuple(ps))
        units = []
        for r in range(n):
            units.append(tuple(r * n + c for c in range(n)))
        for c in range(n):
            units.append(tuple(r * n + c for r in range(n)))
        full = (1 << n) - 1
        less_mask = [0] * (n + 2)
        greater_mask = [0] * (n + 1)
        for k in range(n + 2):
            less_mask[k] = (1 << (k - 1)) - 1 if k >= 1 else 0
        for k in range(n + 1):
            greater_mask[k] = full & ~((1 << k) - 1)
        t = (peers, tuple(units), less_mask, greater_mask, full)
        _TABLES[n] = t
    return t


def solve(n, givens, ineqs):
    """givens: list of n*n ints (0 = empty). ineqs: list of (a, b), a < b.
    Returns the solved grid as a list of n*n ints."""
    peers, units, less_mask, greater_mask, full = tables(n)
    nn = n * n
    greater = [[] for _ in range(nn)]  # greater[a] = cells that must exceed a
    smaller = [[] for _ in range(nn)]  # smaller[b] = cells that must be below b
    degree = [0] * nn
    for a, b in ineqs:
        greater[a].append(b)
        smaller[b].append(a)
        degree[a] += 1
        degree[b] += 1
    greater = [tuple(g) for g in greater]
    smaller = [tuple(s) for s in smaller]

    dom0 = [full] * nn
    for i, v in enumerate(givens):
        if v:
            dom0[i] = 1 << (v - 1)

    def propagate(dom, stack):
        # Drain the work queue; return False on a contradiction.
        # `stack` holds cells whose domain just shrank (initially: all cells
        # that start constrained, or the single guessed cell).
        inq = bytearray(nn)
        for i in stack:
            inq[i] = 1
        while True:
            while stack:
                i = stack.pop()
                inq[i] = 0
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    # Singleton: its value leaves the row and column.
                    nd_bit = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd_bit
                            if pd == 0:
                                return False
                            dom[p] = pd
                            if not inq[p]:
                                inq[p] = 1
                                stack.append(p)
                # Inequality bounds through this cell.
                lo = (d & -d).bit_length()  # smallest possible value
                hi = d.bit_length()         # largest possible value
                if lo > 1:
                    keep = greater_mask[lo]
                    for g in greater[i]:
                        gd = dom[g]
                        ngd = gd & keep
                        if ngd != gd:
                            if ngd == 0:
                                return False
                            dom[g] = ngd
                            if not inq[g]:
                                inq[g] = 1
                                stack.append(g)
                if hi < n:
                    keep = less_mask[hi]
                    for s in smaller[i]:
                        sd = dom[s]
                        nsd = sd & keep
                        if nsd != sd:
                            if nsd == 0:
                                return False
                            dom[s] = nsd
                            if not inq[s]:
                                inq[s] = 1
                                stack.append(s)
            # Hidden singles: a value that fits in one cell of a row/column.
            found = False
            for unit in units:
                seen = 0       # values seen in some cell
                twice = 0      # values seen in at least two cells
                for i in unit:
                    d = dom[i]
                    twice |= seen & d
                    seen |= d
                if seen != full:
                    return False  # some value fits nowhere in this unit
                singles = seen & ~twice
                if singles:
                    for i in unit:
                        d = dom[i]
                        hit = d & singles
                        if hit and d != hit:
                            # Only this cell can take those values, so it
                            # cannot take any other value.
                            dom[i] = hit
                            if not inq[i]:
                                inq[i] = 1
                                stack.append(i)
                            found = True
            if not found:
                return True

    def search(dom):
        # Pick the open cell with fewest values (tie: highest degree).
        best = -1
        best_cnt = n + 1
        best_deg = -1
        for i in range(nn):
            d = dom[i]
            if d & (d - 1):
                cnt = d.bit_count()
                if cnt < best_cnt or (cnt == best_cnt and degree[i] > best_deg):
                    best = i
                    best_cnt = cnt
                    best_deg = degree[i]
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    if not propagate(dom0, list(range(nn))):
        return None
    solved = search(dom0)
    return [d.bit_length() for d in solved]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        nn = n * n
        givens = nums[pos:pos + nn]
        pos += nn
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        grid = solve(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            result = solve_batch(data)
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "w") as fh:
                fh.write(result)
    else:
        # Local use: read the batch from stdin, write grids to stdout.
        data = sys.stdin.buffer.read()
        if data.strip():
            sys.stdout.write(solve_batch(data))


if __name__ == "__main__":
    main()
