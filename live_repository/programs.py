"""Original executable repair families. Each repair selects three documented behaviors."""

PROGRAMS = {
    "stride": '''
def solve(xs, mode, p):
    reverse, partial, counted = mode
    data = xs[::-1] if reverse else xs
    blocks = [data[i:i+p] for i in range(0, len(data), p)]
    if not partial:
        blocks = [b for b in blocks if len(b) == p]
    return [len(b)+b[0] if counted else sum(b) for b in blocks]
''',
    "inventory": '''
def solve(entries, mode, p):
    fold, debt, totals = mode
    out = {}
    for key, change in entries:
        key = key.lower() if fold else key
        amount = out.get(key, p) + change
        out[key] = amount if debt else max(0, amount)
    return sum(out.values()) if totals else sorted(out.items())
''',
    "records": '''
def solve(text, mode, p):
    semicolon, trim, omit = mode
    rows = [line.split(";" if semicolon else ",") for line in text.splitlines()]
    if trim:
        rows = [[cell.strip() for cell in row] for row in rows]
    if omit:
        rows = [row for row in rows if len(row) >= p and all(row)]
    return rows
''',
    "calendar": '''
import calendar
def solve(request, mode, p):
    year, month, day, offset = request
    end_anchor, roll, weekend = mode
    old_last = calendar.monthrange(year, month)[1]
    index = year * 12 + month - 1 + offset * p
    year, month = index // 12, index % 12 + 1
    last = calendar.monthrange(year, month)[1]
    if end_anchor and day == old_last:
        day = last
    elif day > last and roll:
        return [year + (month == 12), month % 12 + 1, day - last]
    else:
        day = min(day, last)
    if weekend and calendar.weekday(year, month, day) >= 5:
        day -= calendar.weekday(year, month, day) - 4
    return [year, month, day]
''',
    "allocation": '''
def solve(request, mode, p):
    total, weights = request
    even, last, receipt = mode
    if not weights:
        return []
    base = [total // len(weights)] * len(weights) if even else [total * w // sum(weights) for w in weights]
    remainder = total - sum(base)
    base[-1 if last else 0] += remainder
    return [[n + p, amount] for n, amount in enumerate(base)] if receipt else base
''',
    "versions": '''
def solve(request, mode, p):
    versions, limit = request
    suffix_ok, allow_equal, choose_oldest = mode
    pool = []
    for label in versions:
        main, marker, _ = label.partition("-")
        parts = tuple(map(int, main.split(".")))
        if (not marker or suffix_ok) and (parts < tuple(limit) or (allow_equal and parts == tuple(limit))):
            pool.append((parts, label))
    return (min(pool) if choose_oldest else max(pool))[1] if pool else None
''',
}
DESCRIPTIONS = {
    "stride": ("chunk numeric data", "forward / reverse; drop / include partial chunk; sum / length plus first value"),
    "inventory": ("replay stock ledger", "exact / lowercase keys; floor / allow negative; key amounts / total"),
    "records": ("parse stratified text records", "comma / semicolon; keep / trim spaces; keep / omit incomplete rows"),
    "calendar": ("move billing date by months", "ordinary / preserve month end; clamp / roll overflow; leave / move weekends back"),
    "allocation": ("split credits among accounts", "weighted / equal; remainder to first / last; plain / indexed receipt"),
    "versions": ("resolve package version under a limit", "stable only / accept prerelease; strict / inclusive bound; highest / oldest"),
}

# Public instances are chosen by exhaustive cross-mode output partitions before collection.
# Hidden requests are disjoint, exercise combined behaviors, and are never in model prompts.
def inputs(family, n):
    if family == "stride":
        public = [[a+n, b, c][:s] for a in (1,4) for b in (2,8) for c in (3,9) for s in (1,2,3)]
        hidden = [[n+2,9,5,7,6], [5,n+11,1,3,5,7], [n+9,14,6,2,1], []]
    elif family == "inventory":
        public = [[[a, x], [b, y]] for a in ("a","A") for b in ("a","b","A")
                  for x in (-10,2,4) for y in (-9,1,3)]
        hidden = [[["A",-15],["a",3],["K",2]], [["q",-10],["Q",1]], [["Q",4],["q",-11]], []]
    elif family == "records":
        public = [f"{a}{sep}{b}{tail}" for a in ("x", " x ") for sep in (",",";")
                  for b in ("", f"z{n}", " b ") for tail in ("",f"\nc{sep}d")]
        hidden = [f" q{n} , w \n,\nx;y",
                  f" j ; k{n} \n;\nx,y", f"k{n},\n t ; j ",
                  f"; m{n} ;\n{n},p, j "]
    elif family == "calendar":
        y = 2010+n
        public = [[year,m,d,k] for year in range(y,y+4) for m,d in
                  ((1,28),(1,29),(1,30),(1,31),(2,28),(3,31),(4,30),(5,31),(8,31),(9,30),(11,30))
                  for k in (-1,1,2)]
        hidden = [[year,m,d,k] for year in range(y+12,y+13) for m,d in ((1,27),(1,29),(1,30),(1,31),(2,27),(2,28),(3,30),(3,31),(4,29),(4,30),(5,31),(8,30),(8,31),(11,30)) for k in (-1,1,2)]
    elif family == "allocation":
        public = [[x+n, w] for x in range(1,8) for w in ([1,1],[1,2],[2,1],[1,1,2],[2,3,1],[1])]
        hidden = [[n+29,[2,5,3]],[n+37,[1,1,2,4]],[n+38,[6,3]],[n+55,[9,1,2]]]
    elif family == "versions":
        major=n+1
        public = [[[f"{major}.0",f"{major}.1"], [major,b]] for b in (0,1,2)]
        for b in (0,1,2,3):
            public.extend([[[f"{major}.0",f"{major}.2-rc"],[major,b]],
                           [[f"{major}.0-rc"],[major,b]],[[f"{major}.2"],[major,b]]])
        hidden = [[[f"{major}.0", f"{major}.2", f"{major}.3-b"], [major,4]],
                  [[f"{major}.0-b",f"{major}.2-b"],[major,2]],
                  [[f"{major}.2",f"{major}.3"],[major,2]],
                  [[f"{major}.3",f"{major}.4"],[major,1]]]
    return public, hidden
