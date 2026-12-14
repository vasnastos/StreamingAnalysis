#!/usr/bin/env python3
"""
Ανάλυση των ροών ανά πρωτόκολλο (TCP, UDP, ICMP) και ημέρα, και σύγκριση των ημερών.

Χρήση:
    python3 analysis.py Conversations_15min/conversations_2026*.csv.gz        # όλες οι ροές του 15λέπτου
    python3 analysis.py Conversations_15min/conversations_20260609.csv.gz     # μία μέρα
    python3 analysis.py Conversations/first_5000_flows_*.csv --out-dir Analysis_first_5000
    python3 analysis.py ... --groups TCP                                       # μόνο ένα πρωτόκολλο

Δέχεται τα CSV του pcap_conversations.py (όλες οι ροές, .csv ή .csv.gz) και του pcap_first_flows.py:
έχουν τις ίδιες στήλες. Τα αποτελέσματα γράφονται στον φάκελο Analysis/ (ή --out-dir):
    Analysis/TCP/<ημέρα>/<ημέρα>_*     η ανάλυση κάθε μέρας
    Analysis/TCP/week_*                  η σύγκριση των ημερών (το ίδιο για UDP και ICMP)
    Analysis/week_protocols.csv / .png   τα πρωτόκολλα κάθε μέρας

Γραμμένο ώστε να αντέχει δεκάδες εκατομμύρια ροές την ημέρα (π.χ. 30–41 εκατ. ροές TCP):
  - Κάθε CSV διαβάζεται σε κομμάτια (chunks) και κρατούνται μόνο οι αριθμητικές στήλες, σε πίνακες numpy·
    οι διευθύνσεις γίνονται ένας αριθμός (hash) ανά ζεύγος.
  - Αναλύεται ένα πρωτόκολλο κάθε φορά: το CSV κάθε μέρας διαβάζεται μία φορά ανά πρωτόκολλο.
  - Για τη σύγκριση των ημερών κρατιούνται από κάθε μέρα μόνο οι διακριτές τιμές των byte με το πλήθος τους.
    Από αυτές υπολογίζονται ακριβώς οι διάμεσοι, τα ποσοστημόρια και οι έλεγχοι Kolmogorov–Smirnov και
    Mann–Whitney, χωρίς να ενωθούν εκατομμύρια ροές σε έναν πίνακα.
  - Τα .gz αποσυμπιέζονται από το pigz ή το gzip, αν υπάρχουν, σε ξεχωριστή διεργασία.
Μνήμη: περίπου 1 GB συν ~180 byte ανά ροή του πρωτοκόλλου που αναλύεται (π.χ. 41 εκατ. ροές TCP ~ 8 GB).
Χρόνος: περίπου 15–20 λεπτά ανά μέρα του 15λέπτου του MAWI (70–78 εκατ. ροές).
Στα λίγα δεδομένα (π.χ. τις 5.000 ροές) τα αποτελέσματα είναι ίδια με της προηγούμενης έκδοσης.
"""
import argparse
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")  # τα διαγράμματα αποθηκεύονται ως png, δεν χρειάζεται οθόνη (π.χ. στον server)
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sps

# Στόχος: τα συνολικά byte της ροής
TARGET = "Bytes"
# Μετρούμενα μεγέθη κάθε ροής. Οι θύρες και το Stream ID είναι αναγνωριστικά (όχι μετρήσεις),
# γι' αυτό δεν μπαίνουν στις συσχετίσεις.
MEASURED = ["Packets", "Bytes", "Packets A → B", "Bytes A → B", "Packets B → A", "Bytes B → A",
            "Duration", "Bits/s A → B", "Bits/s B → A"]
STAT_COLUMNS = ["Packets", "Bytes", "Packets A → B", "Bytes A → B", "Packets B → A", "Bytes B → A",
                "Rel Start", "Duration"]
# Ομάδες πρωτοκόλλων για την ανάλυση (το ICMPv6 είναι το ICMP του IPv6)
PROTOCOL_GROUPS = {"TCP": ["TCP"], "UDP": ["UDP"], "ICMP": ["ICMP", "ICMPv6"]}
GROUP_COLORS = {"TCP": "#2a78d6", "UDP": "#eb6834", "ICMP": "#1baf7a", "Other": "#a3a29c"}
MIN_FLOWS = 50          # κάτω από τόσες ροές μια ομάδα πρωτοκόλλων δεν αναλύεται
CHUNK = 2_000_000       # γραμμές του CSV ανά κομμάτι
TOP_PAIRS = 10          # ζεύγη διευθύνσεων με τα περισσότερα byte, ανά μέρα
PAIR_CANDIDATES = 200   # ανά κομμάτι, για τόσα ζεύγη κρατιούνται οι διευθύνσεις (για τα ονόματα των top ζευγών)
EXACT_N = 10_000        # ως τόσες τιμές ανά δείγμα οι έλεγχοι KS και Mann–Whitney γίνονται απευθείας με το scipy

# Στήλη του CSV -> (όνομα πίνακα, τύπος). Οι αριθμοί πακέτων χωρούν σε uint32.
NUMERIC = {"Packets": ("pk", np.uint32), "Bytes": ("by", np.int64),
           "Stream ID": ("sid", np.float64),
           "Packets A → B": ("pab", np.uint32), "Bytes A → B": ("bab", np.int64),
           "Packets B → A": ("pba", np.uint32), "Bytes B → A": ("bba", np.int64),
           "Rel Start": ("rel", np.float64), "Duration": ("dur", np.float64),
           "Bits/s A → B": ("bps_ab", np.float64), "Bits/s B → A": ("bps_ba", np.float64)}
COLUMN_OF = {a: c for c, (a, _) in NUMERIC.items()}
READ_DTYPES = {"Network": "category", "Protocol": "category", "Address A": "object", "Address B": "object",
               "Packets": "int64", "Bytes": "int64", "Stream ID": "float64",
               "Packets A → B": "int64", "Bytes A → B": "int64", "Packets B → A": "int64", "Bytes B → A": "int64",
               "Rel Start": "float64", "Duration": "float64", "Bits/s A → B": "float64", "Bits/s B → A": "float64"}

WEEKDAY_COLOR = "#2a78d6"   # καθημερινές
WEEKEND_COLOR = "#eb6834"   # Σαββατοκύριακο
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def fmt(v):
    """Αριθμός για τίτλους και εκτυπώσεις: χωρίς επιστημονική μορφή για μεγάλες τιμές."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.4g}"
    return str(v)


def memory_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


# Στο Linux (glibc), οι μεγάλοι πίνακες που ελευθερώνονται δεν επιστρέφουν πάντα στο σύστημα: η μνήμη
# μένει δεσμευμένη και, όταν δημιουργούνται νέοι μεγάλοι πίνακες, η κατανάλωση σχεδόν διπλασιάζεται.
# Με σταθερό όριο mmap (1 MB) κάθε μεγάλος πίνακας επιστρέφει στο σύστημα μόλις ελευθερωθεί, και το
# malloc_trim επιστρέφει ό,τι άλλο έχει μείνει ελεύθερο. Σε άλλα συστήματα απλώς δεν κάνουν τίποτα.
try:
    import ctypes
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallopt(-3, 1 << 20)                      # M_MMAP_THRESHOLD = 1 MB
except (OSError, AttributeError):
    _libc = None


def release_memory():
    if _libc is not None:
        _libc.malloc_trim(0)


def day_of(path):
    """Η ημερομηνία από το όνομα του αρχείου, π.χ. conversations_20260609.csv.gz -> 20260609."""
    m = re.search(r"(20\d{6})", os.path.basename(path)) or re.search(r"(20\d{6})", path)
    return m.group(1) if m else os.path.basename(path).split(".")[0]


def day_label(day):
    date = datetime.strptime(day, "%Y%m%d") if re.fullmatch(r"20\d{6}", day) else None
    return date, (date.strftime("%a %d/%m") if date else day)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def print_table(t):
    print(t.map(fmt).to_string() if hasattr(t, "map") else t.applymap(fmt).to_string())


# ---------------------------------------------------------------------------
# Ανάγνωση
# ---------------------------------------------------------------------------
def open_csv(path):
    """Το CSV (ή ροή byte για τα .gz) και η διεργασία που το αποσυμπιέζει (ή None)."""
    if path.endswith(".gz"):
        tool = shutil.which("pigz") or shutil.which("gzip")
        if tool:
            proc = subprocess.Popen([tool, "-dc", path], stdout=subprocess.PIPE, bufsize=1 << 20)
            return proc.stdout, proc
    return path, None


def csv_columns(path):
    src, proc = open_csv(path)
    cols = pd.read_csv(src, nrows=0, encoding="utf-8-sig").columns
    if proc:
        proc.kill()
        proc.wait()
    return list(cols)


def pair_hash(a, b):
    """Ένας αριθμός ανά ζεύγος διευθύνσεων, ίδιος προς τις δύο κατευθύνσεις (A,B) και (B,A)."""
    ha = pd.util.hash_pandas_object(a, index=False).to_numpy()
    hb = pd.util.hash_pandas_object(b, index=False).to_numpy()
    with np.errstate(over="ignore"):
        return ha + hb                              # πρόσθεση modulo 2^64: συμμετρική


def pair_name(a, b):
    """Οι δύο διευθύνσεις με σταθερή σειρά (όπως min/max του pandas: οι κενές τιμές αγνοούνται)."""
    x = [v for v in (a, b) if isinstance(v, str)]
    if not x:
        return np.nan, np.nan
    return min(x), max(x)


class Flows:
    """Οι ροές μιας ομάδας πρωτοκόλλων για μία μέρα, ως πίνακες numpy (ένας ανά στήλη)."""


def read_day(path, members, collect_other=False, chunksize=CHUNK, verbose=True):
    """Διαβάζει το CSV μιας μέρας και κρατά τις ροές των πρωτοκόλλων members (None = όλες).
    Επιστρέφει (ροές, πληροφορίες της μέρας, ροές «Other» για τη σύγκριση πρωτοκόλλων ή None)."""
    known = [m for ms in PROTOCOL_GROUPS.values() for m in ms]
    cols = csv_columns(path)
    usecols = [c for c in READ_DTYPES if c in cols]
    has_proto = "Protocol" in cols
    src, proc = open_csv(path)
    parts = {a: [] for a, _ in NUMERIC.values()}
    v6_parts, pair_parts = [], []
    labels = {}                                     # hash ζεύγους -> (διεύθυνση 1, διεύθυνση 2)
    others = []
    tot_f = tot_p = tot_b = 0
    start = time.time()
    reader = pd.read_csv(src, usecols=usecols, dtype={c: READ_DTYPES[c] for c in usecols},
                         chunksize=chunksize, encoding="utf-8-sig")
    for ch in reader:
        tot_f += len(ch)
        tot_p += int(ch["Packets"].sum())
        tot_b += int(ch[TARGET].sum())
        if has_proto and members is not None:
            g = ch[ch["Protocol"].isin(members).to_numpy()]
        else:
            g = ch
        if collect_other and has_proto:
            o = ch[~ch["Protocol"].isin(known).to_numpy()]
            if len(o):
                others.append(o[[c for c in ["Network", "Protocol", "Packets", TARGET, "Packets A → B",
                                             "Packets B → A", "Duration"] if c in o]].copy())
        if not len(g):
            continue
        for col, (a, dt) in NUMERIC.items():
            if col in g:                           # αντίγραφο: δεν κρατά ζωντανό τον πίνακα του κομματιού
                parts[a].append(np.array(g[col].to_numpy(), dtype=dt, copy=True))
            else:
                parts[a].append(np.full(len(g), np.nan) if dt == np.float64 else np.zeros(len(g), dt))
        v6_parts.append((g["Network"] == "IPv6").to_numpy() if "Network" in g else np.zeros(len(g), bool))
        if "Address A" in g:
            ph = pair_hash(g["Address A"], g["Address B"])
            pair_parts.append(ph)
            # Τα ονόματα των ζευγών με τα περισσότερα byte σε αυτό το κομμάτι
            u, first, inv = np.unique(ph, return_index=True, return_inverse=True)
            s = np.bincount(inv, weights=g[TARGET].to_numpy(dtype=np.float64))
            for k in np.argsort(s)[::-1][:PAIR_CANDIDATES]:
                if u[k] not in labels:
                    i = first[k]
                    labels[u[k]] = pair_name(g["Address A"].iat[i], g["Address B"].iat[i])
        if verbose and tot_f % (5 * chunksize) < chunksize:
            print(f"    {tot_f:,} γραμμές ({timedelta(seconds=int(time.time() - start))}, "
                  f"μνήμη {memory_gb():.1f} GB)", flush=True)
    if proc:
        proc.wait()

    del reader, ch, g
    release_memory()
    f = Flows()
    for a in parts:                                 # ένωση των κομματιών, μία στήλη τη φορά
        setattr(f, a, np.concatenate(parts[a]) if parts[a] else np.zeros(0, dtype=dict(NUMERIC.values())[a]))
        parts[a] = None
        release_memory()
    f.v6 = np.concatenate(v6_parts) if v6_parts else np.zeros(0, bool)
    f.pair = np.concatenate(pair_parts) if pair_parts else None
    f.labels = labels
    f.path, f.members = path, members

    # Σειρά έναρξης (Rel Start, και Stream ID όταν ισοβαθμούν), όπως η προηγούμενη έκδοση
    n = len(f.rel)
    if n > 1:
        sid = np.where(np.isnan(f.sid), np.inf, f.sid)
        ok = np.all((f.rel[1:] > f.rel[:-1]) | ((f.rel[1:] == f.rel[:-1]) & (sid[1:] >= sid[:-1])))
        if not ok:
            order = np.lexsort((sid, f.rel))
            for a in list(parts) + ["v6"] + (["pair"] if f.pair is not None else []):
                setattr(f, a, getattr(f, a)[order])
        del sid
    info = {"all_flows": tot_f, "all_packets": tot_p, "all_bytes": tot_b,
            "seconds": time.time() - start}
    other = pd.concat(others, ignore_index=True) if others else None
    return f, info, other


def resolve_labels(path, members, wanted, chunksize=CHUNK):
    """Δεύτερο πέρασμα, μόνο αν λείπουν ονόματα: οι διευθύνσεις των ζευγών με hash στο wanted."""
    wanted = set(wanted)
    found = {}
    src, proc = open_csv(path)
    cols = csv_columns(path)
    use = [c for c in ["Protocol", "Address A", "Address B"] if c in cols]
    for ch in pd.read_csv(src, usecols=use, dtype={c: "object" for c in use}, chunksize=chunksize,
                          encoding="utf-8-sig"):
        if "Protocol" in ch and members is not None:
            ch = ch[ch["Protocol"].isin(members).to_numpy()]
        ph = pair_hash(ch["Address A"], ch["Address B"])
        for i in np.flatnonzero(np.isin(ph, list(wanted - set(found)))):
            found.setdefault(ph[i], pair_name(ch["Address A"].iat[i], ch["Address B"].iat[i]))
        if len(found) == len(wanted):
            break
    if proc:
        proc.kill()
        proc.wait()
    return found


# ---------------------------------------------------------------------------
# Βοηθητικά: συσχέτιση, και στατιστικά από «διακριτές τιμές + πλήθος»
# ---------------------------------------------------------------------------
def pearson(x, y, block=1 << 22):
    """Συσχέτιση Pearson στα ζεύγη όπου και οι δύο τιμές υπάρχουν (όπως το pandas), με αθροίσματα float64."""
    n = len(x)
    cnt = 0
    sx = sy = 0.0
    for i in range(0, n, block):
        a = x[i:i + block].astype(np.float64)
        b = y[i:i + block].astype(np.float64)
        m = ~(np.isnan(a) | np.isnan(b))
        cnt += int(m.sum())
        sx += a[m].sum()
        sy += b[m].sum()
    if cnt < 2:
        return np.nan
    mx, my = sx / cnt, sy / cnt
    sxx = syy = sxy = 0.0
    for i in range(0, n, block):
        a = x[i:i + block].astype(np.float64)
        b = y[i:i + block].astype(np.float64)
        m = ~(np.isnan(a) | np.isnan(b))
        a = a[m] - mx
        b = b[m] - my
        sxx += np.dot(a, a)
        syy += np.dot(b, b)
        sxy += np.dot(a, b)
    if sxx <= 0 or syy <= 0:
        return np.nan
    return float(np.clip(sxy / math.sqrt(sxx * syy), -1, 1))


def uc(x):
    """Διακριτές τιμές (ταξινομημένες) και πόσες φορές εμφανίζεται η καθεμία."""
    v, c = np.unique(np.asarray(x, dtype=np.float64), return_counts=True)
    return v, c.astype(np.int64)


def uc_merge(items):
    v = np.concatenate([i[0] for i in items])
    c = np.concatenate([i[1] for i in items])
    u, inv = np.unique(v, return_inverse=True)
    return u, np.bincount(inv, weights=c).astype(np.int64)


def uc_value(u, i):
    """Η i-οστή μικρότερη τιμή (από 0)."""
    v, c = u
    return v[np.searchsorted(np.cumsum(c), i, side="right")]


def uc_n(u):
    return int(u[1].sum())


def uc_median(u):
    n = uc_n(u)
    if n % 2:
        return float(uc_value(u, n // 2))
    return (float(uc_value(u, n // 2 - 1)) + float(uc_value(u, n // 2))) / 2


def uc_percentile(u, q):
    """Όπως το np.percentile (γραμμική παρεμβολή)."""
    n = uc_n(u)
    h = (n - 1) * q / 100
    lo, hi = math.floor(h), math.ceil(h)
    a, b = float(uc_value(u, lo)), float(uc_value(u, hi))
    return a + (h - lo) * (b - a)


def uc_mean(u):
    return float((u[0] * u[1]).sum() / uc_n(u))


def uc_expand(u):
    return np.repeat(u[0], u[1])


def uc_cdf(u, at):
    cum = np.concatenate([[0], np.cumsum(u[1])])
    return cum[np.searchsorted(u[0], at, side="right")] / cum[-1]


def ks_uc(a, b):
    """Απόσταση και p-value Kolmogorov–Smirnov (δίπλευρο), όπως το scipy.stats.ks_2samp.
    Για μικρά δείγματα καλείται το ίδιο το scipy (ακριβής μέθοδος)· για μεγάλα, ο ίδιος ασυμπτωτικός τύπος."""
    na, nb = uc_n(a), uc_n(b)
    if max(na, nb) <= EXACT_N:
        r = sps.ks_2samp(uc_expand(a), uc_expand(b))
        return float(r.statistic), float(r.pvalue)
    v = np.union1d(a[0], b[0])
    d = float(np.max(np.abs(uc_cdf(a, v) - uc_cdf(b, v))))
    m, n = sorted([float(na), float(nb)], reverse=True)
    return d, float(np.clip(sps.kstwo.sf(d, np.round(m * n / (m + n))), 0, 1))


def mannwhitney_uc(a, b):
    """p-value Mann–Whitney (δίπλευρο), όπως το scipy.stats.mannwhitneyu (ασυμπτωτικό, με διόρθωση
    για ισοβαθμίες και συνέχεια). Για μικρά δείγματα καλείται το ίδιο το scipy."""
    na, nb = uc_n(a), uc_n(b)
    if max(na, nb) <= EXACT_N:
        return float(sps.mannwhitneyu(uc_expand(a), uc_expand(b)).pvalue)
    # U1 = πλήθος ζευγών με a > b, συν το μισό των ισοτήτων
    cb = np.concatenate([[0], np.cumsum(b[1])])
    less = cb[np.searchsorted(b[0], a[0], side="left")]
    eq = cb[np.searchsorted(b[0], a[0], side="right")] - less
    u1 = float(np.sum(a[1] * (less + 0.5 * eq)))
    u = max(u1, na * nb - u1)
    t = uc_merge([a, b])[1].astype(np.float64)
    n = na + nb
    s = math.sqrt(na * nb / 12 * ((n + 1) - (t ** 3 - t).sum() / (n * (n - 1))))
    z = (u - na * nb / 2 - 0.5) / s
    return float(np.clip(2 * sps.norm.sf(z), 0, 1))


# ---------------------------------------------------------------------------
# Ανάλυση μιας μέρας για μία ομάδα πρωτοκόλλων
# ---------------------------------------------------------------------------
class Day:
    def __init__(self, flows, info, out_dir, name, verbose=True):
        self.f = flows
        self.n = len(flows.by)
        self.out_dir = out_dir
        self.name = name
        self.verbose = verbose
        self.all_flows = info["all_flows"]
        self.protocol_share = 100 * self.n / self.all_flows if self.all_flows else np.nan
        self.results = {}
        self._ranks = None
        os.makedirs(out_dir, exist_ok=True)

    def path(self, suffix):
        return os.path.join(self.out_dir, f"{self.name}_{suffix}")

    def save(self, fig, suffix):
        fig.savefig(self.path(suffix), dpi=300, bbox_inches="tight")
        plt.close(fig)
        if self.verbose:
            print(f"[SAVED] {self.path(suffix)}")

    def col(self, name):
        return getattr(self.f, NUMERIC[name][0])

    def log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    @staticmethod
    def acf(x, max_lag):
        """Αυτοσυσχέτιση: πόσο μοιάζει η σειρά με τον εαυτό της μετατοπισμένη κατά k θέσεις."""
        x = np.asarray(x, dtype=float)
        x = x - x.mean()
        den = np.dot(x, x)
        max_lag = min(max_lag, len(x) - 1)
        if den == 0:  # σταθερή σειρά: η αυτοσυσχέτιση δεν ορίζεται
            return np.array([1.0] + [np.nan] * max_lag)
        return np.array([1.0] + [np.dot(x[:-k], x[k:]) / den for k in range(1, max_lag + 1)])

    def describe(self):
        """Όπως το DataFrame.describe(), μία στήλη τη φορά (χωρίς αντίγραφο όλου του πίνακα)."""
        out = pd.concat({c: pd.Series(self.col(c)).describe() for c in NUMERIC}, axis=1)
        out.to_csv(self.path("describe.csv"))

    def aggregate(self, bin_seconds=0.1):
        """Συγκεντρωτική χρονοσειρά: πλήθος ροών και byte των ροών που ξεκινούν σε κάθε διάστημα bin_seconds."""
        b = np.floor(self.f.rel / bin_seconds).astype(np.int64)
        flows = np.bincount(b)
        by = np.rint(np.bincount(b, weights=self.f.by.astype(np.float64))).astype(np.int64)
        idx = np.round(np.arange(len(flows)) * bin_seconds, 6)
        g = pd.DataFrame({"Flows": flows, "Bytes": by}, index=pd.Index(idx, name="Time (s)"))
        return g

    def plot_column(self, column_names=("Packets", "Bytes", "Packets A → B", "Bytes A → B", "Packets B → A",
                                        "Bytes B → A", "Rel Start", "Duration")):
        """Πραγματική κατανομή κάθε στήλης (ιστόγραμμα). Πακέτα και byte σε λογαριθμική κλίμακα."""
        num_rows = math.ceil(len(column_names) / 2)
        fig, axs = plt.subplots(num_rows, 2, figsize=(15, num_rows * 4.5))
        fig.tight_layout(pad=4.0)
        for i, column in enumerate(column_names):
            ax = axs[i // 2, i % 2]
            x = self.col(column)
            x = x[~np.isnan(x)] if x.dtype.kind == "f" else x
            if "Packets" in column or "Bytes" in column:
                ax.hist(np.log10(1 + x.astype(np.float64)), bins=60, color='red', alpha=.8)
                ax.set_xlabel(f"log10(1 + {column})")
                ax.set_yscale('log')
            elif column == "Rel Start":
                ax.hist(x, bins=60, color='red', alpha=.8)
                ax.set_xlabel("Rel Start (s)")
            else:
                ax.hist(x, bins=60, color='red', alpha=.8)
                ax.set_xlabel(f"{column} (s)")
                ax.set_yscale('log')
            ax.set_ylabel("Number of flows")
            ax.set_title(f"Distribution of {column} (median = {fmt(float(np.median(x)))})")
        if len(column_names) % 2 != 0:
            axs[-1, -1].axis('off')
        self.save(fig, "DistributionOfDatasetColumns.png")

    def statistics(self):
        rows = {k: [] for k in ["Column", "Mean", "Median", "Std", "Min", "Max", "Variance", "Skewness",
                                "Kurtosis", "P90", "P99"]}
        for column in STAT_COLUMNS:
            col = pd.Series(self.col(column))
            rows["Column"].append(column)
            rows["Mean"].append(col.mean())
            rows["Median"].append(col.median())
            rows["Std"].append(col.std())
            rows["Min"].append(col.min())
            rows["Max"].append(col.max())
            rows["Variance"].append(col.var())
            rows["Skewness"].append(col.skew())
            rows["Kurtosis"].append(col.kurt())
            rows["P90"].append(col.quantile(.90))
            rows["P99"].append(col.quantile(.99))
        pd.DataFrame.from_dict(rows).to_csv(self.path("statistics.csv"))

    def ranks(self):
        """Οι τάξεις (ranks) κάθε μεγέθους, για τις συσχετίσεις Spearman (float32: η μισή μνήμη)."""
        if self._ranks is None:
            self._ranks = {c: pd.Series(self.col(c)).rank().to_numpy(dtype=np.float32) for c in MEASURED}
        return self._ranks

    def correlation_analysis(self, columns=MEASURED):
        """Συσχέτιση Spearman μεταξύ των μεγεθών της ΙΔΙΑΣ ροής (περιττές είσοδοι)."""
        r = self.ranks()
        corr = pd.DataFrame(np.eye(len(columns)), index=list(columns), columns=list(columns))
        for i, a in enumerate(columns):
            for b in columns[i:]:
                v = pearson(r[a], r[b]) if a != b else (1.0 if np.nanstd(r[a]) > 0 else np.nan)
                corr.loc[a, b] = corr.loc[b, a] = v
        corr.to_csv(self.path("correlation.csv"))
        fig, ax = plt.subplots(figsize=(11, 9))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        sns.heatmap(corr, cmap=cmap, vmin=-1, vmax=1, center=0, fmt=".2f",
                    square=True, linewidths=.5, cbar_kws={"shrink": .5}, annot=True, ax=ax)
        ax.set_title('Correlation Matrix (Spearman, same flow)')
        self.save(fig, "correlation_analysis.png")

    def lag_correlation(self, columns=MEASURED, lags=(0, 1, 10, 100)):
        """Συσχέτιση (Spearman) κάθε μεγέθους μιας ροής με τα byte της ροής που ξεκινά k θέσεις αργότερα."""
        r = self.ranks()
        y = r[TARGET]
        out = pd.DataFrame({f"lag {k}": [pearson(r[c][:len(y) - k] if k else r[c], y[k:]) for c in columns]
                            for k in lags}, index=list(columns))
        out.index.name = f"Feature of flow t vs {TARGET} of flow t+k"
        out.to_csv(self.path("lag_correlation.csv"))
        fig, ax = plt.subplots(figsize=(8, 7))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        sns.heatmap(out, cmap=cmap, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", linewidths=.5, ax=ax)
        ax.set_title(f"Spearman: feature of flow t → {TARGET} of flow t+k")
        ax.set_ylabel("")
        self.save(fig, "lag_correlation.png")
        self.results["lag_correlation"] = out
        return out

    def time_series(self, bin_seconds=0.1, max_points=200000):
        """Οι ροές με σειρά έναρξης. Πάνω: byte κάθε ροής. Κάτω: byte και πλήθος ροών που ξεκινούν ανά bin_seconds."""
        step = max(1, self.n // max_points)
        series = self.aggregate(bin_seconds)
        series.to_csv(self.path(f"per_{bin_seconds:g}s.csv"))
        fig, axs = plt.subplots(3, 1, figsize=(15, 13), sharex=True)
        axs[0].plot(self.f.rel[::step], self.f.by[::step], linestyle='none', marker='.', markersize=2,
                    color='red', rasterized=True)
        axs[0].set_yscale('log')
        axs[0].set_ylabel(f"{TARGET} per flow")
        sample = f" (every {step}th flow)" if step > 1 else ""
        axs[0].set_title(f"{TARGET} of each flow in start-time order{sample}")
        axs[1].plot(series.index, series["Bytes"], color='red', linewidth=1)
        axs[1].set_ylabel(f"Bytes per {bin_seconds:g} s")
        axs[1].set_title(f"Bytes of flows starting in each {bin_seconds:g} s interval")
        axs[2].plot(series.index, series["Flows"], color='red', linewidth=1)
        axs[2].set_ylabel(f"Flows per {bin_seconds:g} s")
        axs[2].set_title(f"New flows in each {bin_seconds:g} s interval")
        axs[2].set_xlabel("Rel Start (s)")
        self.save(fig, "TimeSeries.png")

    def autocorrelation(self, max_lag=200, bin_seconds=0.1, window=100):
        """ACF του log(1+Bytes) με σειρά ροών, και ACF της συγκεντρωτικής σειράς byte ανά bin_seconds."""
        flow = self.acf(np.log1p(self.f.by.astype(np.float64)), max_lag)
        series = self.aggregate(bin_seconds)
        if len(series) < 50:
            self.log(f"[NOTE] Only {len(series)} intervals of {bin_seconds:g} s: the aggregated series is too "
                     f"short for autocorrelation; only the per-flow ACF is computed.")
            agg = np.array([1.0])
        else:
            agg = self.acf(np.log1p(series["Bytes"]), max_lag)
        out = pd.DataFrame({"ACF per flow log(1+Bytes)": pd.Series(flow),
                            f"ACF per {bin_seconds:g} s log(1+Bytes)": pd.Series(agg)})
        out.index.name = "Lag"
        out.to_csv(self.path("autocorrelation.csv"))

        fig, axs = plt.subplots(2, 1, figsize=(13, 9))
        for ax, vals, n, unit in [(axs[0], flow, self.n, "flows"),
                                  (axs[1], agg, len(series), f"intervals of {bin_seconds:g} s")]:
            if len(vals) <= 1:
                ax.text(.5, .5, f"Not enough {unit} for an autocorrelation", ha="center", va="center",
                        transform=ax.transAxes, color="grey")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            lags = np.arange(len(vals))
            ax.vlines(lags[1:], 0, vals[1:], color='red')
            band = 1.96 / np.sqrt(n)
            ax.axhspan(-band, band, color='grey', alpha=.3)
            ax.axhline(0, color='black', linewidth=.8)
            ax.set_xlabel(f"Lag ({unit})")
            ax.set_ylabel("Autocorrelation")
        axs[0].axvline(window, color='blue', linestyle='--', label=f"Window = {window} flows")
        axs[0].legend()
        axs[0].set_title("Autocorrelation of log(1 + Bytes), flows in start-time order")
        axs[1].set_title(f"Autocorrelation of log(1 + Bytes per {bin_seconds:g} s)")
        fig.tight_layout()
        self.save(fig, "autocorrelation.png")
        self.results["acf_flow"] = flow
        self.results["acf_agg"] = agg
        return out

    def baselines(self, window=100, test_size=0.2):
        """Απλές προβλέψεις στο τελευταίο 20% των ροών της μέρας (χρονολογικά, χωρίς ανακάτεμα)."""
        y = self.f.by.astype(np.float64)
        n_test = int(len(y) * test_size)
        n_tr = len(y) - n_test
        window = min(window, max(1, n_tr // 2))
        true = y[n_tr:].copy()                     # αντίγραφα: δεν κρατούν δεσμευμένο τον πίνακα όλης της μέρας
        s = pd.Series(y)
        mean_prev = s.rolling(window).mean().shift(1).to_numpy()[n_tr:].copy()
        median_prev = s.rolling(window).median().shift(1).to_numpy()[n_tr:].copy()
        med_tr = float(np.median(y[:n_tr]))
        preds = {"Previous flow": y[n_tr - 1:-1].copy(),
                 "Train median": np.full(n_test, med_tr),
                 f"Mean of previous {window} flows": mean_prev,
                 f"Median of previous {window} flows": median_prev}
        rows = [{"Model": k, "MAE": np.mean(np.abs(true - p)), "RMSE": np.sqrt(np.mean((true - p) ** 2))}
                for k, p in preds.items()]
        out = pd.DataFrame(rows).set_index("Model")
        out.to_csv(self.path("baselines.csv"))
        if self.verbose:
            print(f"\nBaselines on the last {n_test:,} flows (train: first {n_tr:,} flows, up to Rel Start "
                  f"{self.f.rel[n_tr - 1]:.1f} s)")
            print(out.to_string(float_format=lambda v: f"{v:,.0f}"))
        self.results["baselines"] = out
        # Για τη σύγκριση των ημερών: οι ίδιες προβλέψεις, χωρίς να ξαναϋπολογιστούν
        self.base = {"window": window, "n_tr": n_tr, "true": true, "train_median": med_tr,
                     "rows": {"Previous flow": preds["Previous flow"],
                              f"Mean of previous {window} flows": mean_prev,
                              f"Median of previous {window} flows": median_prev}}
        return out

    def summary(self, bin_seconds=0.1):
        """Τα βασικά ευρήματα σε έναν πίνακα, για το κείμενο της πτυχιακής."""
        f = self.f
        b = f.by.astype(np.float64)
        n = self.n
        top = np.sort(b)[::-1]
        flow, agg = self.results["acf_flow"], self.results["acf_agg"]
        base, lagc = self.results["baselines"], self.results["lag_correlation"]
        best = base["MAE"].idxmin()
        span = f.rel.max() - f.rel.min()
        gaps = np.diff(f.rel)
        end = f.rel + f.dur
        facts = {
            "Flows": n,
            "Share of all flows in the file (%)": self.protocol_share,
            "First to last flow start (s)": span,
            "New flows per second": n / span if span > 0 else np.nan,
            # CV = τυπική απόκλιση / μέσος όρος των χρόνων ανάμεσα σε διαδοχικές ροές (1 = τυχαίες αφίξεις Poisson)
            "Inter-arrival time CV": gaps.std() / gaps.mean() if len(gaps) > 1 and gaps.mean() > 0 else np.nan,
            "Flows active until the last second of the file (%)": 100 * (end >= end.max() - 1.0).mean(),
            "Flows with 1 packet (%)": 100 * (f.pk == 1).mean(),
            "One-direction flows (%)": 100 * ((f.pab == 0) | (f.pba == 0)).mean(),
            "Bytes carried by top 1% of flows (%)": 100 * top[:max(1, n // 100)].sum() / b.sum(),
            "Bytes carried by top 10% of flows (%)": 100 * top[:max(1, n // 10)].sum() / b.sum(),
            "Median bytes per flow": np.median(b),
            "Mean bytes per flow": b.mean(),
            "Missing Bits/s values (%)": 100 * np.isnan(f.bps_ab).mean(),
            "Spearman Packets~Bytes, same flow": lagc.loc["Packets", "lag 0"],
            "Spearman Bytes(t)~Bytes(t+1)": lagc.loc[TARGET, "lag 1"],
            "ACF per flow, lag 1": flow[1],
            "ACF per flow, lag 10": flow[10] if len(flow) > 10 else np.nan,
            "ACF per flow, lag 100": flow[100] if len(flow) > 100 else np.nan,
            f"ACF per {bin_seconds:g} s, lag 1": agg[1] if len(agg) > 1 else np.nan,
            f"ACF per {bin_seconds:g} s, lag 10": agg[10] if len(agg) > 10 else np.nan,
            "Best baseline (MAE)": best,
            "Best baseline MAE": base.loc[best, "MAE"],
        }
        out = pd.Series(facts, name="Value")
        out.to_csv(self.path("summary.csv"))
        self.results["summary"] = out
        if self.verbose:
            print("\nSummary")
            for k, v in facts.items():
                print(f"  {k:45s} {fmt(v)}")
        return out

    def heavy(self, label, top_pairs=TOP_PAIRS):
        """Για τη σύγκριση των ημερών: οι μεγάλες ροές και τα ζεύγη διευθύνσεων με τα περισσότερα byte."""
        f = self.f
        y = f.by.astype(np.float64)
        n = self.n
        b = np.sort(y)[::-1]
        total = b.sum()
        cum = np.cumsum(b) / total
        need = lambda q: int(np.searchsorted(cum, q) + 1)
        thr = np.quantile(y, .99)
        big = y >= thr
        n_test = int(n * .2)
        n_tr = n - n_test
        err = np.abs(y[n_tr:] - np.median(y[:n_tr]))
        row = {"Day": label, "Flows": n,
               "Flows carrying 50% of bytes": need(.5),
               "Flows carrying 80% of bytes": need(.8),
               "Flows carrying 90% of bytes": need(.9),
               "Flows carrying 80% of bytes (%)": 100 * need(.8) / n,
               "Bytes carried by top 1% (%)": 100 * b[:max(1, n // 100)].sum() / total,
               "Top-1% flows: median bytes": np.median(y[big]),
               "Top-1% flows: median packets": np.median(f.pk[big]),
               "Top-1% flows: median duration (s)": np.median(f.dur[big]),
               "Other flows: median duration (s)": np.median(f.dur[~big]) if (~big).any() else np.nan,
               "Top-1% flows: one-direction (%)": 100 * ((f.pab[big] == 0) | (f.pba[big] == 0)).mean(),
               "Share of baseline absolute error from top-1% flows (%)":
                   100 * err[y[n_tr:] >= thr].sum() / err.sum() if err.sum() > 0 else np.nan}
        # Η καμπύλη για το διάγραμμα: λίγες χιλιάδες σημεία σε λογαριθμική κλίμακα αρκούν
        idx = np.unique(np.geomspace(1, n, 4000).astype(np.int64)) - 1
        curve = (100 * (idx + 1) / n, 100 * cum[idx])
        del b, cum

        pairs = None
        if f.pair is not None:
            u, inv = np.unique(f.pair, return_inverse=True)
            sb = np.bincount(inv, weights=y)
            sf = np.bincount(inv)
            top = np.argsort(sb, kind="stable")[::-1][:top_pairs]
            hs = u[top]
            missing = [h for h in hs if h not in f.labels]
            if missing:
                self.log(f"    {len(missing)} ονόματα ζευγών λείπουν: δεύτερο πέρασμα για τις διευθύνσεις...")
                f.labels.update(resolve_labels(f.path, f.members, missing))
            names = [f.labels.get(h, (np.nan, np.nan)) for h in hs]
            pairs = pd.DataFrame({"Day": label, "Rank": range(1, len(top) + 1),
                                  "Address 1": [a for a, _ in names], "Address 2": [b_ for _, b_ in names],
                                  "Flows": sf[top], "Bytes": np.rint(sb[top]).astype(np.int64)})
            pairs["Share of day's bytes (%)"] = 100 * pairs["Bytes"] / total
        return row, curve, pairs

    def overview(self, label, group, info):
        """Μία γραμμή του week_protocols.csv: το πρωτόκολλο σε αυτή τη μέρα."""
        f = self.f
        n = self.n
        b = np.sort(f.by.astype(np.float64))[::-1]
        return {"Day": label, "Protocol": group, "Flows": n,
                "Share of flows (%)": 100 * n / info["all_flows"] if info["all_flows"] else np.nan,
                "Share of packets (%)": 100 * f.pk.sum(dtype=np.int64) / info["all_packets"] if info["all_packets"] else np.nan,
                "Share of bytes (%)": 100 * b.sum() / info["all_bytes"] if info["all_bytes"] else np.nan,
                "Median bytes per flow": np.median(b) if n else np.nan,
                "Mean bytes per flow": b.mean() if n else np.nan,
                "Mean packets per flow": f.pk.mean() if n else np.nan,
                "Flows with 1 packet (%)": 100 * (f.pk == 1).mean() if n else np.nan,
                "One-direction flows (%)": 100 * ((f.pab == 0) | (f.pba == 0)).mean() if n else np.nan,
                "Median duration (s)": np.median(f.dur) if n else np.nan,
                "IPv6 flows (%)": 100 * f.v6.mean() if n else np.nan,
                "Bytes carried by top 1% of flows (%)": 100 * b[:max(1, n // 100)].sum() / b.sum()
                if n and b.sum() > 0 else np.nan,
                "Other protocols in group": ""}

    def run_all(self):
        """Όλη η ανάλυση μιας μέρας."""
        steps = [("describe", self.describe), ("κατανομές", self.plot_column), ("στατιστικά", self.statistics),
                 ("συσχέτιση", self.correlation_analysis), ("συσχέτιση με καθυστέρηση", self.lag_correlation),
                 ("χρονοσειρά", self.time_series), ("αυτοσυσχέτιση", self.autocorrelation),
                 ("απλές προβλέψεις", self.baselines), ("σύνοψη", self.summary)]
        for name, fn in steps:
            t0 = time.time()
            fn()
            if fn == self.lag_correlation:
                self._ranks = None                  # οι τάξεις δεν χρειάζονται πια: ελευθερώνεται η μνήμη τους
            self.log(f"    {name}: {time.time() - t0:.0f} s")
        return self.results["summary"]


def other_overview(o, label, info):
    """Η γραμμή «Other» του week_protocols.csv, από τις λίγες ροές που δεν είναι TCP, UDP ή ICMP."""
    n = 0 if o is None else len(o)
    if not n:
        return {"Day": label, "Protocol": "Other", "Flows": 0, "Share of flows (%)": 0.0,
                "Share of packets (%)": 0.0, "Share of bytes (%)": 0.0, "Other protocols in group": ""}
    b = np.sort(o[TARGET].to_numpy(dtype=float))[::-1]
    return {"Day": label, "Protocol": "Other", "Flows": n,
            "Share of flows (%)": 100 * n / info["all_flows"],
            "Share of packets (%)": 100 * o["Packets"].sum() / info["all_packets"],
            "Share of bytes (%)": 100 * o[TARGET].sum() / info["all_bytes"],
            "Median bytes per flow": o[TARGET].median(),
            "Mean bytes per flow": o[TARGET].mean(),
            "Mean packets per flow": o["Packets"].mean(),
            "Flows with 1 packet (%)": 100 * (o["Packets"] == 1).mean(),
            "One-direction flows (%)": 100 * ((o["Packets A → B"] == 0) | (o["Packets B → A"] == 0)).mean(),
            "Median duration (s)": o["Duration"].median(),
            "IPv6 flows (%)": 100 * (o["Network"] == "IPv6").mean() if "Network" in o else np.nan,
            "Bytes carried by top 1% of flows (%)": 100 * b[:max(1, n // 100)].sum() / b.sum() if b.sum() > 0 else np.nan,
            "Other protocols in group": ", ".join(sorted(o["Protocol"].astype(str).unique()))}


# ---------------------------------------------------------------------------
# Σύγκριση των ημερών για μία ομάδα πρωτοκόλλων
# ---------------------------------------------------------------------------
class DayResult:
    """Ό,τι κρατιέται από κάθε μέρα για τη σύγκριση: λίγα MB, όσες ροές κι αν έχει η μέρα."""


class Week:
    """Η ίδια ανάλυση για κάθε μέρα, και πίνακες/διαγράμματα που συγκρίνουν τις μέρες μεταξύ τους."""

    def __init__(self, out_dir, protocol):
        self.out_dir = out_dir
        self.protocol = protocol
        self.days = []
        os.makedirs(out_dir, exist_ok=True)

    def add(self, day, label, date):
        r = DayResult()
        r.label, r.date = label, date
        r.weekend = bool(date and date.weekday() >= 5)
        r.summary = day.results["summary"]
        r.n = day.n
        r.bytes = uc(day.f.by)                      # διακριτές τιμές των byte και πλήθος
        r.one_packet = int((day.f.pk == 1).sum())
        r.heavy_row, r.curve, r.pairs = day.heavy(label)
        r.base = day.base
        self.days.append(r)

    def path(self, suffix):
        return os.path.join(self.out_dir, f"week_{suffix}")

    def save(self, fig, suffix):
        fig.savefig(self.path(suffix), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] {self.path(suffix)}")

    def color(self, ds):
        return WEEKEND_COLOR if ds.weekend else WEEKDAY_COLOR

    def line(self, ax, x, y, ds, shown, step=False):
        """Μία γραμμή ανά μέρα: καθημερινές μπλε (ένα στοιχείο στο υπόμνημα), Σάββατο/Κυριακή πορτοκαλί."""
        if ds.weekend:
            lab = ds.label
        else:
            lab = "Weekdays" if "wd" not in shown else "_nolegend_"
            shown.add("wd")
        kw = dict(color=self.color(ds), linewidth=1.8 if ds.weekend else 1.1,
                  linestyle="--" if (ds.weekend and ds.date and ds.date.weekday() == 6) else "-",
                  alpha=1 if ds.weekend else .7, label=lab)
        (ax.step(x, y, where="post", **kw) if step else ax.plot(x, y, **kw))

    def run(self):
        if len(self.days) < 2:
            print(f"[SKIP] {self.protocol}: fewer than 2 days with at least {MIN_FLOWS} flows")
            return
        print(f"\n===== {self.protocol}: σύγκριση {len(self.days)} ημερών =====")
        self.summary_table()
        self.by_day()
        self.distributions()
        self.similarity()
        self.heavy_hitters()
        self.baselines()

    # 1. Πίνακας με τα βασικά νούμερα κάθε μέρας
    def summary_table(self):
        t = pd.concat([ds.summary.rename(ds.label) for ds in self.days], axis=1)
        num = t.drop(index=["Best baseline (MAE)"], errors="ignore").apply(pd.to_numeric, errors="coerce")
        wd = [ds.label for ds in self.days if not ds.weekend]
        we = [ds.label for ds in self.days if ds.weekend]
        if wd:
            t["Weekday mean"] = num[wd].mean(axis=1)
        if we:
            t["Weekend mean"] = num[we].mean(axis=1)
        t.to_csv(self.path("summary.csv"))
        print("\nWeek summary (one column per day)")
        print_table(t)
        return t

    # 2. Μικρά διαγράμματα: ένα μέγεθος ανά μέρα
    def by_day(self):
        metrics = [("Share of all flows in the file (%)", f"{self.protocol} share of the flows (%)"),
                   ("New flows per second", f"New {self.protocol} flows per second"),
                   ("Median bytes per flow", "Median bytes per flow"),
                   ("Flows with 1 packet (%)", "Flows with 1 packet (%)"),
                   ("Bytes carried by top 1% of flows (%)", "Bytes carried by the top 1% of flows (%)"),
                   ("ACF per flow, lag 1", "Autocorrelation per flow, lag 1")]
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        labels = [ds.label for ds in self.days]
        colors = [self.color(ds) for ds in self.days]
        for ax, (key, title) in zip(axs.flat, metrics):
            vals = [pd.to_numeric(ds.summary.get(key), errors="coerce") for ds in self.days]
            vals = [0 if pd.isna(v) else float(v) for v in vals]
            ax.bar(labels, vals, color=colors, width=.62, edgecolor="white", linewidth=2)
            for x, v in enumerate(vals):
                ax.text(x, v, fmt(round(v, 3) if abs(v) < 10 else v), ha="center", va="bottom", fontsize=8,
                        color=INK2)
            ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
            ax.tick_params(axis="x", labelrotation=45, labelsize=8)
            style(ax)
        handles = [plt.Rectangle((0, 0), 1, 1, color=WEEKDAY_COLOR), plt.Rectangle((0, 0), 1, 1, color=WEEKEND_COLOR)]
        fig.legend(handles, ["Weekday", "Weekend"], loc="upper right", ncol=2, frameon=False)
        fig.suptitle(f"{self.protocol} flows per day", x=.01, ha="left", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, .95))
        self.save(fig, "by_day.png")

    # 3. Κατανομή του στόχου ανά μέρα
    def distributions(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
        shown = set()
        for ds in self.days:
            v, c = ds.bytes
            y = np.cumsum(c) / c.sum()              # ECDF: μερίδιο ροών με byte <= v
            x = np.log10(v)
            if len(x) > 20000:                      # αρκούν ~20.000 σημεία για τη γραμμή
                keep = np.unique(np.concatenate([[0, len(x) - 1],
                                                 np.searchsorted(y, np.linspace(0, 1, 20001)[1:])]))
                keep = keep[keep < len(x)]
                x, y = x[keep], y[keep]
            self.line(ax1, x, y, ds, shown, step=True)
        ax1.set_xlabel(f"log10({TARGET} per flow)")
        ax1.set_ylabel("Share of flows (ECDF)")
        ax1.set_title(f"Distribution of {TARGET} per flow, one line per day", loc="left", fontweight="bold")
        ax1.legend(frameon=False, fontsize=9, loc="lower right")
        style(ax1)
        stats = []
        for ds in self.days:
            u = ds.bytes
            lo, hi = uc_percentile(u, 1), uc_percentile(u, 99)
            v = u[0]
            stats.append({"med": uc_percentile(u, 50), "q1": uc_percentile(u, 25), "q3": uc_percentile(u, 75),
                          "whislo": v[np.searchsorted(v, lo, side="left")],
                          "whishi": v[np.searchsorted(v, hi, side="right") - 1],
                          "fliers": [], "label": ds.label})
        bp = ax2.bxp(stats, showfliers=False, patch_artist=True, widths=.55,
                     medianprops=dict(color=INK, linewidth=1.5))
        for patch, ds in zip(bp["boxes"], self.days):
            patch.set_facecolor(self.color(ds)); patch.set_alpha(.85); patch.set_edgecolor("white")
        ax2.set_xticks(range(1, len(self.days) + 1), [ds.label for ds in self.days], rotation=45, fontsize=8)
        ax2.set_yscale("log")
        ax2.set_ylabel(f"{TARGET} per flow (log scale)")
        ax2.set_title("Box plot per day (whiskers: 1st–99th percentile)", loc="left", fontweight="bold")
        style(ax2)
        fig.tight_layout()
        self.save(fig, "distributions.png")

    # 4. Πόσο μοιάζουν οι μέρες μεταξύ τους
    def similarity(self):
        """Απόσταση Kolmogorov–Smirnov (D) ανάμεσα στις κατανομές byte κάθε ζεύγους ημερών."""
        labels = [ds.label for ds in self.days]
        n = len(self.days)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = ks_uc(self.days[i].bytes, self.days[j].bytes)[0]
        Dm = pd.DataFrame(D, index=labels, columns=labels)
        Dm.to_csv(self.path("similarity_ks.csv"))
        fig, ax = plt.subplots(figsize=(8, 6.5))
        sns.heatmap(Dm, cmap="Blues", vmin=0, vmax=max(.3, D.max()), annot=True, fmt=".2f", square=True,
                    linewidths=1, linecolor="white", cbar_kws={"shrink": .7, "label": "KS distance D"}, ax=ax)
        ax.set_title(f"How different is each pair of days? ({TARGET} per flow)", loc="left", fontweight="bold")
        self.save(fig, "similarity.png")

        wd = [i for i, ds in enumerate(self.days) if not ds.weekend]
        we = [i for i, ds in enumerate(self.days) if ds.weekend]
        if not wd or not we:
            return Dm
        a = uc_merge([self.days[i].bytes for i in wd])
        b = uc_merge([self.days[i].bytes for i in we])
        ks_d, ks_p = ks_uc(a, b)
        mw_p = mannwhitney_uc(a, b)
        within = [D[i, j] for i in wd for j in wd if i < j]
        cross = [D[i, j] for i in wd for j in we]
        one = lambda idx: 100 * sum(self.days[i].one_packet for i in idx) / sum(self.days[i].n for i in idx)
        rows = {"Flows": (uc_n(a), uc_n(b)),
                "Median bytes per flow": (uc_median(a), uc_median(b)),
                "Mean bytes per flow": (uc_mean(a), uc_mean(b)),
                "Flows with 1 packet (%)": (one(wd), one(we))}
        t = pd.DataFrame(rows, index=["Weekdays", "Weekend"]).T
        t.loc["KS distance D, weekdays vs weekend (pooled)"] = [ks_d, np.nan]
        t.loc["KS p-value"] = [ks_p, np.nan]
        t.loc["Mann-Whitney p-value"] = [mw_p, np.nan]
        t.loc["Mean KS D between two weekdays"] = [np.mean(within) if within else np.nan, np.nan]
        t.loc["Mean KS D weekday vs weekend day"] = [np.mean(cross), np.nan]
        t.to_csv(self.path("weekday_vs_weekend.csv"))
        print("\nWeekdays vs weekend")
        print_table(t)
        print("  (With millions of flows even tiny differences give p-values of 0; compare the KS distances:\n"
              "   if weekday-vs-weekend D is close to weekday-vs-weekday D, the weekend is not different.)")
        return Dm

    # 5. Μεγάλες ροές
    def heavy_hitters(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        shown = set()
        for ds in self.days:
            self.line(ax, ds.curve[0], ds.curve[1], ds, shown)
        ax.set_xscale("log")
        ax.set_xlabel(f"Top % of {self.protocol} flows (largest first, log scale)")
        ax.set_ylabel("Share of bytes (%)")
        ax.axhline(80, color=GRID, linewidth=1)
        ax.set_title("How many of the largest flows carry the bytes? One line per day", loc="left",
                     fontweight="bold")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        style(ax)
        self.save(fig, "heavy_hitters.png")
        t = pd.DataFrame([ds.heavy_row for ds in self.days]).set_index("Day").T
        t.to_csv(self.path("heavy_hitters.csv"))
        pairs = [ds.pairs for ds in self.days if ds.pairs is not None]
        if pairs:
            pd.concat(pairs).to_csv(self.path("top_pairs.csv"), index=False)
            print(f"[SAVED] {self.path('top_pairs.csv')}")
        print(f"[SAVED] {self.path('heavy_hitters.csv')}")
        print("\nLarge flows per day")
        print_table(t)
        return t

    # 6. Απλές προβλέψεις με «εκπαίδευση» στην ίδια ή σε άλλες μέρες
    def baselines(self, test_days=2):
        """Όλα τα μοντέλα ελέγχονται στο ίδιο κομμάτι κάθε μέρας (το τελευταίο 20%). Η διάμεσος υπολογίζεται
        από το πρώτο 80% της ίδιας μέρας, από όλες τις άλλες μέρες, και (για τις 2 τελευταίες μέρες)
        από τις προηγούμενες μέρες."""
        windows = {ds.base["window"] for ds in self.days}
        if len(windows) > 1:
            print(f"[NOTE] Different rolling windows per day: {sorted(windows)}")
        train_days = list(range(max(1, len(self.days) - test_days)))
        rows = []
        for k, ds in enumerate(self.days):
            true = ds.base["true"]
            n_test = len(true)
            preds = dict(ds.base["rows"])
            preds["Median: first 80% of the same day"] = np.full(n_test, ds.base["train_median"])
            others = uc_merge([d.bytes for j, d in enumerate(self.days) if j != k])
            preds["Median: all other days"] = np.full(n_test, uc_median(others))
            if k not in train_days:
                tr = uc_merge([self.days[j].bytes for j in train_days])
                preds[f"Median: training days ({self.days[0].label}–{self.days[train_days[-1]].label})"] = \
                    np.full(n_test, uc_median(tr))
            for name, p in preds.items():
                rows.append({"Day": ds.label, "Model": name, "Test flows": n_test,
                             "MAE": np.mean(np.abs(true - p)), "RMSE": np.sqrt(np.mean((true - p) ** 2))})
        t = pd.DataFrame(rows)
        t.to_csv(self.path("baselines.csv"), index=False)
        mae = t.pivot(index="Model", columns="Day", values="MAE")[[ds.label for ds in self.days]]
        print(f"[SAVED] {self.path('baselines.csv')}")
        print("\nBaseline MAE (bytes) on the last 20% of each day")
        print_table(mae)
        return t


# ---------------------------------------------------------------------------
# Σύγκριση πρωτοκόλλων (TCP, UDP, ICMP, Other) σε κάθε μέρα
# ---------------------------------------------------------------------------
def protocol_overview(rows, out_dir, prefix="week"):
    os.makedirs(out_dir, exist_ok=True)
    order = list(PROTOCOL_GROUPS) + ["Other"]
    t = pd.DataFrame(rows)
    t["_d"] = t["Day"].map({d: i for i, d in enumerate(dict.fromkeys(t["Day"]))})
    t["_p"] = t["Protocol"].map({p: i for i, p in enumerate(order)})
    t = t.sort_values(["_d", "_p"]).drop(columns=["_d", "_p"]).reset_index(drop=True)
    cols = ["Day", "Protocol", "Flows", "Share of flows (%)", "Share of packets (%)", "Share of bytes (%)",
            "Median bytes per flow", "Mean bytes per flow", "Mean packets per flow", "Flows with 1 packet (%)",
            "One-direction flows (%)", "Median duration (s)", "IPv6 flows (%)",
            "Bytes carried by top 1% of flows (%)", "Other protocols in group"]
    t = t.reindex(columns=cols)
    t.to_csv(os.path.join(out_dir, f"{prefix}_protocols.csv"), index=False)
    print(f"\n[SAVED] {os.path.join(out_dir, f'{prefix}_protocols.csv')}")

    mcols = ["Share of flows (%)", "Share of bytes (%)", "Median bytes per flow", "Flows with 1 packet (%)",
             "One-direction flows (%)", "Median duration (s)", "IPv6 flows (%)"]
    m = t.groupby("Protocol", sort=False)[mcols].mean()
    print("\nProtocols (mean over the days)")
    print_table(m)

    panels = [("Share of flows (%)", False), ("Share of bytes (%)", False), ("Median bytes per flow", True),
              ("Flows with 1 packet (%)", False), ("One-direction flows (%)", False), ("IPv6 flows (%)", False)]
    days = list(dict.fromkeys(t["Day"]))
    groups = [g for g in order if t.loc[t["Protocol"] == g, "Flows"].sum() > 0]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
    width = .8 / len(groups)
    for ax, (col, logy) in zip(axs.flat, panels):
        for k, g in enumerate(groups):
            v = t[t["Protocol"] == g].set_index("Day").reindex(days)[col].to_numpy(dtype=float)
            ax.bar(np.arange(len(days)) + (k - (len(groups) - 1) / 2) * width, np.nan_to_num(v), width=width * .92,
                   color=GROUP_COLORS[g], label=g, edgecolor="white", linewidth=.8)
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(range(len(days)), days, rotation=45 if len(days) > 1 else 0, fontsize=8)
        ax.set_title(col, loc="left", fontsize=10.5, fontweight="bold", color=INK)
        style(ax)
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(groups), frameon=False)
    fig.suptitle("TCP, UDP and ICMP flows" + (" per day" if len(days) > 1 else f" ({days[0]})"),
                 x=.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95))
    png = os.path.join(out_dir, f"{prefix}_protocols.png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {png}")
    return t


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="ένα CSV ανά μέρα (.csv ή .csv.gz)")
    ap.add_argument("--out-dir", default="Analysis", help="φάκελος εξόδου (προεπιλογή Analysis)")
    ap.add_argument("--groups", default=",".join(PROTOCOL_GROUPS),
                    help="ποια πρωτόκολλα αναλύονται, π.χ. TCP ή TCP,UDP (προεπιλογή όλα)")
    ap.add_argument("--chunksize", type=int, default=CHUNK, help=f"γραμμές ανά κομμάτι (προεπιλογή {CHUNK:,})")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    paths = sorted(a.paths, key=day_of)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit("Δεν βρέθηκαν: " + ", ".join(missing))
    groups = {g: PROTOCOL_GROUPS[g] for g in a.groups.split(",") if g in PROTOCOL_GROUPS}
    if not groups:
        sys.exit(f"Άγνωστο --groups: διάλεξε από {', '.join(PROTOCOL_GROUPS)}")
    has_proto = "Protocol" in csv_columns(paths[0])
    if not has_proto:                               # παλιά αρχεία μόνο με ροές TCP
        groups = {"TCP": None}
    single = len(paths) == 1
    stem = os.path.basename(paths[0]).split(".")[0]
    overview = []
    t_all = time.time()

    for gi, (g, members) in enumerate(groups.items()):
        print(f"\n===== {g} =====")
        out = os.path.join(a.out_dir, g)
        week = Week(out, g)
        for p in paths:
            d = day_of(p)
            date, label = day_label(d)
            t0 = time.time()
            print(f"Day {label}: ανάγνωση {os.path.basename(p)} ...", flush=True)
            flows, info, other = read_day(p, members, collect_other=(gi == 0 and has_proto),
                                          chunksize=a.chunksize)
            n = len(flows.by)
            print(f"Day {label}: {n:,} {g} flows of {info['all_flows']:,} "
                  f"(ανάγνωση {info['seconds']:.0f} s, μνήμη {memory_gb():.1f} GB)", flush=True)
            if gi == 0 and has_proto:
                overview.append(other_overview(other, label, info))
            name = f"{stem}_{g}" if single else d
            day_dir = out if single else os.path.join(out, d)
            if has_proto:
                overview.append(Day(flows, info, day_dir, name, verbose=False).overview(label, g, info)
                                if n else {"Day": label, "Protocol": g, "Flows": 0})
            if n < MIN_FLOWS:
                print(f"[SKIP] {label}: only {n} {g} flows")
                continue
            day = Day(flows, info, day_dir, name, verbose=single)
            day.log = lambda msg: print(msg, flush=True)
            day.run_all()
            if not single:
                week.add(day, label, date)
            del day, flows
            release_memory()
            print(f"Day {label}: τέλος σε {timedelta(seconds=int(time.time() - t0))} "
                  f"(μέγιστη μνήμη ως τώρα {memory_gb():.1f} GB)", flush=True)
        if not single:
            week.run()
        del week
    if has_proto:
        protocol_overview(overview, a.out_dir, prefix=stem if single else "week")
    print(f"\nΤέλος σε {timedelta(seconds=int(time.time() - t_all))}, μέγιστη μνήμη {memory_gb():.1f} GB.")


if __name__ == '__main__':
    main()
