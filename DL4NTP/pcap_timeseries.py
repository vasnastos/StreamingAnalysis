#!/usr/bin/env python3
"""
Μετράει τη συνολική κίνηση ενός pcap ανά χρονικό διάστημα (προεπιλογή: ανά 1 s
και ανά 0,1 s) και τη γράφει σε CSV, μαζί με ένα PNG της κίνησης ανά δευτερόλεπτο.
Είναι η είσοδος για την πρόβλεψη της συνολικής κίνησης (DL4NTP_timeseries.ipynb).

Χρήση:
    python3 pcap_timeseries.py 202606091400.pcap.gz
    python3 pcap_timeseries.py 202606*1400.pcap.gz --out-dir TimeSeries
    python3 pcap_timeseries.py 202606091400.pcap.gz --intervals 1 0.1 --until 900

Για κάθε pcap γράφει, στον φάκελο --out-dir (προεπιλογή: TimeSeries):
    traffic_<ημερομηνία>_1s.csv, traffic_<ημερομηνία>_100ms.csv   (ένα ανά διάστημα)
    traffic_<ημερομηνία>_1s.png                                    (διάγραμμα ανά 1 s)
Η ημερομηνία βγαίνει από το όνομα του αρχείου του MAWI (π.χ. 202606091400 -> 20260609).

Χρειάζεται μόνο Python 3 και matplotlib. Το pcap διαβάζεται απευθείας, χωρίς tshark:
το tshark κρατά πληροφορίες για κάθε πακέτο που διαβάζει, οπότε σε ένα αρχείο 15 λεπτών
του MAWI (εκατοντάδες εκατομμύρια πακέτα) γεμίζει τη μνήμη και είναι πολύ αργό. Εδώ
η μνήμη μένει σταθερή. Τα .gz αποσυμπιέζονται από το pigz ή το gzip, αν υπάρχουν,
σε ξεχωριστή διεργασία.

Στήλες του CSV (μία γραμμή ανά διάστημα):
  Time (s)       αρχή του διαστήματος, σε δευτερόλεπτα από το πρώτο πακέτο
  Packets, Bytes όλα τα πακέτα του διαστήματος και το άθροισμα του αρχικού μεγέθους τους
                 (το frame.len του tshark, όχι μόνο τα byte που αποθηκεύτηκαν στο pcap)
  Mbit/s         Bytes * 8 / διάρκεια διαστήματος / 10^6
  TCP / UDP / ICMP / Other bytes και packets: η ίδια κίνηση ανά πρωτόκολλο

Το πρωτόκολλο είναι αυτό της εξωτερικής επικεφαλίδας IP (Protocol της IPv4 ή Next
Header της IPv6, όπως τα ip.proto και ipv6.nxt του tshark στο pcap_first_flows.py):
ICMP και ICMPv6 μαζί στο ICMP, ενώ ό,τι δεν είναι TCP, UDP ή ICMP (π.χ. GRE, ESP,
tunnels, κίνηση εκτός IP) πάει στο Other. Οι ετικέτες VLAN και MPLS προσπερνώνται.
Το τελευταίο διάστημα κρατιέται μόνο αν είναι πλήρες, ώστε όλες οι τιμές να
αντιστοιχούν σε διάστημα ίδιας διάρκειας.
"""
import argparse
import csv
import gzip
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from datetime import timedelta

PROTOS = ["TCP", "UDP", "ICMP", "Other"]
CATEGORY = {6: 0, 17: 1, 1: 2, 58: 2}               # αριθμός πρωτοκόλλου IP -> θέση στο PROTOS
CATS = [CATEGORY.get(n, 3) for n in range(256)]     # CATS[-1] = Other (πακέτο χωρίς IP)
CHUNK = 1 << 24                                     # διαβάζει 16 MB τη φορά
REPORT = 5_000_000                                  # μήνυμα προόδου κάθε 5 εκατ. πακέτα
PCAP_MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6),     # μsec
              b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9)}     # nsec
ETHERNET, RAW_IP, LINUX_SLL, LINUX_SLL2 = 1, {12, 14, 101, 228, 229}, 113, 276
VLAN = (0x8100, 0x88A8, 0x9100)
MPLS = (0x8847, 0x8848)


def open_pcap(path):
    """Ροή byte του pcap· για τα .gz, και η διεργασία που το αποσυμπιέζει (ή None)."""
    if path.endswith(".gz"):
        tool = shutil.which("pigz") or shutil.which("gzip")
        if tool:
            proc = subprocess.Popen([tool, "-dc", path], stdout=subprocess.PIPE, bufsize=CHUNK)
            return proc.stdout, proc
        return gzip.open(path, "rb"), None
    return open(path, "rb"), None


def ip_proto(buf, o, e, et):
    """Αριθμός πρωτοκόλλου της πρώτης επικεφαλίδας IP, που ξεκινά στο o με EtherType et
    (e = τέλος των αποθηκευμένων byte του πακέτου). -1 αν το πακέτο δεν είναι IP."""
    while et in VLAN and o + 4 <= e:                # ετικέτες VLAN (μία ή περισσότερες)
        et = buf[o + 2] << 8 | buf[o + 3]
        o += 4
    if et in MPLS:                                  # ετικέτες MPLS, ως την τελευταία (bottom of stack)
        while o + 4 <= e and not buf[o + 2] & 1:
            o += 4
        o += 4
        if o >= e:
            return -1
        et = {4: 0x0800, 6: 0x86DD}.get(buf[o] >> 4, 0)
    if et == 0x0800:
        return buf[o + 9] if o + 10 <= e else -1
    if et == 0x86DD:
        return buf[o + 6] if o + 7 <= e else -1
    return -1


def proto_other_link(buf, d, e, link):
    """Το ip_proto για τύπους σύνδεσης εκτός Ethernet."""
    if link in RAW_IP:
        if d >= e:
            return -1
        return ip_proto(buf, d, e, {4: 0x0800, 6: 0x86DD}.get(buf[d] >> 4, 0))
    if link == LINUX_SLL and d + 16 <= e:
        return ip_proto(buf, d + 16, e, buf[d + 14] << 8 | buf[d + 15])
    if link == LINUX_SLL2 and d + 20 <= e:
        return ip_proto(buf, d + 20, e, buf[d] << 8 | buf[d + 1])
    return -1


def read_pcap(stream, base, until=None, progress=True):
    """Πακέτα και byte ανά διάστημα διάρκειας base, συνολικά και ανά πρωτόκολλο, από ένα pcap.
    Επιστρέφει (πακέτα[k][i], byte[k][i], χρόνος τελευταίου πακέτου, πλήθος πακέτων,
    αν σταμάτησε στο until, σημειώσεις), με k = 0..3 για TCP, UDP, ICMP, Other
    και i τον αριθμό του διαστήματος."""
    head = stream.read(24)
    if head[:4] == b"\x0a\x0d\x0d\x0a":
        sys.exit("Το αρχείο είναι pcapng. Μετάτρεψέ το πρώτα σε pcap: editcap -F pcap <in> <out>")
    if len(head) < 24 or head[:4] not in PCAP_MAGIC:
        sys.exit("Το αρχείο δεν είναι pcap.")
    endian, unit = PCAP_MAGIC[head[:4]]
    link = struct.unpack(endian + "I", head[20:24])[0] & 0xFFFF
    notes = []
    if link != ETHERNET and link not in RAW_IP and link not in (LINUX_SLL, LINUX_SLL2):
        notes.append(f"Άγνωστος τύπος σύνδεσης {link}: όλα τα πακέτα μετρήθηκαν ως Other.")
    eth = link == ETHERNET
    unpack = struct.Struct(endian + "IIII").unpack_from
    stop_at = float("inf") if until is None else until

    n_bins = 0
    pk = [[] for _ in PROTOS]
    by = [[] for _ in PROTOS]
    last, read, stopped, early = 0.0, 0, False, 0
    sec0 = frac0 = None
    next_report = REPORT
    start = time.time()
    buf, pos = b"", 0
    while not stopped:
        chunk = stream.read(CHUNK)
        if not chunk:
            break
        buf = buf[pos:] + chunk
        pos, end = 0, len(buf)
        while pos + 16 <= end:
            sec, frac, incl, orig = unpack(buf, pos)
            d = pos + 16                                # αρχή των byte του πακέτου
            e = d + incl                                # τέλος τους
            if e > end:                                 # το πακέτο συνεχίζει στο επόμενο κομμάτι
                break
            pos = e
            if sec0 is None:
                sec0, frac0 = sec, frac
            t = (sec - sec0) + (frac - frac0) / unit    # δευτερόλεπτα από το πρώτο πακέτο
            if t >= stop_at:
                stopped = True
                break

            if eth:
                num = -1
                if incl >= 14:
                    et = buf[d + 12] << 8 | buf[d + 13]
                    if et == 0x0800:                    # IPv4 (η συνηθισμένη περίπτωση, χωρίς κλήση)
                        if d + 24 <= e:
                            num = buf[d + 23]
                    elif et == 0x86DD:                  # IPv6
                        if d + 21 <= e:
                            num = buf[d + 20]
                    else:
                        num = ip_proto(buf, d + 14, e, et)
            else:
                num = proto_other_link(buf, d, e, link)
            k = CATS[num]

            i = int(t / base + 1e-9)                    # 1e-9: για πακέτα ακριβώς στο όριο
            if i < 0:                                   # χρόνος πριν από το πρώτο πακέτο
                i = 0
                early += 1
            if i >= n_bins:
                n_bins = i + 1000
                for lst in pk + by:
                    lst.extend([0] * (n_bins - len(lst)))
            pk[k][i] += 1
            by[k][i] += orig
            if t > last:
                last = t
            read += 1
            if progress and read >= next_report:
                next_report += REPORT
                took = timedelta(seconds=int(time.time() - start))
                print(f"{read:,} πακέτα διαβάστηκαν ({t:.0f} s του trace, χρόνος εκτέλεσης {took})",
                      file=sys.stderr, flush=True)
    if not stopped and pos < len(buf):
        notes.append(f"Το αρχείο τελειώνει στη μέση ενός πακέτου ({len(buf) - pos} byte): "
                     f"κρατήθηκαν τα πλήρη πακέτα πριν από αυτό.")
    if early:
        notes.append(f"{early:,} πακέτα είχαν χρόνο πριν από το πρώτο πακέτο και μετρήθηκαν στο πρώτο διάστημα.")
    return pk, by, last, read, stopped, notes


def collect(lines, base, until=None, progress=True):
    """Το ίδιο με το read_pcap, από γραμμές «χρόνος, μέγεθος, ip.proto, ipv6.nxt» χωρισμένες
    με tab (μορφή του tshark -T fields). Χρησιμοποιείται μόνο για δοκιμές."""
    pk = [[] for _ in PROTOS]
    by = [[] for _ in PROTOS]
    last, read, stopped, bad = 0.0, 0, False, 0
    for line in lines:
        p = line.rstrip("\r\n").split("\t") + [""] * 4
        try:
            t, size = float(p[0]), int(p[1])
        except ValueError:
            bad += 1
            continue
        if until is not None and t >= until:
            stopped = True
            break
        num = p[2] or p[3]
        k = CATEGORY.get(int(num), 3) if num else 3
        i = int(t / base + 1e-9)
        if i >= len(pk[0]):
            for lst in pk + by:
                lst.extend([0] * (i + 1 - len(lst)))
        pk[k][i] += 1
        by[k][i] += size
        last = max(last, t)
        read += 1
    return pk, by, last, read, stopped, [f"{bad} γραμμές παραλείφθηκαν."] if bad else []


def regroup(series, factor, n_bins):
    """Αθροίζει διαδοχικά διαστήματα ανά factor (π.χ. 10 x 0,1 s = 1 s) και κρατά n_bins."""
    out = []
    for i in range(n_bins):
        out.append(sum(series[i * factor:(i + 1) * factor]))
    return out


def interval_name(sec):
    return f"{sec:g}s" if sec >= 1 else f"{round(sec * 1000)}ms"


def write_csv(path, interval, pk, by):
    n = len(by[0])
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["Time (s)", "Packets", "Bytes", "Mbit/s"]
                   + [f"{p} bytes" for p in PROTOS] + [f"{p} packets" for p in PROTOS])
        for i in range(n):
            tot_b = sum(by[k][i] for k in range(len(PROTOS)))
            tot_p = sum(pk[k][i] for k in range(len(PROTOS)))
            w.writerow([f"{i * interval:g}", tot_p, tot_b, f"{tot_b * 8 / interval / 1e6:.3f}"]
                       + [by[k][i] for k in range(len(PROTOS))]
                       + [pk[k][i] for k in range(len(PROTOS))])


def plot(path, interval, by, source_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(by[0])
    t = [i * interval for i in range(n)]
    mbps = lambda s: [v * 8 / interval / 1e6 for v in s]
    total = [sum(by[k][i] for k in range(len(PROTOS))) for i in range(n)]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(t, mbps(total), color="#0b0b0b", lw=1, label="Total")
    for k, (name, col) in enumerate(zip(PROTOS, ["#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"])):
        ax.plot(t, mbps(by[k]), color=col, lw=0.8, label=name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mbit/s")
    ax.set_xlim(0, n * interval)
    ax.set_ylim(bottom=0)
    ax.grid(color="#e4e3df", lw=0.8)
    ax.legend(ncol=5, fontsize=9, loc="upper right")
    ax.set_title(f"Traffic per {interval_name(interval)}: {source_name}", loc="left", fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def day_of(pcap):
    m = re.search(r"(\d{8})\d{4}", os.path.basename(pcap))
    return m.group(1) if m else os.path.basename(pcap).split(".")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap", nargs="+", help="ένα ή περισσότερα αρχεία .pcap ή .pcap.gz")
    ap.add_argument("--out-dir", default="TimeSeries", help="φάκελος εξόδου (προεπιλογή TimeSeries)")
    ap.add_argument("--intervals", type=float, nargs="+", default=[1.0, 0.1],
                    help="διάρκειες διαστημάτων σε s (προεπιλογή: 1 0.1)")
    ap.add_argument("--until", type=float, help="σταματά μετά από τόσα δευτερόλεπτα (π.χ. 900)")
    ap.add_argument("--fields-file", help=argparse.SUPPRESS)  # για δοκιμές
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)        # τα μηνύματα γράφονται αμέσως στο log

    base = min(a.intervals)
    factors = {}
    for iv in a.intervals:
        f = iv / base
        if abs(f - round(f)) > 1e-9:
            sys.exit(f"Το διάστημα {iv} s δεν είναι ακέραιο πολλαπλάσιο του {base} s.")
        factors[iv] = int(round(f))
    os.makedirs(a.out_dir, exist_ok=True)

    for pcap in a.pcap:
        day = day_of(pcap)
        print(f"\n== {pcap}  (ημέρα {day})")
        t0 = time.time()
        if a.fields_file:
            with open(a.fields_file, encoding="utf-8") as lines:
                pk, by, last, read, stopped, notes = collect(lines, base, a.until)
        else:
            stream, proc = open_pcap(pcap)
            pk, by, last, read, stopped, notes = read_pcap(stream, base, a.until)
            if proc:
                if stopped:
                    proc.terminate()                    # σταματήσαμε νωρίτερα σκόπιμα
                    proc.wait()
                elif proc.wait() != 0:
                    notes.append("Η αποσυμπίεση του .gz τελείωσε με σφάλμα (κομμένο ή χαλασμένο αρχείο;): "
                                 "κρατήθηκαν τα πακέτα ως εκείνο το σημείο.")
            stream.close()
        if read == 0:
            print("Δεν βρέθηκε κανένα πακέτο.")
            continue

        end = a.until if stopped else last          # ως εδώ τα διαστήματα είναι πλήρη
        print(f"Διαβάστηκαν {read:,} πακέτα, {sum(map(sum, by)):,} byte, σε {last:.1f} s του trace "
              f"(χρόνος εκτέλεσης {timedelta(seconds=int(time.time() - t0))}).")
        total = sum(map(sum, by)) or 1
        print("Μερίδιο των byte: " + ", ".join(f"{name} {100 * sum(by[k]) / total:.1f}%"
                                               for k, name in enumerate(PROTOS)))
        for n in notes:
            print("ΠΡΟΣΟΧΗ:", n)
        for iv in sorted(a.intervals, reverse=True):
            n_bins = int(end / iv + 1e-9)                # μόνο πλήρη διαστήματα
            f = factors[iv]
            gp = [regroup(s, f, n_bins) for s in pk]
            gb = [regroup(s, f, n_bins) for s in by]
            name = interval_name(iv)
            csv_path = os.path.join(a.out_dir, f"traffic_{day}_{name}.csv")
            write_csv(csv_path, iv, gp, gb)
            print(f"CSV: {csv_path}  ({n_bins:,} διαστήματα των {name})")
            if iv == max(a.intervals):
                png = os.path.join(a.out_dir, f"traffic_{day}_{name}.png")
                plot(png, iv, gb, os.path.basename(pcap))
                print(f"PNG: {png}")


if __name__ == "__main__":
    main()
