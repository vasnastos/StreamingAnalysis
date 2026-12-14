#!/usr/bin/env python3
"""
Εξάγει ΟΛΕΣ τις ροές (συνομιλίες) ενός ή περισσότερων pcap, όλου του αρχείου (π.χ. όλο
το 15λεπτο του MAWI) και οποιουδήποτε πρωτοκόλλου. Για κάθε pcap γράφει ένα CSV με τις
ίδιες στήλες με το pcap_first_flows.py (άρα το διαβάζει και το analysis.py) και ένα PNG
με στατιστικά της ημέρας. Στο τέλος φτιάχνει μια σύνοψη όλων των ημερών (CSV και PNG):
πόσες ροές έχει κάθε ημέρα, ανά πρωτόκολλο, και πόσες είναι συνολικά.

Χρήση:
    python3 pcap_conversations.py 202606091400.pcap.gz
    python3 pcap_conversations.py 202606*1400.pcap.gz --out-dir Conversations_15min
    python3 pcap_conversations.py 202606091400.pcap.gz --shards 4      # λιγότερη μνήμη
    python3 pcap_conversations.py 202606091400.pcap.gz --until 60      # μόνο το 1ο λεπτό
    python3 pcap_conversations.py --summary-only --out-dir Conversations_15min

Για κάθε pcap γράφει, στον φάκελο --out-dir (προεπιλογή Conversations_15min):
    conversations_<ημερομηνία>.csv.gz        όλες οι ροές, μία ανά γραμμή, με σειρά έναρξης
                                             (με --no-gzip: .csv χωρίς συμπίεση)
    conversations_<ημερομηνία>.png           στατιστικά της ημέρας
    conversations_<ημερομηνία>_protocols.csv ροές, πακέτα και byte ανά πρωτόκολλο
και, για όλες τις ημέρες που υπάρχουν στον φάκελο:
    conversations_summary.csv / .png         ροές ανά ημέρα και πρωτόκολλο, και το σύνολο
Η ημερομηνία βγαίνει από το όνομα του αρχείου του MAWI (π.χ. 202606091400 -> 20260609).

Χρειάζεται μόνο Python 3 και matplotlib. Το pcap διαβάζεται απευθείας, χωρίς tshark,
όπως στο DL4NTP/pcap_timeseries.py: σε ένα 15λεπτο του MAWI (εκατοντάδες εκατομμύρια
πακέτα) το tshark γεμίζει τη μνήμη και είναι πολύ αργό. Τα .gz αποσυμπιέζονται από το
pigz ή το gzip, αν υπάρχουν, σε ξεχωριστή διεργασία.

Πώς ορίζεται η ροή (όπως στο pcap_first_flows.py, όσο γίνεται χωρίς tshark):
  - TCP και UDP: μία ροή ανά ζεύγος διευθύνσεων IP και θυρών, προς οποιαδήποτε κατεύθυνση
    (όπως το Statistics -> Conversations του Wireshark). Διαφορά από το tcp.stream του
    tshark: αν η ίδια τετράδα διευθύνσεων και θυρών ξαναχρησιμοποιηθεί για νέα σύνδεση
    μέσα στο αρχείο, εδώ μετράει ως μία ροή.
  - Τα υπόλοιπα πρωτόκολλα πάνω από IP (ICMP, ICMPv6, GRE, ESP, tunnels κ.ά.): μία ροή
    ανά ζεύγος διευθύνσεων IP και πρωτόκολλο, γιατί δεν έχουν θύρες.
  - Κομμάτια IP (fragments) εκτός από το πρώτο: πρωτόκολλο Fragment, ανά ζεύγος IP.
  - Κίνηση εκτός IP (π.χ. ARP): μία ροή ανά ζεύγος διευθύνσεων MAC και EtherType.
  - Μετράει η εξωτερική επικεφαλίδα IP. Οι ετικέτες VLAN και MPLS προσπερνώνται.
Τα υπόλοιπα πεδία όπως στο pcap_first_flows.py: A = πηγή του πρώτου πακέτου της ροής,
Bytes = αρχικό μέγεθος των πακέτων (frame.len), Rel Start σε δευτερόλεπτα από το πρώτο
πακέτο του αρχείου, Bits/s κενό όταν Duration < 0,005 s. Το Stream ID αριθμεί τις ροές
TCP και τις ροές UDP χωριστά, με σειρά έναρξης, από το 0.

Μνήμη: το script κρατά στη μνήμη όλες τις ροές ως το τέλος του αρχείου, περίπου 280 byte
ανά ροή (π.χ. 10 εκατ. ροές ~ 3 GB, 20 εκατ. ~ 6 GB). Τα μηνύματα προόδου δείχνουν πόση μνήμη χρησιμοποιεί.
Αν δεν φτάνει, το --shards K χωρίζει τις ροές σε K ομάδες: το αρχείο διαβάζεται K φορές,
κάθε φορά για μία ομάδα, με περίπου K φορές λιγότερη μνήμη και K φορές περισσότερο χρόνο.
Το αποτέλεσμα είναι ακριβώς το ίδιο.
"""
import argparse
import csv
import glob
import gzip
import heapq
import os
import re
import resource
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from array import array
from datetime import timedelta

HEADER = ["Network", "Protocol", "Address A", "Port A", "Address B", "Port B",
          "Packets", "Bytes", "Stream ID", "Packets A → B", "Bytes A → B",
          "Packets B → A", "Bytes B → A", "Rel Start", "Duration",
          "Bits/s A → B", "Bits/s B → A"]
CHUNK = 1 << 24                                     # διαβάζει 16 MB τη φορά
REPORT = 5_000_000                                  # μήνυμα προόδου κάθε 5 εκατ. πακέτα
PCAP_MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6),     # μsec
              b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9)}     # nsec
ETHERNET, RAW_IP, LINUX_SLL, LINUX_SLL2 = 1, {12, 14, 101, 228, 229}, 113, 276
VLAN = (0x8100, 0x88A8, 0x9100)
MPLS = (0x8847, 0x8848)
IPV6_EXT = (0, 43, 60)                              # hop-by-hop, routing, destination options

# Αριθμός πρωτοκόλλου IP -> όνομα (όπως στο pcap_first_flows.py)
PROTO_NUM = {1: "ICMP", 2: "IGMP", 6: "TCP", 17: "UDP", 47: "GRE", 50: "ESP", 51: "AH",
             58: "ICMPv6", 88: "EIGRP", 89: "OSPF", 103: "PIM", 112: "VRRP", 132: "SCTP",
             33: "DCCP", 115: "L2TP", 136: "UDP-Lite"}
TUNNEL = {("IPv4", 4): "IP-in-IP", ("IPv4", 41): "6in4",
          ("IPv6", 4): "4in6", ("IPv6", 41): "IPv6-in-IPv6"}
ETHERTYPE = {0x0806: "ARP", 0x8035: "RARP", 0x88CC: "LLDP", 0x8863: "PPPoE-DISC",
             0x8864: "PPPoE", 0x88E5: "MACSEC", 0x88F7: "PTP", 0x8809: "SLOW", 0x88A8: "VLAN",
             0x8100: "VLAN", 0x88E1: "HOMEPLUG", 0x893A: "IEEE1905"}
# Κατηγορίες της σύνοψης, όπως στο pcap_timeseries.py
CATEGORIES = ["TCP", "UDP", "ICMP", "Other"]
CAT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"]


# ---------------------------------------------------------------------------
# Είδη ροών: κάθε κλειδί ροής ξεκινά με 2 byte που λένε δίκτυο, πρωτόκολλο,
# αν έχει θύρες και πόσα byte έχει η διεύθυνση.
# ---------------------------------------------------------------------------
KINDS = []                                          # κωδικός -> (δίκτυο, πρωτόκολλο, θύρες, μήκος διεύθυνσης)
_KIND = {}


def kind(net, proto, ports, alen):
    k = (net, proto, ports, alen)
    c = _KIND.get(k)
    if c is None:
        c = struct.pack(">H", len(KINDS))
        KINDS.append(k)
        _KIND[k] = c
    return c


def ip_name(net, num):
    return TUNNEL.get((net, num)) or PROTO_NUM.get(num) or f"IP proto {num}"


K4 = [kind("IPv4", ip_name("IPv4", n), False, 4) for n in range(256)]      # χωρίς θύρες
K6 = [kind("IPv6", ip_name("IPv6", n), False, 16) for n in range(256)]
K4P = {6: kind("IPv4", "TCP", True, 4), 17: kind("IPv4", "UDP", True, 4)}  # με θύρες
K6P = {6: kind("IPv6", "TCP", True, 16), 17: kind("IPv6", "UDP", True, 16)}
K4FRAG = kind("IPv4", "Fragment", False, 4)
K6FRAG = kind("IPv6", "Fragment", False, 16)
KUNKNOWN = kind("Unknown", "Unknown", False, 0)


def k_ether(et):
    name = "LLC" if et <= 1500 else ETHERTYPE.get(et, f"ETHERTYPE 0x{et:04X}")
    return kind("Non-IP", name, False, 6)


def ipv4(buf, o, e):
    """(είδος, πηγή, προορισμός) για ένα πακέτο IPv4 που ξεκινά στο o."""
    if o + 20 > e:
        return KUNKNOWN, b"", b""
    num = buf[o + 9]
    src, dst = buf[o + 12:o + 16], buf[o + 16:o + 20]
    if (buf[o + 6] & 0x1F) << 8 | buf[o + 7]:      # όχι το πρώτο κομμάτι ενός fragment
        return K4FRAG, src, dst
    l4 = o + (buf[o] & 0x0F) * 4
    if (num == 6 or num == 17) and l4 + 4 <= e:
        return K4P[num], src + buf[l4:l4 + 2], dst + buf[l4 + 2:l4 + 4]
    return K4[num], src, dst


def ipv6(buf, o, e):
    """(είδος, πηγή, προορισμός) για ένα πακέτο IPv6 που ξεκινά στο o."""
    if o + 40 > e:
        return KUNKNOWN, b"", b""
    num = buf[o + 6]
    src, dst = buf[o + 8:o + 24], buf[o + 24:o + 40]
    p = o + 40
    while num in IPV6_EXT or num == 44:             # επεκτάσεις της επικεφαλίδας
        if p + 8 > e:
            return K6[num], src, dst
        if num == 44:                               # fragment
            if (buf[p + 2] << 8 | buf[p + 3]) >> 3:
                return K6FRAG, src, dst
            num, p = buf[p], p + 8
        else:
            num, p = buf[p], p + (buf[p + 1] + 1) * 8
    if (num == 6 or num == 17) and p + 4 <= e:
        return K6P[num], src + buf[p:p + 2], dst + buf[p + 2:p + 4]
    return K6[num], src, dst


def l3(buf, o, e, et, macs):
    """(είδος, πηγή, προορισμός) από το EtherType et και την αρχή o της επικεφαλίδας του.
    macs = (πηγή, προορισμός) MAC για την κίνηση εκτός IP (ή None)."""
    while et in VLAN and o + 4 <= e:                # ετικέτες VLAN
        et = buf[o + 2] << 8 | buf[o + 3]
        o += 4
    if et in MPLS:                                  # ετικέτες MPLS, ως την τελευταία
        while o + 4 <= e and not buf[o + 2] & 1:
            o += 4
        o += 4
        if o >= e:
            return KUNKNOWN, b"", b""
        et = {4: 0x0800, 6: 0x86DD}.get(buf[o] >> 4, 0)
    if et == 0x0800:
        return ipv4(buf, o, e)
    if et == 0x86DD:
        return ipv6(buf, o, e)
    if macs:
        return k_ether(et), macs[0], macs[1]
    return KUNKNOWN, b"", b""


def other_link(buf, d, e, link):
    """Το l3 για τύπους σύνδεσης εκτός Ethernet."""
    if link in RAW_IP and d < e:
        return l3(buf, d, e, {4: 0x0800, 6: 0x86DD}.get(buf[d] >> 4, 0), None)
    if link == LINUX_SLL and d + 16 <= e:
        return l3(buf, d + 16, e, buf[d + 14] << 8 | buf[d + 15], None)
    if link == LINUX_SLL2 and d + 20 <= e:
        return l3(buf, d + 20, e, buf[d] << 8 | buf[d + 1], None)
    return KUNKNOWN, b"", b""


def open_pcap(path):
    """Ροή byte του pcap· για τα .gz, και η διεργασία που το αποσυμπιέζει (ή None)."""
    if path.endswith(".gz"):
        tool = shutil.which("pigz") or shutil.which("gzip")
        if tool:
            proc = subprocess.Popen([tool, "-dc", path], stdout=subprocess.PIPE, bufsize=CHUNK)
            return proc.stdout, proc
        return gzip.open(path, "rb"), None
    return open(path, "rb"), None


def memory_gb():
    """Η μέγιστη μνήμη που έχει χρησιμοποιήσει η διεργασία ως τώρα, σε GB (Linux: ru_maxrss σε KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


class Flows:
    """Οι ροές ενός pcap. Για οικονομία μνήμης, κάθε ροή είναι μία θέση i σε πίνακες
    (array), και το λεξικό index αντιστοιχίζει το κλειδί της ροής στο i."""

    def __init__(self):
        self.index = {}                             # κλειδί -> i, με σειρά πρώτου πακέτου
        self.first, self.last = array("d"), array("d")
        self.pab, self.bab = array("q"), array("q")  # πακέτα και byte A -> B
        self.pba, self.bba = array("q"), array("q")  # πακέτα και byte B -> A
        self.a_low = array("b")                     # 1 αν το A είναι το «μικρότερο» άκρο του κλειδιού

    def __len__(self):
        return len(self.first)


def read_pcap(stream, until=None, shard=0, shards=1, progress=True, label=""):
    """Διαβάζει ένα pcap και επιστρέφει (ροές, πακέτα, byte, χρόνος τελευταίου πακέτου,
    αν σταμάτησε στο until, σημειώσεις). Με shards > 1 κρατά μόνο τις ροές της ομάδας shard."""
    head = stream.read(24)
    if head[:4] == b"\x0a\x0d\x0d\x0a":
        sys.exit("Το αρχείο είναι pcapng. Μετάτρεψέ το πρώτα σε pcap: editcap -F pcap <in> <out>")
    if len(head) < 24 or head[:4] not in PCAP_MAGIC:
        sys.exit("Το αρχείο δεν είναι pcap.")
    endian, unit = PCAP_MAGIC[head[:4]]
    link = struct.unpack(endian + "I", head[20:24])[0] & 0xFFFF
    notes = []
    if link != ETHERNET and link not in RAW_IP and link not in (LINUX_SLL, LINUX_SLL2):
        notes.append(f"Άγνωστος τύπος σύνδεσης {link}: όλα τα πακέτα μετρήθηκαν ως Unknown.")
    eth = link == ETHERNET
    unpack = struct.Struct(endian + "IIII").unpack_from
    stop_at = float("inf") if until is None else until

    fl = Flows()
    index, first, last = fl.index, fl.first, fl.last
    pab, bab, pba, bba, a_low = fl.pab, fl.bab, fl.pba, fl.bba, fl.a_low
    get = index.get
    crc = zlib.crc32
    n_pk = n_by = 0
    t_last, stopped = 0.0, False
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
            d = pos + 16                            # αρχή των byte του πακέτου
            e = d + incl                            # τέλος τους
            if e > end:                             # το πακέτο συνεχίζει στο επόμενο κομμάτι
                break
            pos = e
            if sec0 is None:
                sec0, frac0 = sec, frac
            t = (sec - sec0) + (frac - frac0) / unit
            if t >= stop_at:
                stopped = True
                break

            # --- πηγή και προορισμός (διεύθυνση και, για TCP/UDP, θύρα) ---
            if eth and incl >= 14:
                et = buf[d + 12] << 8 | buf[d + 13]
                o = d + 14
                if et == 0x0800 and o + 20 <= e:    # IPv4: η συνηθισμένη περίπτωση, χωρίς κλήση
                    num = buf[o + 9]
                    if (buf[o + 6] & 0x1F) << 8 | buf[o + 7]:
                        k, a, b = K4FRAG, buf[o + 12:o + 16], buf[o + 16:o + 20]
                    else:
                        l4 = o + (buf[o] & 0x0F) * 4
                        if (num == 6 or num == 17) and l4 + 4 <= e:
                            k = K4P[num]
                            a = buf[o + 12:o + 16] + buf[l4:l4 + 2]
                            b = buf[o + 16:o + 20] + buf[l4 + 2:l4 + 4]
                        else:
                            k, a, b = K4[num], buf[o + 12:o + 16], buf[o + 16:o + 20]
                elif et == 0x86DD:
                    k, a, b = ipv6(buf, o, e)
                else:
                    k, a, b = l3(buf, o, e, et, (buf[d + 6:d + 12], buf[d:d + 6]))
            elif eth:
                k, a, b = KUNKNOWN, b"", b""
            else:
                k, a, b = other_link(buf, d, e, link)

            low = a <= b                            # η πηγή είναι το «μικρότερο» άκρο
            key = k + a + b if low else k + b + a
            i = get(key)
            if i is None:
                if shards > 1 and crc(key) % shards != shard:
                    continue                        # ροή άλλης ομάδας
                i = len(first)
                index[key] = i
                first.append(t)
                last.append(t)
                a_low.append(low)
                pab.append(0); bab.append(0); pba.append(0); bba.append(0)
            else:
                if t > last[i]:
                    last[i] = t
                elif t < first[i]:
                    first[i] = t
            if low == a_low[i]:                     # A -> B
                pab[i] += 1
                bab[i] += orig
            else:
                pba[i] += 1
                bba[i] += orig
            n_pk += 1
            n_by += orig
            if t > t_last:
                t_last = t
            if progress and n_pk >= next_report:
                next_report += REPORT
                took = timedelta(seconds=int(time.time() - start))
                print(f"{label}{n_pk:,} πακέτα, {len(index):,} ροές ({t:.0f} s του trace, "
                      f"μνήμη {memory_gb():.1f} GB, χρόνος {took})", file=sys.stderr, flush=True)
    if not stopped and pos < len(buf):
        notes.append(f"Το αρχείο τελειώνει στη μέση ενός πακέτου ({len(buf) - pos} byte): "
                     f"κρατήθηκαν τα πλήρη πακέτα πριν από αυτό.")
    return fl, n_pk, n_by, t_last, stopped, notes


# ---------------------------------------------------------------------------
# Εγγραφή
# ---------------------------------------------------------------------------
def fmt_addr(raw):
    if len(raw) == 4:
        return socket.inet_ntop(socket.AF_INET, raw)
    if len(raw) == 16:
        return socket.inet_ntop(socket.AF_INET6, raw)
    if len(raw) == 6:
        return ":".join(f"{x:02x}" for x in raw)
    return ""


def rows(fl):
    """Οι ροές ως γραμμές του CSV (χωρίς Stream ID), με σειρά έναρξης."""
    first, last, a_low = fl.first, fl.last, fl.a_low
    pab, bab, pba, bba = fl.pab, fl.bab, fl.pba, fl.bba
    keys = list(fl.index)                           # με σειρά πρώτου πακέτου (= σειρά του i)
    fl.index = {}                                   # το λεξικό δεν χρειάζεται πια: ελευθερώνει μνήμη
    order = range(len(keys))
    unsorted = sum(1 for j in range(len(keys) - 1) if first[j] > first[j + 1])
    if unsorted:                                    # κάποια πακέτα του αρχείου δεν είναι σε χρονική σειρά
        print(f"{unsorted:,} ροές δεν είναι σε χρονική σειρά: ταξινόμηση {len(keys):,} ροών...", flush=True)
        try:
            import numpy as np                      # 8 byte ανά ροή, ενώ η sorted() θέλει ~70
            order = np.argsort(np.frombuffer(first, dtype=np.float64), kind="stable")
        except ImportError:
            print("Δεν υπάρχει numpy: οι ροές γράφονται με τη σειρά του αρχείου, χωρίς ταξινόμηση.", flush=True)
    for i in order:
        i = int(i)
        key = keys[i]
        net, proto, ports, alen = KINDS[struct.unpack_from(">H", key)[0]]
        w = alen + 2 * ports
        lo, hi = key[2:2 + w], key[2 + w:2 + 2 * w]
        A, B = (lo, hi) if a_low[i] else (hi, lo)
        pa = int.from_bytes(A[alen:], "big") if ports else ""
        pb = int.from_bytes(B[alen:], "big") if ports else ""
        dur = last[i] - first[i]
        if dur >= 0.005:
            bps_ab, bps_ba = int(bab[i] * 8 / dur), int(bba[i] * 8 / dur)
        else:
            bps_ab = bps_ba = ""
        yield [net, proto, fmt_addr(A[:alen]), pa, fmt_addr(B[:alen]), pb,
               pab[i] + pba[i], bab[i] + bba[i], "", pab[i], bab[i], pba[i], bba[i],
               f"{first[i]:.6f}", f"{dur:.6f}", bps_ab, bps_ba]


def open_out(path):
    if path.endswith(".gz"):
        return gzip.open(path, "wt", newline="", encoding="utf-8-sig", compresslevel=3)
    return open(path, "w", newline="", encoding="utf-8-sig")


class Stats:
    """Ό,τι χρειάζεται για τα στατιστικά της ημέρας, μαζεύεται καθώς γράφεται το CSV."""

    def __init__(self):
        self.cat = {}                               # (δίκτυο, πρωτόκολλο) -> [ροές, πακέτα, byte]
        self.starts = []                            # νέες ροές ανά δευτερόλεπτο
        self.single = 0                             # ροές με ένα πακέτο

    def add(self, r):
        c = self.cat.setdefault((r[0], r[1]), [0, 0, 0])
        c[0] += 1
        c[1] += r[6]
        c[2] += r[7]
        s = int(float(r[13]))
        if not 0 <= s < 86_400:                     # χρόνος εκτός λογικών ορίων (χαλασμένο πακέτο)
            s = 0
        if s >= len(self.starts):
            self.starts.extend([0] * (s + 1 - len(self.starts)))
        self.starts[s] += 1
        if r[6] == 1:
            self.single += 1


def write_flows(sources, out, total=0):
    """Γράφει το CSV από μία ή περισσότερες πηγές γραμμών ταξινομημένες κατά Rel Start
    (μία ανά ομάδα), βάζοντας Stream ID στις ροές TCP και UDP. Επιστρέφει τα στατιστικά."""
    stats = Stats()
    done, start = 0, time.time()
    sid = {"TCP": 0, "UDP": 0}
    merged = sources[0] if len(sources) == 1 else heapq.merge(*sources, key=lambda r: float(r[13]))
    with open_out(out) as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(HEADER)
        for r in merged:
            if r[3] != "" and r[1] in sid:          # TCP/UDP με θύρες
                r[8] = sid[r[1]]
                sid[r[1]] += 1
            stats.add(r)
            w.writerow(r)
            done += 1
            if done % REPORT == 0:
                of = f"/{total:,}" if total else ""
                print(f"  γράφτηκαν {done:,}{of} ροές (χρόνος {timedelta(seconds=int(time.time() - start))}, "
                      f"μνήμη {memory_gb():.1f} GB)", flush=True)
    return stats


def read_shard(path):
    """Οι γραμμές ενός προσωρινού αρχείου ομάδας, με τους αριθμούς ξανά ως αριθμούς."""
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.reader(fh):
            for j in (6, 7, 9, 10, 11, 12):
                r[j] = int(r[j])
            yield r


# ---------------------------------------------------------------------------
# Στατιστικά και διαγράμματα
# ---------------------------------------------------------------------------
def category(proto):
    if proto in ("TCP", "UDP"):
        return proto
    if proto in ("ICMP", "ICMPv6"):
        return "ICMP"
    return "Other"


def label(net, proto):
    return f"{proto} (non-IP)" if net in ("Non-IP", "Unknown") else f"{net} / {proto}"


def write_protocols(stats, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["Network", "Protocol", "Category", "Flows", "Packets", "Bytes"])
        for (net, proto), (f, p, b) in sorted(stats.cat.items(), key=lambda kv: -kv[1][0]):
            w.writerow([net, proto, category(proto), f, p, b])


def short(v):
    for div, s in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= div:
            return f"{v / div:.1f}{s}"
    return f"{v:.0f}"


def plot_day(stats, png, source_name, duration, n_pk, n_by, max_bars=12, max_segments=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    INK, INK2, GRID, OTHER = "#0b0b0b", "#52514e", "#e4e3df", "#a3a29c"
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]

    cats = sorted(((label(*k), v) for k, v in stats.cat.items()), key=lambda kv: (-kv[1][0], kv[0]))
    n = sum(v[0] for _, v in cats)

    def group(lst, m):
        if len(lst) <= m:
            return lst
        rest = lst[m - 1:]
        return lst[:m - 1] + [("Other", [sum(v[i] for _, v in rest) for i in range(3)])]

    bars, segs = group(cats, max_bars), group(cats, max_segments)
    colors = [OTHER if name == "Other" else SERIES[k] for k, (name, _) in enumerate(segs)]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "text.color": INK})
    h_bars = max(len(bars), 3) * 0.38 + 0.6
    fig = plt.figure(figsize=(11, h_bars + 6.2), facecolor="white")
    gs = fig.add_gridspec(3, 1, height_ratios=[h_bars, 1.9, 2.4], hspace=1.0)

    # 1. ροές ανά πρωτόκολλο
    ax = fig.add_subplot(gs[0])
    names = [b[0] for b in bars][::-1]
    counts = [b[1][0] for b in bars][::-1]
    ax.barh(names, counts, color=SERIES[0], height=0.62, edgecolor="white", linewidth=2)
    xmax = max(counts)
    for y, c in enumerate(counts):
        ax.text(c + xmax * 0.01, y, f"{c:,}  ({100 * c / n:.1f}%)", va="center", color=INK2)
    ax.set_xlim(0, xmax * 1.25)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: short(v)))
    ax.set_xlabel("Number of flows")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"All flows of {source_name}: {n:,} flows", loc="left",
                 fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.02, f"{duration:.0f} s of trace  ·  {n_pk:,} packets  ·  {n_by / 1e9:,.1f} GB  ·  "
                     f"flows with 1 packet: {100 * stats.single / n:.1f}%",
            transform=ax.transAxes, color=INK2, fontsize=9.5)

    # 2. μερίδιο σε ροές, πακέτα, byte
    ax2 = fig.add_subplot(gs[1])
    tot = [sum(v[i] for _, v in cats) for i in range(3)]
    rws = [("Flows", 0), ("Packets", 1), ("Bytes", 2)][::-1]
    for y, (rname, idx) in enumerate(rws):
        left = 0.0
        for (name, c), col in zip(segs, colors):
            share = 100 * c[idx] / tot[idx] if tot[idx] else 0
            ax2.barh(y, share, left=left, color=col, height=0.62, edgecolor="white", linewidth=2,
                     label=name if y == 0 else None)
            if share >= 6:
                ax2.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center",
                         color="white", fontsize=9, fontweight="bold")
            left += share
    ax2.set_yticks(range(len(rws)))
    ax2.set_yticklabels([r[0] for r in rws])
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share (%)")
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_title("Share of flows, packets and bytes per protocol", loc="left",
                  fontsize=11, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=min(4, len(segs)),
               frameon=False, handlelength=1.2, columnspacing=1.6)

    # 3. νέες ροές ανά δευτερόλεπτο
    ax3 = fig.add_subplot(gs[2])
    st = stats.starts
    ax3.plot(range(len(st)), st, color=SERIES[0], lw=0.9)
    ax3.set_xlim(0, max(len(st) - 1, 1))
    ax3.set_ylim(bottom=0)
    ax3.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: short(v)))
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("New flows per second")
    ax3.grid(color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)
    rest = st[1:] if len(st) > 1 else st
    ax3.set_title("New flows per second", loc="left", fontsize=11, fontweight="bold", pad=20)
    ax3.text(0, 1.03, f"mean {sum(rest) / max(len(rest), 1):,.0f} per second after the first second  ·  "
                      f"the first second also includes the flows that were already active when the capture started",
             transform=ax3.transAxes, color=INK2, fontsize=9)

    fig.savefig(png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def summary(out_dir):
    """Σύνοψη όλων των ημερών του φακέλου: ροές ανά ημέρα και πρωτόκολλο, και το σύνολο."""
    files = sorted(glob.glob(os.path.join(out_dir, "conversations_*_protocols.csv")))
    if not files:
        print("Δεν βρέθηκαν αρχεία conversations_*_protocols.csv για σύνοψη.")
        return
    days = []
    for f in files:
        day = os.path.basename(f)[len("conversations_"):-len("_protocols.csv")]
        d = {"Day": day, "Flows": 0, "Packets": 0, "Bytes": 0, **{c: 0 for c in CATEGORIES}}
        with open(f, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                d["Flows"] += int(r["Flows"])
                d["Packets"] += int(r["Packets"])
                d["Bytes"] += int(r["Bytes"])
                d[r["Category"]] += int(r["Flows"])
        days.append(d)
    total = {"Day": "Total", **{k: sum(d[k] for d in days) for k in days[0] if k != "Day"}}

    cols = ["Day", "Flows"] + [f"{c} flows" for c in CATEGORIES] + ["Packets", "Bytes"]
    csv_path = os.path.join(out_dir, "conversations_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(cols)
        for d in days + [total]:
            w.writerow([d["Day"], d["Flows"]] + [d[c] for c in CATEGORIES] + [d["Packets"], d["Bytes"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from datetime import datetime

    def day_label(s):
        try:
            return datetime.strptime(s, "%Y%m%d").strftime("%a %d/%m")
        except ValueError:
            return s

    INK2, GRID = "#52514e", "#e4e3df"
    x = range(len(days))
    fig = plt.figure(figsize=(11, 4.6 + 0.32 * (len(days) + 2)), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.6, 0.32 * (len(days) + 2)], hspace=0.25)
    ax = fig.add_subplot(gs[0])
    bottom = [0] * len(days)
    for c, col in zip(CATEGORIES, CAT_COLORS):
        vals = [d[c] for d in days]
        ax.bar(x, vals, bottom=bottom, color=col, width=0.62, edgecolor="white", linewidth=1.5, label=c)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, d in enumerate(days):
        ax.text(i, d["Flows"], f"{short(d['Flows'])}", ha="center", va="bottom", fontsize=10,
                fontweight="bold", color="#0b0b0b")
    ax.set_xticks(list(x))
    ax.set_xticklabels([day_label(d["Day"]) for d in days])
    ax.set_ylim(0, max(d["Flows"] for d in days) * 1.1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: short(v)))
    ax.set_ylabel("Number of flows")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2)
    ax.set_title(f"Flows per day: {total['Flows']:,} flows in {len(days)} day{'s' * (len(days) > 1)}",
                 loc="left", fontsize=13, fontweight="bold", pad=30)

    tab = fig.add_subplot(gs[1])
    tab.axis("off")
    head = ["Day", "Flows"] + CATEGORIES + ["Packets", "GB"]
    body = [[day_label(d["Day"]) if d["Day"] != "Total" else "Total", f"{d['Flows']:,}"]
            + [f"{d[c]:,}" for c in CATEGORIES] + [f"{d['Packets']:,}", f"{d['Bytes'] / 1e9:,.1f}"]
            for d in days + [total]]
    t = tab.table(cellText=body, colLabels=head, loc="upper center", cellLoc="right", colLoc="right")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.25)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0 or r == len(body):
            cell.set_text_props(fontweight="bold")
    png = os.path.join(out_dir, "conversations_summary.png")
    fig.savefig(png, dpi=170, bbox_inches="tight")
    plt.close(fig)

    print(f"\nΣύνοψη ({len(days)} ημέρες): {total['Flows']:,} ροές συνολικά")
    print(f"{'Ημέρα':<10}{'Ροές':>14}" + "".join(f"{c:>12}" for c in CATEGORIES))
    for d in days + [total]:
        print(f"{d['Day']:<10}{d['Flows']:>14,}" + "".join(f"{d[c]:>12,}" for c in CATEGORIES))
    print(f"CSV: {csv_path}\nPNG: {png}")


# ---------------------------------------------------------------------------
def day_of(pcap):
    m = re.search(r"(\d{8})\d{4}", os.path.basename(pcap))
    return m.group(1) if m else os.path.basename(pcap).split(".")[0]


def read_one(pcap, until, shard, shards, label):
    stream, proc = open_pcap(pcap)
    res = read_pcap(stream, until, shard, shards, label=label)
    fl, n_pk, n_by, t_last, stopped, notes = res
    if proc:
        if stopped:
            proc.terminate()                        # σταματήσαμε νωρίτερα σκόπιμα
            proc.wait()
        elif proc.wait() != 0:
            notes.append("Η αποσυμπίεση του .gz τελείωσε με σφάλμα (κομμένο ή χαλασμένο αρχείο;): "
                         "κρατήθηκαν τα πακέτα ως εκείνο το σημείο.")
    stream.close()
    return res


def process(pcap, a):
    day = day_of(pcap)
    ext = ".csv" if a.no_gzip else ".csv.gz"
    out = os.path.join(a.out_dir, f"conversations_{day}{ext}")
    print(f"\n== {pcap}  (ημέρα {day})")
    t0 = time.time()

    if a.shards == 1:
        fl, n_pk, n_by, t_last, stopped, notes = read_one(pcap, a.until, 0, 1, "")
        if not len(fl):
            print("Δεν βρέθηκε καμία ροή.")
            return
        print(f"Διαβάστηκαν {n_pk:,} πακέτα, {len(fl):,} ροές. Γράφεται το CSV...", flush=True)
        stats = write_flows([rows(fl)], out, len(fl))
        del fl
    else:
        tmp = tempfile.mkdtemp(prefix=f".shards_{day}_", dir=a.out_dir)
        parts, n_flows, notes = [], 0, []
        try:
            for s in range(a.shards):
                fl, n_pk, n_by, t_last, stopped, nt = read_one(pcap, a.until, s, a.shards,
                                                              f"[ομάδα {s + 1}/{a.shards}] ")
                notes = notes or nt
                part = os.path.join(tmp, f"part_{s}.csv")
                with open(part, "w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerows(rows(fl))
                n_flows += len(fl)
                print(f"Ομάδα {s + 1}/{a.shards}: {len(fl):,} ροές.", flush=True)
                parts.append(part)
                del fl
            if not n_flows:
                print("Δεν βρέθηκε καμία ροή.")
                return
            print(f"Διαβάστηκαν {n_pk:,} πακέτα, {n_flows:,} ροές. Γράφεται το CSV...", flush=True)
            stats = write_flows([read_shard(p) for p in parts], out, n_flows)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    duration = a.until if stopped else t_last
    write_protocols(stats, os.path.join(a.out_dir, f"conversations_{day}_protocols.csv"))
    png = os.path.join(a.out_dir, f"conversations_{day}.png")
    plot_day(stats, png, os.path.basename(pcap), duration, n_pk, n_by)

    n = sum(v[0] for v in stats.cat.values())
    print(f"{n:,} ροές από {n_pk:,} πακέτα και {n_by:,} byte, σε {t_last:.1f} s του trace "
          f"(χρόνος εκτέλεσης {timedelta(seconds=int(time.time() - t0))}, μέγιστη μνήμη {memory_gb():.1f} GB).")
    for note in notes:
        print("ΠΡΟΣΟΧΗ:", note)
    print(f"\n{'Κατηγορία':<26}{'Ροές':>14}{'%':>8}{'Πακέτα':>16}{'Byte':>20}")
    for (net, proto), (f, p, b) in sorted(stats.cat.items(), key=lambda kv: -kv[1][0])[:15]:
        print(f"{label(net, proto):<26}{f:>14,}{100 * f / n:>7.1f}%{p:>16,}{b:>20,}")
    print(f"\nCSV: {out}\nPNG: {png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap", nargs="*", help="ένα ή περισσότερα αρχεία .pcap ή .pcap.gz")
    ap.add_argument("--out-dir", default="Conversations_15min",
                    help="φάκελος εξόδου (προεπιλογή Conversations_15min)")
    ap.add_argument("--until", type=float, help="σταματά μετά από τόσα δευτερόλεπτα (π.χ. 60)")
    ap.add_argument("--shards", type=int, default=1,
                    help="χωρίζει τις ροές σε τόσες ομάδες για λιγότερη μνήμη (προεπιλογή 1)")
    ap.add_argument("--no-gzip", action="store_true", help="γράφει .csv χωρίς συμπίεση")
    ap.add_argument("--summary-only", action="store_true",
                    help="φτιάχνει μόνο τη σύνοψη από τα αρχεία που υπάρχουν ήδη στο --out-dir")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)    # τα μηνύματα γράφονται αμέσως στο log
    if a.shards < 1:
        sys.exit("Το --shards πρέπει να είναι τουλάχιστον 1.")
    if not a.pcap and not a.summary_only:
        ap.error("δώσε τουλάχιστον ένα pcap (ή --summary-only)")
    os.makedirs(a.out_dir, exist_ok=True)

    if not a.summary_only:
        pcaps = []
        for arg in a.pcap:                          # αν το shell δεν ανέπτυξε το *, το κάνουμε εδώ
            found = sorted(glob.glob(arg)) if any(c in arg for c in "*?[") else [arg]
            found = [f for f in found if os.path.isfile(f)]
            if not found:
                print(f"ΠΡΟΣΟΧΗ: δεν βρέθηκε αρχείο: {arg}  (έλεγξε τη διαδρομή με ls)", flush=True)
            pcaps += found
        if not pcaps:
            sys.exit("Δεν βρέθηκε κανένα pcap.")
        print(f"{len(pcaps)} αρχεία: " + ", ".join(os.path.basename(f) for f in pcaps), flush=True)
        for pcap in pcaps:
            process(pcap, a)
    summary(a.out_dir)


if __name__ == "__main__":
    main()
