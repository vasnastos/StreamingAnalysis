# Flows

The flows extracted from the seven daily MAWI traces (9–15 June 2026, 15 minutes per day). The main [README](../README.md) explains how a flow is defined and what each column means.

## All the flows of the 15 minutes: `pcap_conversations.py`

```bash
python3 pcap_conversations.py 202606*1400.pcap.gz --out-dir Conversations_15min
```

| File | Content |
|---|---|
| `conversations_<date>.csv.gz` | all the flows of the day, one per row, sorted by start time. **Not in the repository:** 1.5–1.7 GB per day, too large for GitHub; they are kept on the server and are the input of [`analysis.py`](../analysis.py) |
| `conversations_<date>.png` | the statistics of the day: flows per protocol, share of flows, packets and bytes per protocol, and new flows per second |
| `conversations_<date>_protocols.csv` | flows, packets and bytes per protocol for that day |
| `conversations_summary.csv` / `.png` | flows per day and protocol (TCP, UDP, ICMP, Other), with the total of all the days |

![Flows per day and protocol](conversations_summary.png)

The 7 days have **499.5 million flows** in total, 67.0–77.9 million per day.

## An earlier, smaller sample: `pcap_first_flows.py`

```bash
python3 pcap_first_flows.py 202606091400.pcap.gz first_5000_flows_20260609.csv --until 60
```

| File | Content |
|---|---|
| `first_5000_flows_<date>.csv` | the first 5,000 flows of the day, whatever their protocol |
| `first_5000_flows_<date>.png` | flows, packets and bytes per protocol of these flows |

An earlier version of the analysis used this sample. All its flows start within the first 29–45 ms of each trace, so it describes only an instant of the traffic, not the 15 minutes. The analysis now uses all the flows (above), and this sample is kept only for reference. `pcap_first_flows.py` uses `tshark` and is practical only for a small number of flows.
