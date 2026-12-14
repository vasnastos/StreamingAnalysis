# StreamingAnalysis

Code, data and results for a bachelor's thesis on **knowledge extraction from network traffic flows using data mining techniques**.

The project has four parts:

1. **Dataset:** 7 daily packet traces of 15 minutes from the public MAWI archive.
2. **Flows:** all the flows of each trace are extracted, about 500 million in the 7 days (`Conversations/`).
3. **Analysis:** TCP, UDP and ICMP flows are analysed separately for each day, and the days are then compared (`analysis.py`, `Analysis/`).
4. **Prediction:** LSTM networks predict the traffic of the next time interval, with a fixed step: TCP traffic per 0.1 s (part A) and total traffic per 1 s (part B) (`DL4NTP/`).

![Flows per day and protocol](Conversations/conversations_summary.png)

## Dataset

The traffic comes from the [MAWI Working Group Traffic Archive](https://mawi.wide.ad.jp/mawi/) of the WIDE project, **samplepoint-F**. This sampling point monitors the transit link of WIDE in Tokyo and, since 2023, also the link to the BBIX exchange point. Each daily trace covers 15 minutes, from 14:00 to 14:15 Japan time. IP addresses are anonymised with Crypto-PAn, and the mapping is consistent only within one daily trace, so the same address on two different days is not necessarily the same host.

**Sample:** 7 consecutive days, from Tuesday 9 to Monday 15 June 2026 (five weekdays and one weekend), the full 15 minutes of each day.

| Date | Day | Flows | TCP | UDP | ICMP | Other | Packets | Volume (GB) |
|---|---|---|---|---|---|---|---|---|
| 09/06/2026 | Tuesday | 70,425,949 | 33,995,895 | 7,958,599 | 28,457,003 | 14,452 | 533,143,894 | 611.7 |
| 10/06/2026 | Wednesday | 74,758,668 | 38,315,298 | 7,702,724 | 28,628,091 | 112,555 | 464,205,997 | 509.3 |
| 11/06/2026 | Thursday | 67,034,534 | 30,406,991 | 7,842,654 | 28,764,028 | 20,861 | 492,242,532 | 536.0 |
| 12/06/2026 | Friday | 77,898,284 | 41,527,553 | 7,675,436 | 28,674,592 | 20,703 | 491,398,712 | 505.0 |
| 13/06/2026 | Saturday | 67,519,202 | 32,432,090 | 5,844,799 | 28,694,100 | 548,213 | 250,391,696 | 202.8 |
| 14/06/2026 | Sunday | 69,874,495 | 35,001,505 | 5,570,964 | 28,801,697 | 500,329 | 235,479,946 | 199.3 |
| 15/06/2026 | Monday | 72,007,361 | 34,945,344 | 8,072,912 | 28,626,798 | 362,307 | 453,365,286 | 489.7 |
| **Total** | | **499,518,493** | **246,624,676** | **50,668,088** | **200,646,309** | **1,579,420** | **2,920,228,063** | **3,053.9** |

ICMP includes ICMPv6. *Other* is everything that is not TCP, UDP or ICMP: tunnels (GRE, ESP, IP-in-IP), IP fragments and non-IP traffic such as ARP.

**What `Bytes` measures:** the bytes of a flow **within the 15 minutes** of the trace, not necessarily its total size. Flows that were already in progress at 14:00 are counted only from 14:00, and flows that continue after 14:15 are cut there.

## Repository structure

```
StreamingAnalysis/
├── analysis.py                       # analysis per protocol and day, comparison of the days
├── Conversations/                    # the flows (see Conversations/README.md)
│   ├── pcap_conversations.py         # MAWI pcap -> all the flows of the trace, with statistics
│   ├── conversations_<date>.png      # statistics of all the flows of each day
│   ├── conversations_<date>_protocols.csv
│   ├── conversations_summary.csv / .png   # flows per day and protocol, and the total
│   ├── pcap_first_flows.py           # MAWI pcap -> the first N flows (earlier, smaller sample)
│   └── first_5000_flows_<date>.csv / .png
├── Analysis/                         # output of analysis.py (see Analysis/README.md)
│   ├── week_protocols.csv / .png     # the protocols of each day
│   ├── TCP/
│   │   ├── 20260609/ ... 20260615/   # analysis of each day
│   │   └── week_*                    # comparison of the 7 days
│   ├── UDP/                          # same structure
│   └── ICMP/                         # same structure (ICMP and ICMPv6)
└── DL4NTP/
    ├── pcap_timeseries.py            # MAWI pcap -> traffic per 1 s and per 0.1 s (total and per protocol)
    ├── TimeSeries/                   # output of pcap_timeseries.py: one CSV per day and interval
    ├── DL4NTP_A_TCP_100ms.ipynb      # part A: TCP traffic per 0.1 s (Simple, Bidirectional, Stacked LSTM)
    ├── DL4NTP_B_Total_1s.ipynb       # part B: total traffic per 1 s (the same three models)
    ├── Results_A_TCP_100ms/          # output of part A (week_lstm_*)
    └── Results_B_Total_1s/           # output of part B (week_forecast_*)
```

## 1. Flows: `Conversations/pcap_conversations.py`

The script reads a whole MAWI trace and writes **all** its flows, of every protocol, to one CSV file per day. It also draws a PNG with the statistics of the day and, at the end, a summary of all the days: how many flows each day has, per protocol, and how many there are in total.

```bash
python3 pcap_conversations.py 202606*1400.pcap.gz --out-dir Conversations_15min
```

- `--out-dir`: output folder (default `Conversations_15min`)
- `--until`: stop after this many seconds (e.g. `60` for the first minute only)
- `--shards K`: split the flows into K groups, for about K times less memory and K times more time; the result is the same
- `--no-gzip`: write `.csv` instead of `.csv.gz`
- `--summary-only`: only rebuild the summary from the files already in `--out-dir`

It reads the pcap directly, without `tshark`, and needs only Python 3 and matplotlib. It keeps every flow in memory until the end of the trace, about 280 bytes per flow, so a day of 70–78 million flows needs about 20 GB, or less with `--shards`. A day takes roughly 15–30 minutes.

**How a flow is defined:**
- **TCP and UDP:** one flow per pair of IP addresses and ports, in either direction, as in Wireshark's *Statistics → Conversations*. If the same addresses and ports are reused for a new connection within the trace, they count as one flow.
- **Protocols without ports (ICMP, ICMPv6, GRE, ESP, tunnels):** one flow per pair of IP addresses and protocol.
- **IP fragments** other than the first: protocol `Fragment`, one flow per pair of IP addresses.
- **Non-IP traffic (e.g. ARP):** one flow per pair of MAC addresses and EtherType.

The outer header decides the protocol, so a tunnel counts as one flow. VLAN and MPLS tags are skipped.

**Columns:** `Network, Protocol, Address A, Port A, Address B, Port B, Packets, Bytes, Stream ID, Packets A → B, Bytes A → B, Packets B → A, Bytes B → A, Rel Start, Duration, Bits/s A → B, Bits/s B → A`

- A is the source of the flow's first packet.
- `Bytes` is the original frame length of the packets (`frame.len`).
- `Rel Start` is measured in seconds from the first packet of the trace.
- `Stream ID` numbers the TCP flows and the UDP flows separately, in order of start, from 0.
- `Bits/s` is left empty when `Duration` < 5 ms, as in Wireshark.
- Rows are sorted by `Rel Start`.

The CSV files of all the flows (1.5–1.7 GB compressed per day) are too large for GitHub and stay on the server. The repository has their statistics: the PNG of each day, `conversations_<date>_protocols.csv` (flows, packets and bytes per protocol) and `conversations_summary.csv` / `.png`.

**What the flows show:**
- Each day has 67.0–77.9 million flows; the 7 days have 499.5 million flows, with 2.92 billion packets and 3.05 TB.
- **TCP** has 45–53% of the flows and 59–71% of the bytes.
- **ICMP** has 37–43% of the flows, an almost constant 28.5–28.8 million every day, but only 0.6–1.7% of the bytes: its flows have 1.7 packets on average.
- **UDP** has 8–12% of the flows but 21–37% of the bytes, with 10–29 packets per flow on average.
- At the **weekend** the traffic is about half in packets (235–250 million against 453–533 million) and about 40% in bytes (199–203 GB against 490–612 GB), while the number of flows hardly changes (67.5–69.9 million). The weekend flows are smaller: 3.4–3.7 packets per flow, against 6.2–7.6 on the weekdays.

`Conversations/` also holds an earlier, smaller sample: the first 5,000 flows of each day, written by `pcap_first_flows.py` (see `Conversations/README.md`). The analysis no longer uses it.

## 2. Analysis: `analysis.py`

Run it on the server, where the CSV files of all the flows are:

```bash
nohup python3 analysis.py Conversations_15min/conversations_2026*.csv.gz > analysis.log 2>&1 &
```

- `--out-dir`: output folder (default `Analysis`)
- `--groups`: which protocols to analyse, e.g. `--groups TCP` (default `TCP,UDP,ICMP`)

Each protocol group (TCP, UDP and ICMP with ICMPv6) is analysed separately for each day, and the days are then compared. The variable studied is `Bytes`, the bytes of a flow within the 15 minutes.

The script is written for tens of millions of flows per day. It reads each file in chunks, keeps only the numeric columns, analyses one protocol at a time, and keeps from each day only what the comparison of the days needs. It needs about 8 GB of memory for the largest group (the 41.5 million TCP flows of Friday) and roughly 2–3 hours for the 7 days. On a small file (e.g. the 5,000-flow sample) it gives the same results as the earlier version of the script.

**Per day** (`Analysis/<protocol>/<date>/<date>_*`):

| File | Content |
|---|---|
| `describe.csv`, `statistics.csv` | descriptive statistics of the flow fields |
| `DistributionOfDatasetColumns.png` | distribution of each field |
| `correlation.csv`, `correlation_analysis.png` | Spearman correlation between the fields of the same flow |
| `lag_correlation.csv`, `lag_correlation.png` | Spearman correlation of each field of flow *t* with the bytes of flow *t+k* (k = 0, 1, 10, 100) |
| `autocorrelation.csv`, `autocorrelation.png` | autocorrelation of the flow sizes, and of the bytes per 0.1 s |
| `TimeSeries.png`, `per_0.1s.csv` | the bytes of each flow in order of start, and the bytes and number of new flows per 0.1 s over the 15 minutes |
| `baselines.csv` | MAE and RMSE of simple predictions on the last 20% of the flows |
| `summary.csv` | the key figures of the day in one table |

**Comparison of the 7 days** (`Analysis/<protocol>/week_*`):

| File | Content |
|---|---|
| `week_summary.csv` | key figures per day, with weekday and weekend means |
| `week_by_day.png`, `week_distributions.png` | the days side by side |
| `week_similarity_ks.csv`, `week_similarity.png` | Kolmogorov–Smirnov distance between the byte distributions of each pair of days |
| `week_weekday_vs_weekend.csv` | weekdays compared with the weekend |
| `week_heavy_hitters.csv`, `week_heavy_hitters.png`, `week_top_pairs.csv` | the largest flows and the address pairs behind them |
| `week_baselines.csv` | simple predictions with the median taken from the same day or from other days |

The protocols of all the days are compared in `Analysis/week_protocols.csv` and `Analysis/week_protocols.png`. [`Analysis/README.md`](Analysis/README.md) describes every file and how to read the numbers.

## 3. Prediction with a fixed time step: `DL4NTP/`

Two notebooks predict the traffic of the **next time interval** from the 60 intervals before it, one step ahead: from intervals 1–60 the 61st, from 2–61 the 62nd, and so on. The step is fixed, so every value of a series is exactly one interval after the previous one. Both notebooks are based on the DL4NTP code of Fleischer & Myerson (link below) and compare three architectures: **Simple LSTM**, **Bidirectional LSTM** and **Stacked LSTM**.

| | Part A: `DL4NTP_A_TCP_100ms.ipynb` | Part B: `DL4NTP_B_Total_1s.ipynb` |
|---|---|---|
| Open | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vasnastos/StreamingAnalysis/blob/main/DL4NTP/DL4NTP_A_TCP_100ms.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vasnastos/StreamingAnalysis/blob/main/DL4NTP/DL4NTP_B_Total_1s.ipynb) |
| Series | TCP traffic of the trace | total traffic of the trace |
| Fixed step | 0.1 s | 1 s |
| Intervals per day | about 9,000 | about 900 |
| Input window | 60 intervals = the last 6 s | 60 intervals = the last minute |
| Input features | chosen by Spearman correlation (below) | `Mbit/s` |
| Outputs | `DL4NTP/Results_A_TCP_100ms/` (`week_lstm_*`) | `DL4NTP/Results_B_Total_1s/` (`week_forecast_*`) |

**Why a fixed step, and not the next flow.** An earlier version of part A predicted the bytes of the next TCP flow, with the flows in order of start time, using the 5,000-flow sample. Those flows all start within the first 29–45 ms of the trace, so their order is not a time step, and the bytes of one flow are almost unrelated to those of the next (Spearman 0.03–0.07). The LSTMs could only learn a typical flow size, so their predictions were almost flat. With a fixed step, the traffic of an interval is related to that of the previous one (lag-1 autocorrelation 0.6–0.75), and the prediction can follow the changes of the series.

### Data: `DL4NTP/pcap_timeseries.py`

The script reads the full 15-minute MAWI traces and counts the packets and bytes of every interval, in total and per protocol (TCP, UDP, ICMP, Other). It writes one CSV per day and interval to `DL4NTP/TimeSeries/` (`traffic_<date>_1s.csv`, `traffic_<date>_100ms.csv`) and a PNG of the traffic per second. It needs only Python 3 and matplotlib, and reads the pcap directly, without `tshark`.

```bash
python3 DL4NTP/pcap_timeseries.py 202606*1400.pcap.gz --out-dir DL4NTP/TimeSeries
```

### What the notebooks do

- **Split:** each day is handled separately, in time order: **history** (the first 60 intervals, used only as the input of the first prediction), **training** (up to 65% of the day), **validation** (the next 15%) and **test** (the last 20%).
- **Features (part A):** Spearman correlation on the training part only. A field is kept if its correlation with the target is at least 0.3 and its correlation with every field already kept is at most 0.9. From `TCP Mbit/s`, `TCP packets`, `UDP Mbit/s`, `UDP packets`, `ICMP Mbit/s` and `Other Mbit/s`, this keeps `TCP Mbit/s` and `UDP Mbit/s`.
- **Preparation:** `log(1 + x)` and scaling to [0, 1] with `MinMaxScaler`, fitted on the training part only. Each sample is a sliding window of the 60 previous intervals, and the target is the next interval.
- **Models:** 50 LSTM units per layer, `tanh` activation, Adam, the DL4NTP `rmse` loss for all three models, batches of 32, up to 200 epochs. The training windows are shuffled in every epoch; each window carries its own history, and validation and test always come after training. **Early stopping** ends training when the validation loss has not improved for 30 epochs, and the model keeps the weights of its best epoch.
- **Evaluation:** on the test intervals of each day: **MAE**, **MSE** and **RMSE** in Mbit/s, **MAPE** in %, and **R²**, the coefficient of determination 1 − SSE/SST. Three baselines are evaluated on the same intervals: the **previous interval** (persistence), the **mean of the previous 60 intervals**, and the **mean of the first 80%** of the day.
- **Every interval is predicted:** after the history, each model also predicts every interval of training and validation, so the `*_full_*.png` figures show how the prediction follows the traffic over the whole day. The metrics use only the test part.
- **Offline training:** the models are trained on stored files, but every prediction uses only intervals that have already ended, so the same model could predict in real time.
- **Reproducibility:** the random seed is fixed (42).

**Why the earlier predictions were flat:** with the earlier settings (`sigmoid`, batches of 100, up to 30 epochs, patience 5, no shuffling) the models were under-trained. In part B they made only about 6 weight updates per epoch, and their predictions stayed close to the mean: their standard deviation was only 0–14% of that of the actual traffic, and Stacked LSTM gave an almost flat line.

**How to run them:** open a notebook in Google Colab with the buttons above and choose *Runtime → Run all*. A GPU (*Runtime → Change runtime type → T4 GPU*) makes training much faster, especially for part A. The notebook clones this repository by itself to get the CSV files and, at the end, downloads all its outputs as one zip file. To run locally, install the requirements below, start `jupyter notebook` in the repository folder and run all cells. All settings (days, interval, window, epochs, batch size, patience) are in the *Settings* cell.

**Outputs.** The two folders have the same files, with the prefix `week_lstm` (A) or `week_forecast` (B). Every figure has a caption underneath that explains what it shows.

| File | Content |
|---|---|
| `<prefix>_traffic.csv` | mean, standard deviation, minimum and maximum of the target, TCP share and lag-1 autocorrelation, per day |
| `<prefix>.csv` | MAE, MSE, RMSE, MAPE and R² of every model and baseline for each day, with the epochs run and the best epoch |
| `<prefix>_summary.csv` | the same metrics averaged over the 7 days, one row per model (the tables below) |
| `<prefix>_predictions.csv` | actual and predicted traffic of every test interval, for every model and baseline |
| `<prefix>_split.png` | the traffic of each day with history, training, validation and test |
| `<prefix>_full_simple.png`, `_bidirectional.png`, `_stacked.png` | the whole day: actual traffic and the prediction of one model for every interval after the history |
| `<prefix>_predictions.png` | actual and predicted traffic in the test part, the three models together |
| `<prefix>_predictions_simple.png`, `_bidirectional.png`, `_stacked.png` | the same for one model at a time, with the previous-interval baseline |
| `<prefix>_zoom.png` | the first 100 test intervals of each day, one marker per interval |
| `<prefix>_scatter.png` | actual against predicted traffic, one point per test interval |
| `<prefix>_loss.png` | training and validation loss per epoch, for each model and day |

### Results

Every model is trained separately for each day, which gives 7 days × 3 models = 21 trainings per part. The tables are the means of the 7 daily results (`<prefix>_summary.csv`); the daily results are in `<prefix>.csv`.

**Part A: TCP traffic per 0.1 s**

| Model | MAE (Mbit/s) | RMSE (Mbit/s) | MAPE (%) | R² |
|---|---|---|---|---|
| Previous interval | 260.51 | 334.64 | 11.20 | 0.375 |
| Mean of previous 60 intervals | 295.00 | 378.83 | 12.64 | 0.223 |
| Mean of first 80% | 351.53 | 453.18 | 14.69 | -0.108 |
| Simple LSTM | 231.73 | 298.77 | 9.91 | 0.500 |
| Bidirectional LSTM | 231.02 | 297.66 | 9.88 | 0.505 |
| Stacked LSTM | 231.99 | 299.28 | 9.88 | 0.501 |

- All three LSTMs have a lower mean RMSE than every baseline. The best, **Bidirectional LSTM**, has an RMSE of 297.7 Mbit/s against 334.6 Mbit/s for the previous interval (11% lower), a MAPE of 9.88% against 11.20%, and an R² of 0.505 against 0.375.
- Bidirectional LSTM has a lower RMSE than the previous interval on 7 of the 7 days.
- The predictions follow the rises and falls of the actual traffic (correlation 0.65–0.82 per day on the test intervals, for Bidirectional LSTM), but with a smaller amplitude: their standard deviation is about 72% of the actual one. A sudden change cannot be known in advance, so the models react to it in the next step.
- R² stays well below 1. The lag-1 autocorrelation of the series is 0.60–0.75, so part of the change from one interval to the next is random and cannot be predicted from the past.

![Part A: the first 100 test intervals of each day](DL4NTP/Results_A_TCP_100ms/week_lstm_zoom.png)

**Part B: total traffic per 1 s**

| Model | MAE (Mbit/s) | RMSE (Mbit/s) | MAPE (%) | R² |
|---|---|---|---|---|
| Previous interval | 245.34 | 312.01 | 6.65 | 0.206 |
| Mean of previous 60 intervals | 285.11 | 352.92 | 7.72 | 0.014 |
| Mean of first 80% | 308.64 | 384.93 | 8.23 | -0.173 |
| Simple LSTM | 228.55 | 287.77 | 6.11 | 0.346 |
| Bidirectional LSTM | 224.73 | 281.83 | 6.07 | 0.357 |
| Stacked LSTM | 225.82 | 284.03 | 6.08 | 0.344 |

- All three LSTMs have a lower mean RMSE than every baseline. The best, **Bidirectional LSTM**, has an RMSE of 281.8 Mbit/s against 312.0 Mbit/s for the previous interval (10% lower), a MAPE of 6.07% against 6.65%, and an R² of 0.357 against 0.206.
- Bidirectional LSTM has a lower RMSE than the previous interval on 7 of the 7 days.
- The predictions follow the rises and falls of the actual traffic (correlation 0.52–0.73 per day on the test intervals, for Bidirectional LSTM), but with a smaller amplitude: their standard deviation is about 61% of the actual one. A sudden change cannot be known in advance, so the models react to it in the next step.
- R² stays well below 1. The lag-1 autocorrelation of the series is 0.62–0.74, so part of the change from one interval to the next is random and cannot be predicted from the past.

![Part B: the whole day, actual traffic and prediction of Bidirectional LSTM](DL4NTP/Results_B_Total_1s/week_forecast_full_bidirectional.png)

## Requirements

- Python 3 with `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`
- `tensorflow` / `keras` for the LSTM notebooks (already installed in Google Colab)
- `tshark` (part of Wireshark) only for `pcap_first_flows.py`; `pcap_conversations.py` and `pcap_timeseries.py` read the pcap files directly

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn tensorflow
```

## Data source

- MAWI Working Group Traffic Archive: https://mawi.wide.ad.jp/mawi/
- samplepoint-F traces of 2026: https://mawi.wide.ad.jp/mawi/samplepoint-F/2026/
- K. Cho, K. Mitsuya, A. Kato, *Traffic Data Repository at the WIDE Project*, USENIX Annual Technical Conference, FREENIX Track, 2000.

## Links
* [https://github.com/nb0309/Network-Traffic-Analysis-using-Machine-learning/blob/main/anomalydetection.ipynb](https://github.com/nb0309/Network-Traffic-Analysis-using-Machine-learning/blob/main/anomalydetection.ipynb)
* [https://github.com/shikhar-srivastava/Network-Traffic-Classification](https://github.com/shikhar-srivastava/Network-Traffic-Classification)
* [https://github.com/biagiom/spark-network-traffic-classifier](https://github.com/biagiom/spark-network-traffic-classifier)
* [https://github.com/fle1scha/Deep-Learning-Network-Traffic-Prediction](https://github.com/fle1scha/Deep-Learning-Network-Traffic-Prediction)
