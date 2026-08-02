---
header-includes:
  - \renewcommand{\topfraction}{0.92}
  - \renewcommand{\bottomfraction}{0.9}
  - \renewcommand{\textfraction}{0.06}
  - \renewcommand{\floatpagefraction}{0.72}
  - \setcounter{topnumber}{3}
  - \setcounter{bottomnumber}{2}
  - \setcounter{totalnumber}{5}
---

\begin{titlepage}
\centering
\vspace*{3.2cm}

{\LARGE \textbf{Behavioural Zero-Day Intrusion Detection from System-Call Sequences}\par}

\vspace{2.4cm}

{\large Kushal Krishnappa and Deepak Ramesh\par}

\vspace{1.6cm}

{\large CS 5100 Foundations of Artificial Intelligence\par}

\vspace{0.5cm}

{\large Instructor: Professor Sarita Singh\par}

\vspace{1.6cm}

{\large August 2, 2026\par}

\vfill
\end{titlepage}

# Introduction

Signature-based defences remain the backbone of most host security products, yet they share a well known blind spot. A signature can only match malicious code or behaviour that someone has already seen and catalogued, so a genuinely new exploit, a zero-day, slips through until an analyst writes a rule for it. Fileless and living-off-the-land attacks make this worse, because they reuse trusted binaries and never drop a scannable artefact on disk. The practical question this project starts from is simple: what invariant does every attack, old or new, have to touch?

The answer is the system-call interface. Any payload that wants to read a file, open a socket, spawn a process or escalate a privilege must eventually ask the kernel to do it through a system call. This makes the stream of system calls a process emits a faithful behavioural fingerprint. The insight goes back to Forrest et al. (1996), who showed that the short sequences of system calls a normal Unix process produces are remarkably stable, so a model of "normal" can flag intrusions as deviations from it. That is a behavioural, signature-free detector, and it is exactly the kind of second line of defence that classical signature scanners cannot provide (Liao et al., 2013).

This report builds and evaluates such a detector on the public ADFA-LD benchmark (Creech & Hu, 2013), under a strict unsupervised zero-day protocol. Our goals are threefold. First, to profile normal system-call behaviour with one-class models that never see an attack while being fit. Second, to compare a cheap edge tier of classical detectors against a heavier backend tier of compact deep sequence models. Third, to couple the two into a two-tier cascade and measure the compute-and-precision trade-off that a real deployment would tune. Throughout we report honest ranking metrics rather than a single headline accuracy, because on this benchmark and under this protocol the honest numbers are what a reader can actually trust.

# Background

## Related work

Host-based intrusion detection from system calls has a long lineage. Forrest et al. (1996) introduced the "sense of self" idea, modelling normal behaviour as a set of short contiguous call sequences and treating unseen sequences as anomalies. The ADFA-LD dataset we use was produced by Creech and Hu (2013) explicitly to retire the ageing KDD collection and to provide modern Linux attacks for host IDS research. Their follow-up work showed that semantic patterns over contiguous and discontiguous call subsequences carry strong discriminative signal on the same data (Creech & Hu, 2014). More recent sequence-model work, in particular the LSTM-based system-call language model of Kim et al. (2016), reframed the problem as language modelling: learn to predict the next call on normal traffic, then score how surprising a trace is. Chen et al. (2022) stress that data curation and quality assurance matter as much as the model for machine-learning intrusion detection, a point we take seriously by keeping the evaluation protocol strict and the claims narrow. The broader framing sits inside the anomaly-detection literature surveyed by Chandola et al. (2009) and the IDS review of Liao et al. (2013).

## Machine-learning concepts used

**One-class, unsupervised anomaly detection.** A supervised classifier learns a boundary between labelled classes. That is the wrong tool for zero-day detection for three reasons. A zero-day is unseen by definition, so there are no labels for it to learn. A supervised model only recognises the attack families it was trained on, which defeats the purpose. And attack data is rare, imbalanced and costly to label, while normal behaviour is plentiful. One-class methods sidestep all three by fitting only the normal class and scoring how far a new point sits from it (Chandola et al., 2009). Every model in this project is one-class in exactly this sense.

**TF-IDF over n-grams.** To turn a variable-length trace into a fixed vector for the classical detectors, we slide a window of size n over the call IDs and treat each window as a token, then weight tokens by term frequency times inverse document frequency (Salton & Buckley, 1988). Rare-but-present local call patterns get more weight than ubiquitous ones, which is a sensible prior for behaviour that is mostly boilerplate.

**Isolation Forest.** This detector isolates points with random axis-aligned splits and calls a point anomalous if few splits are needed to separate it (Liu et al., 2008). It is fast and scales well, which makes it attractive for an always-on edge gate.

**One-Class SVM.** The one-class support vector machine of Scholkopf et al. (2001) fits a boundary that encloses most of the normal training mass in a kernel feature space, then scores points by their signed distance from that boundary. With an RBF kernel it captures non-linear normal regions.

**Causal Transformer language model and perplexity.** A Transformer (Vaswani et al., 2017) with a causal mask is an autoregressive next-token predictor, the same objective that underpins modern language models (Devlin et al., 2019). Trained on normal traces it learns the conditional distribution of the next system call. Its anomaly score is the mean per-token negative log-likelihood, equivalently the log of perplexity: a trace the model finds surprising scores high.

**LSTM autoencoder.** The long short-term memory network (Hochreiter & Schmidhuber, 1997) can compress a window into a single code vector and reconstruct it, following the encoder-decoder anomaly-detection recipe of Malhotra et al. (2016). Reconstruction error is the anomaly score, on the assumption that normal windows rebuild cleanly and abnormal ones do not.

# Methodology

## Tools and frameworks

The whole project is implemented in Python. The classical edge detectors and the TF-IDF vectoriser come from scikit-learn (Pedregosa et al., 2011), the two deep backends are written in PyTorch (Paszke et al., 2019) and the numerical and plotting work uses NumPy and Matplotlib. Every experiment is seeded, so the numbers in this report reproduce exactly from the accompanying source and notebook.

## Data source and preprocessing

The data is ADFA-LD, a public host-intrusion benchmark available at
[https://research.unsw.edu.au/projects/adfa-ids-datasets](https://research.unsw.edu.au/projects/adfa-ids-datasets)
(Creech & Hu, 2013). Each sample is one process trace, a space-separated sequence of integer Linux system-call IDs. The benchmark ships three folders: a normal training set, a normal validation set and an attack set whose subfolder names encode the attack family. After dropping traces shorter than six calls (so that n-grams up to n=6 are well defined) we load 833 normal training traces, 4372 normal validation traces and 746 attack traces spread across six families. Across the benchmark 175 distinct call IDs appear, 174 of them in the normal splits.

Figure 1 profiles the data. Its left panel shows how the 746 attacks divide by family. The centre panel contrasts the trace-length distributions: normal traces have a median length of 343 and a long tail out to 4494 calls, while attack traces are somewhat shorter with a median of 290 and a maximum of 2712, so length alone is not a clean separator. The right panel overlays the relative frequency of each call ID for the two classes, and the profiles overlap heavily, which is precisely why a detector has to look at local sequence structure rather than marginal call counts.

\begin{figure}
\centering
\includegraphics[width=0.32\textwidth]{figures/fig_family_counts.png}\hfill
\includegraphics[width=0.34\textwidth]{figures/fig_trace_lengths.png}\hfill
\includegraphics[width=0.32\textwidth]{figures/fig_syscall_freq_overlaid.png}
\caption{The ADFA-LD data at a glance. Left: attack traces per family, spanning six families with the two Hydra brute-force families the most numerous. Centre: normal and attack trace-length distributions, which overlap strongly. Right: relative frequency of each system-call ID for the two classes, whose marginal profiles are similar and so motivate modelling local sequence structure.}
\end{figure}

Two preprocessing paths feed the two tiers. For the edge tier each trace becomes a document of space-joined stride-1 n-gram tokens, which a TfidfVectorizer then turns into an L2-normalised sparse vector capped at 2000 features. Concretely, the trace [6, 174, 45, 3] at n=3 yields the two tokens 6_174_45 and 174_45_3. For the backend tier each trace stays a raw token sequence: distinct training IDs map to contiguous indices above four reserved tokens (PAD, BOS, EOS and UNK), giving a vocabulary of 178, and each trace is wrapped with begin and end markers. Deduplication is applied within the normal class only, never touching attacks. Importantly the featurizers and detectors are fit on the normal training split alone.

## Models and the zero-day protocol

The edge tier runs an Isolation Forest (200 trees, seeded) and an RBF One-Class SVM (nu = 0.1, gamma = scale) over the TF-IDF vectors, swept across n in {3, 5, 6}. The backend tier trains two compact models on fixed windows of 64 tokens taken at stride 32 from the normal training traces. The Transformer LM has an embedding width of 64, four attention heads, two causal encoder layers and a feed-forward width of 128; its score is the mean per-token negative log-likelihood. The LSTM autoencoder uses a single 64-unit encoder and decoder with a repeat-vector bottleneck; its score is the mean per-token reconstruction cross-entropy. Both train for 10 epochs with Adam at a learning rate of 0.001 and a batch size of 64, and both are seeded.

The zero-day protocol is the heart of the evaluation and is drawn in Figure 2. We fit the featurizer and the detector on the normal training split. We then split the normal validation split into two halves with a seeded shuffle: one half calibrates a decision threshold to hit a target false-positive rate, the other half is held out as the normal test set. Testing scores that held-out normal half against all 746 attacks, which the model has never seen. Ranking metrics are computed over this test-normal (label 0) versus attack (label 1) pool, and operating-point metrics come from thresholding the same scores. Because the attacks are unseen until test time, this measures generalisation to novel behaviour rather than memorisation of known attacks.

![The machine-learning methodology pipeline and the zero-day evaluation split. The edge path and the backend path both fit on normal traffic only; attacks stay unseen until the test stage.](figures/fig_pipeline.png){width=78%}

## The two-tier cascade

The two tiers are designed to be composed, not chosen between. The deployment end goal, sketched in Figure 3, is a two-tier eBPF runtime: a lightweight always-on edge scorer on the host and a heavier backend confirmer behind it. The edge gate is deliberately recall-biased, an OC-SVM at n=5 run at a permissive 20% false-positive rate, so on a live host it flags generously and cheaply. The backend confirmer is deliberately precision-biased, the Transformer LM run at a strict 1% false-positive rate. A trace raises an alert only when both tiers fire, an AND rule that forwards only the traffic the gate finds suspicious to the expensive model. This diagram is a design sketch for context; no measured number in this report depends on it. To make the compute contrast concrete we also measured per-trace scoring cost: the edge scorer takes about 367.74 microseconds per trace against 3.53 milliseconds for the backend, so the backend is close to ten times heavier and worth gating.

![The two-tier eBPF deployment architecture, presented as the intended end goal rather than a shipped system. A cheap edge scorer gates traffic to a heavy backend confirmer.](figures/fig_architecture.png){width=84%}

# Results

## Ranking metrics

Table 1 collects the ranking metrics for every configuration. Two findings stand out immediately.

| Tier | Model | n | ROC-AUC | PR-AUC | Recall @1% FPR | Recall @5% FPR |
|------|-------|---|---------|--------|----------------|----------------|
| Edge | Isolation Forest | 3 | 0.4929 | 0.2756 | 0.0268 | 0.0925 |
| Edge | Isolation Forest | 5 | 0.4957 | 0.3097 | 0.0214 | 0.1247 |
| Edge | Isolation Forest | 6 | 0.3303 | 0.1931 | 0.0000 | 0.0107 |
| Edge | One-Class SVM | 3 | 0.7916 | 0.5042 | 0.0389 | 0.1501 |
| Edge | One-Class SVM | 5 | 0.7384 | 0.5003 | 0.0550 | 0.1501 |
| Edge | One-Class SVM | 6 | 0.6675 | 0.4622 | 0.0469 | 0.1367 |
| Backend | Transformer LM | - | 0.8182 | 0.6354 | 0.1595 | 0.3499 |
| Backend | LSTM autoencoder | - | 0.5577 | 0.4144 | 0.0469 | 0.2319 |

Table 1: Zero-day ranking metrics. Higher is better throughout.

The first finding is that the Isolation Forest is degenerate on this representation, and we report it plainly because it is a real result rather than a bug. Across every n it sits at a ROC-AUC of about 0.50, essentially a coin flip, and it even drops below chance at n=6. On the high-dimensional L2-normalised sparse TF-IDF vectors its axis-aligned random splits find almost nothing to isolate, and many attack traces are largely out of vocabulary, so their near-zero vectors look reassuringly normal. The result reproduces deterministically. The second finding is that the RBF One-Class SVM works: it reaches a ROC-AUC of 0.7916 at n=3 and is the usable edge baseline we carry forward. Figure 4 collects the edge diagnostics: its left panel shows the two ROC curves at n=3 side by side, and its right panel traces how each metric moves as n grows, with the OC-SVM steadily worsening as longer n-grams grow sparser and the Isolation Forest never leaving the diagonal.

\begin{figure}
\centering
\includegraphics[width=0.38\textwidth]{figures/fig_edge_roc.png}\hfill
\includegraphics[width=0.58\textwidth]{figures/fig_edge_ngram_sweep.png}
\caption{Edge detectors. Left: ROC curves at n=3, where the One-Class SVM separates the classes while the Isolation Forest tracks the chance diagonal. Right: ROC-AUC and recall at 5\% FPR versus n-gram size, both favouring the One-Class SVM and both falling as n grows and the token space becomes sparser.}
\end{figure}

Turning to the backend, the Transformer LM is the strongest detector in the whole project at a ROC-AUC of 0.8182, and it clearly beats the LSTM autoencoder at 0.5577. Figure 5 shows the two backend ROC curves in its left panel and the score distributions they come from in its right panel. The autoencoder barely separates the two classes because squashing a whole window into one bottleneck code vector discards the sequential structure that the next-token model exploits. The next-token objective keeps every position accountable, and surprise accumulates over a trace, which is what gives the language model its edge.

\begin{figure}
\centering
\includegraphics[width=0.42\textwidth]{figures/fig_backend_roc.png}\hfill
\includegraphics[width=0.54\textwidth]{figures/fig_backend_score_dist.png}
\caption{Backend detectors. Left: ROC curves, where the causal Transformer language model is the strongest detector and the LSTM autoencoder is close to chance. Right: the Transformer LM anomaly-score distributions for normal and attack traces, with the attack mass sitting to the right of the calibrated threshold.}
\end{figure}

## Per-family recall

Table 2 breaks the Transformer LM's recall down by attack family at its 1% false-positive threshold, and Figure 6 gives the matching per-family view for the edge One-Class SVM. The two Hydra brute-force families are the easiest to catch, because their tight repetitive authentication loops look very unlike normal behaviour, while Web_Shell is the hardest, since a web shell blends into ordinary web-server activity. The absolute recall values are modest, which is expected under an unsupervised zero-day setting and is discussed below.

| Family | Traces | Recall @1% FPR |
|--------|--------|----------------|
| Adduser | 91 | 0.1429 |
| Hydra_FTP | 162 | 0.2099 |
| Hydra_SSH | 176 | 0.1761 |
| Java_Meterpreter | 124 | 0.1613 |
| Meterpreter | 75 | 0.1333 |
| Web_Shell | 118 | 0.0932 |

Table 2: Transformer LM per-family recall at a 1% false-positive threshold.

![Per-family recall for the edge One-Class SVM. The Hydra families are the most detectable and Web_Shell the least, matching the backend pattern.](figures/fig_edge_per_family_recall.png){width=52%}

## Operating-point metrics

A project like this is often asked for accuracy, an F1 score and a confusion matrix. We produce all three without ever training a supervised classifier, by fixing each detector at a calibrated threshold and reading the confusion matrix off the (normal-test = negative, attack = positive) pool. The two single detectors use their 5% false-positive threshold; the cascade uses its designed composite point. Table 3 gives the summary and Figure 7 gives the three confusion matrices.

| Detector | Accuracy | Precision | Recall | F1 |
|----------|----------|-----------|--------|-----|
| One-Class SVM (n=3) at 5% FPR | 0.7503 | 0.5333 | 0.1501 | 0.2343 |
| Transformer LM at 5% FPR | 0.8029 | 0.7373 | 0.3499 | 0.4745 |
| Two-tier cascade (gate 20% AND confirm 1%) | 0.7677 | 0.8736 | 0.1019 | 0.1825 |

Table 3: Operating-point metrics. The single detectors are thresholded at 5% FPR; the cascade uses its designed operating point.

The pattern matches the ranking metrics. The Transformer LM posts the best F1 at a 5% budget, catching 261 of 746 attacks against 93 false alarms on 2186 normal test traces. The edge OC-SVM trails it, and the cascade posts the highest precision of the three at 0.8736, because requiring both tiers to agree strips almost every false alarm out (only 11 remain) at the cost of recall. These numbers characterise this benchmark and this protocol only. They are not a live-traffic accuracy claim.

\begin{figure}
\centering
\includegraphics[width=0.31\textwidth]{figures/fig_cm_ocsvm.png}\hfill
\includegraphics[width=0.31\textwidth]{figures/fig_cm_transformer.png}\hfill
\includegraphics[width=0.31\textwidth]{figures/fig_cm_cascade.png}
\caption{Confusion matrices at the operating threshold. Left to right: the edge One-Class SVM and the Transformer LM at their 5\% FPR thresholds, and the two-tier cascade at its composite point.}
\end{figure}

## The two-tier cascade

Table 4 and Figure 8 report the cascade against each tier used alone. The story is compute and precision. The heavy Transformer runs on only 18.8% of traffic, roughly a fivefold cut in backend work, and the cascade false-positive rate falls to 0.0050, about half of the backend-alone rate of 0.0101. The cost is recall, since an AND cascade only catches attacks that clear both tiers. The edge-gate false-positive rate is the tuning knob here, and a real deployment would pick its point from its backend compute budget and its target recall.

| Configuration | Recall | FPR | Backend load |
|---------------|--------|-----|--------------|
| Edge gate alone (OC-SVM n=5 at 20% FPR) | 0.6072 | 0.1880 | 100% |
| Backend alone (Transformer LM at 1% FPR) | 0.1595 | 0.0101 | 100% |
| Two-tier cascade (edge AND backend) | 0.1019 | 0.0050 | 18.8% |

Table 4: Two-tier cascade against each tier alone. Backend load is the fraction of traffic the heavy model has to score.

![Two-tier cascade trade-off. The cascade roughly halves the false-positive rate and sends only a fifth of traffic to the heavy model, at a recall cost.](figures/fig_twotier_tradeoff.png){width=54%}

## Example outputs

To make the pipeline concrete, the featurizer turns the trace [6, 174, 45, 3] at n=3 into the tokens 6_174_45 and 174_45_3, which TF-IDF then weights by rarity. On the scoring side the Transformer LM assigns each trace a mean per-token negative log-likelihood: a normal validation trace typically lands below the calibrated threshold and is passed, while an unseen Meterpreter trace tends to land above it and is flagged. Repeating that decision across the 2932 test traces is exactly how the confusion matrices in Figure 7 are populated.

# Discussion

## Limitations

Several limitations bound what these numbers mean. ADFA-LD is a 2013 benchmark and it is small, with under a thousand normal training traces. Our protocol scores each trace independently with no session grouping, which is the hardest honest setting and gives up the extra signal that pooling calls from one login session would provide. Because the whole pipeline is unsupervised and never sees an attack label at fit time, the absolute recall is deliberately lower than the supervised results reported in the literature on the same data (Creech & Hu, 2014); a supervised model that trains on labelled attacks is solving an easier problem and its numbers are not comparable to ours. The Isolation Forest result is a limitation of that model on sparse TF-IDF rather than of the idea of an edge gate. Finally we make no live-traffic accuracy claim: the eBPF runtime in Figure 3 is an intended deployment end goal, not a measured system, and every metric here is an offline benchmark measurement.

## Interpretation

The results tell a coherent story. Local sequence structure carries the signal, which is why the One-Class SVM over n-grams beats the Isolation Forest so decisively and why the next-token Transformer beats the bottleneck autoencoder. Modelling the conditional distribution of the next call, position by position, preserves the ordering information that both the marginal call frequencies in Figure 1 and the autoencoder's single code vector throw away. The cascade then shows that the two working detectors are complementary in cost: a cheap gate can absorb most of the traffic and a precise confirmer can clean up the alerts, which is the compute-plus-precision trade a real deployment actually cares about.

## Potential improvements

The most promising next steps follow directly from the limitations. Grouping calls into sessions before scoring should lift recall by aggregating weak per-trace evidence. Richer features, in particular the discontiguous call patterns of Creech and Hu (2014), could give the edge tier more to separate. On the deep side, a larger Transformer trained for longer, or an ensemble that averages the language-model and autoencoder scores in the spirit of Kim et al. (2016), is a natural extension. Adaptive thresholding that tracks drift in normal behaviour, together with evaluation on a newer and larger benchmark, would move the work closer to something deployable. Careful data curation, as Chen et al. (2022) argue, would underpin all of it.

# Conclusion

This project built a behavioural, signature-free intrusion detector on the ADFA-LD benchmark under a strict unsupervised zero-day protocol, and evaluated it honestly. The headline results are that the compact causal Transformer language model is the strongest single detector at a ROC-AUC of 0.8182, that the RBF One-Class SVM is a usable cheap edge gate at 0.7916, that the Isolation Forest is degenerate on sparse TF-IDF and that an AND cascade trades some recall for much higher precision and a roughly fivefold cut in heavy-model work. That split is exactly what a two-tier edge-and-backend runtime wants.

The main lesson we take away is that on this problem the representation and the objective matter more than raw model capacity: the same data yields a near-random detector or the best detector depending on whether local ordering is preserved. A second lesson is the value of reporting the awkward result, the degenerate Isolation Forest, rather than quietly dropping it, because it explains why the edge tier is built the way it is. A third is that ranking metrics and calibrated operating points tell a fuller and more honest story on an imbalanced anomaly problem than a single accuracy figure ever could.

## Individual Contributions

**Kushal Krishnappa** led the problem framing and the zero-day evaluation design. He built the ADFA-LD data layer and the n-gram plus TF-IDF feature pipeline, implemented the edge-tier detectors (Isolation Forest and One-Class SVM) and the n sweep, and wrote the evaluation protocol, the metrics and the operating-point analysis, including the two-tier cascade experiment. He wrote the Methodology and Results sections.

**Deepak Ramesh** built the deep backend models, the compact causal Transformer language model and the LSTM autoencoder, and their training, and ran the head-to-head backend comparison. He led the literature review and the Background, wrote the Discussion and limitations, and produced the figures, the consolidated notebook narrative and the presentation slides.

# References

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing Surveys, 41*(3), Article 15.

Chen, H., Tran, N., Thumati, A. S., Bhuyan, J., & Ding, J. (2022). Data curation and quality assurance for machine learning-based cyber intrusion detection. *ACM Journal of Data and Information Quality, 14*(1).

Creech, G., & Hu, J. (2013). Generation of a new IDS test dataset: Time to retire the KDD collection. *IEEE Wireless Communications and Networking Conference (WCNC)*, 4487-4492.

Creech, G., & Hu, J. (2014). A semantic approach to host-based intrusion detection systems using contiguous and discontiguous system call patterns. *IEEE Transactions on Computers, 63*(4), 807-819.

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171-4186.

Forrest, S., Hofmeyr, S. A., Somayaji, A., & Longstaff, T. A. (1996). A sense of self for Unix processes. *Proceedings 1996 IEEE Symposium on Security and Privacy*, 120-128.

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780.

Kim, G., Yi, H., Lee, J., Paek, Y., & Yoon, S. (2016). LSTM-based system-call language modeling and robust ensemble method for designing host-based intrusion detection systems. *arXiv preprint arXiv:1611.01726*.

Liao, H.-J., Lin, C.-H. R., Lin, Y.-C., & Tung, K.-Y. (2013). Intrusion detection system: A comprehensive review. *Journal of Network and Computer Applications, 36*(1), 16-24.

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *Eighth IEEE International Conference on Data Mining (ICDM)*, 413-422.

Malhotra, P., Ramakrishnan, A., Anand, G., Vig, L., Agarwal, P., & Shroff, G. (2016). LSTM-based encoder-decoder for multi-sensor anomaly detection. *arXiv preprint arXiv:1607.00148*.

Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems, 32*.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513-523.

Scholkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., & Williamson, R. C. (2001). Estimating the support of a high-dimensional distribution. *Neural Computation, 13*(7), 1443-1471.

Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*.
