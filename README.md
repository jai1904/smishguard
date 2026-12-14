# smishguard

On-device SMS scam detection for iOS — with a provenance audit of the public
corpora it is trained on, and an adversarial robustness evaluation.

**Status:** week 1 of 6. Data audit and baseline complete; the Core ML
deployment path converts, runs and is numerically verified on the dev Mac.

---

## Why this repo leads with a data audit

The obvious version of this project is "train a classifier on a public smishing
dataset, report 99% accuracy." The first run here did exactly that: **F1 0.992**.
Auditing the data moved that number twice, in two different senses:

| evaluation | F1 |
|---|---:|
| naive split, same corpora | 0.992 |
| **in-distribution**, split on paraphrase families | **0.956** |
| **cross-corpus transfer**, excluding near-duplicates of training data | **0.829** |

The second number corrects a leak. The third answers a harder and more useful
question — what happens on messages unlike anything in training — and is the one
that should be quoted for a filter meant to meet novel scams.

Three compounding problems got us there:

### 1. The "2025" dataset is largely a 2012 dataset re-labelled

46.4% of unique texts in the Mendeley (2025) balanced spam/smishing corpus
appear verbatim in the UCI SMS Spam Collection (2012). The re-labelling is
deterministic: UCI `ham` stays `ham`; UCI `spam` is *subdivided* into Mendeley
`spam` and `smishing`.

Verbatim overlap understates it. Measured per class, counting exact copies and
then near-duplicates at ≥0.70 cosine:

| Mendeley class | exact UCI copy | near-duplicate | no close UCI relative |
|---|---:|---:|---:|
| ham | 3,022 | 256 | 115 |
| smishing | 395 | 1,595 | 664 |
| spam | 405 | 1,314 | 225 |

So **75% of the `smishing` class is UCI spam, verbatim or paraphrased.** Only
664 messages have no close UCI relative.

### 2. Most of the remainder is thesaurus-augmented, not collected

613 messages contain the word `embody` — all in Mendeley, all labelled
malicious, none grammatical:

```
urgent! dear fl1pkart customer, we embody sample to contact you...
urgent we embody trying to contact you last weekends draw shows...
```

UCI's original is the well-known *"we are trying to contact you"*. A systematic
scan (`scripts/detect_augmentation.py`) finds **21 tokens** appearing ≥40 times
and ≥98% exclusively in one corpus — `ingest`, `yell`, `constitute`, `possess`,
`arrogate`, `suffice`, `institutionalize` — substitutions for *eat, shout, be,
have, claim, be enough*. A model rewarded for learning these is being rewarded
for identifying the **generator**, not the threat.

### 3. The paraphrases break the train/test split

This is the one that actually destroyed the headline number. Thesaurus siblings
share neither exact text nor a template key, so a conventional grouped split
separates them happily:

```
TRAIN (UCI)      our mobile number has won £5000, to claim calls us back
                 or ring the claims hot line on 09050005321
TEST  (Mendeley) our mobile number experience advance £5000, to claim calls
                 us back or environ the claims hot line on 0905...
```

Measured with char 3–5-gram cosine similarity, **51.8% of test rows had a
near-duplicate in train** at ≥0.70. `src/smishguard/near_dup.py` runs union-find
over that similarity graph; the 9,130 deduplicated messages collapse into
**5,091 paraphrase families** (largest: 93 messages). Splitting on those
families drops leakage to 2.3%.

Threshold chosen by inspection: at 0.70 every sampled pair is the same message;
at 0.60 unrelated short texts start merging.

Full numbers: [`reports/source_audit.md`](reports/source_audit.md) ·
[`reports/augmentation_artifacts.md`](reports/augmentation_artifacts.md)

## Results

TF-IDF + logistic regression, split on semantic paraphrase families.

| ablation | precision | recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| none (headline) | 0.992 | 0.924 | **0.956** | 0.993 |
| URLs deleted | 0.989 | 0.919 | 0.953 | 0.992 |
| numbers deleted | 0.993 | 0.919 | 0.954 | 0.993 |
| URLs + numbers deleted | 0.987 | 0.917 | 0.950 | 0.992 |

Ablations **delete** the matched span rather than substituting a placeholder.
This matters: `TfidfVectorizer` tokenises `<NUM>` to the ordinary token `num`,
so placeholder-substitution hands the model a clean *contains-a-phone-number*
boolean — the very shortcut the ablation is meant to remove. With placeholders,
"ablated" models scored **higher** than the baseline.

Deleting both URLs and numbers costs only 0.006 F1, so the signal is largely
lexical rather than surface-feature shortcut. A classifier using *only* the
`source` column scores 0.896 accuracy, which is the floor any result must clear.

**Source-held-out transfer — the number that matters:**

| test set | n | malicious | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|
| all Mendeley rows | 3,971 | 91% | 0.999 | 0.933 | 0.965 |
| Mendeley rows with no UCI near-duplicate | 894 | 88% (785/109) | 1.000 | 0.708 | **0.829** |

Trained on UCI and tested on the 894 Mendeley messages with no close UCI
relative, **recall falls to 0.708** — 229 of 785 malicious messages missed.
Precision holds at 1.000, so the model fails by staying silent rather than by
crying wolf. For a scam filter that is the better failure mode, but note the
test set is 88% malicious, so precision at this prevalence is easy.

**What the 229 misses actually are** matters more than the number.
`scripts/analyse_misses.py` tags each one and reports the miss rate per group
([`reports/transfer_misses.md`](reports/transfer_misses.md)):

| group | n malicious | miss rate |
|---|---:|---:|
| carries an augmentation artifact token | 405 | **0.205** |
| Indian-context markers | 178 | **0.371** |
| neither | 202 | **0.396** |

Messages carrying a thesaurus artifact are the ones the model gets *right* most
often — about half the miss rate of everything else. That is not robustness; it
is more evidence the model learned the generator's fingerprint. Where the
fingerprint is present, the job is easy. **Adversarial paraphrase training would
target the part that already works.**

The failures are concentrated in messages without that fingerprint, and their
visible content is Indian commercial and financial SMS — Noida real-estate
priced in PSF, PayTM KYC suspensions, FASTag notices, Tata Safari lucky draws —
which 2005–2012 UK spam (`call 0906…`, `txt`, `£1000 prize`) has no vocabulary
for.

A keyword tagger cannot cleanly separate the two causes, and the `Indian-context`
figure is a floor: several messages tagged `neither` are plainly from the same
ecosystem but contain none of the listed keywords. What the data does support is
that **0.829 is dominated by distribution shift rather than word-substitution
brittleness** — which is why a local evaluation set is the next roadmap item
rather than a nice-to-have.

Ham false positives are 0/72 on Mendeley ham and 7/900 on UCI ham. Too few
either way to conclude the model did or did not learn corpus style.

Full numbers: [`reports/baseline.md`](reports/baseline.md)

## On-device: the linear model ships, not the transformer

`scripts/export_linear_model.py` writes the fitted vocabulary, idf,
coefficients and vectorizer params to JSON, and `ios/SmishGuardCore` is a Swift
package that reimplements scoring exactly.

| | linear baseline | MiniLM (Core ML) |
|---|---|---|
| size | **1.36 MB** JSON (23,034 features) | 45.2 MB `.mlpackage` |
| parity with training | max \|Δp\| **4.44e-16** over 9,130 rows, **0** label disagreements | 6.17e-05 max logit diff |

The linear model wins for a Message Filter extension: coremltools cannot
convert a `TfidfVectorizer` at all, and an extension is a short-lived,
memory-constrained process where 45 MB is a real risk.

Reimplementing sklearn's analyzer in Swift is the part that is easy to get
quietly wrong. Each trap below is covered by a fixture generated from
sklearn's own `build_analyzer()`:

- **lowercase happens before accent stripping** — reversing it changes `CAFÉ`
- **iterate unicode scalars, not `Character`s** — Swift Characters are grapheme
  clusters; Python iterates code points
- **`strip_accents="unicode"`** is NFKD then dropping scalars with non-zero
  *canonical combining class* — not the same as general category `Mn`
- **`\w` is `isalnum() or "_"`** — ICU's `\w` disagrees, so the predicate is
  hand-rolled against Unicode general categories
- **`\b\w\w+\b` drops length-1 tokens** — `u` and `½` both vanish

`LinearModel` refuses to load an export whose params differ from what it
implements, rather than scoring differently in silence.

### What it does on Australian scams

A probe of 10 hand-written 2026 AU messages (`AustralianProbeTests`) gets 10/10
at the shipped threshold — but the margins are the story, not the score:

| message | p(malicious) |
|---|---:|
| Linkt toll scam | 0.503 |
| myGov suspension scam | 0.573 |
| AusPost parcel scam | 0.741 |
| **benign** Australia Post tracking | 0.442 |
| **benign** medical appointment | 0.449 |

Scams land between 0.50 and 0.78; legitimate transactional SMS reach 0.449. On
these probes the top drivers are `com`, `your`, `to`, `you have` — register
words, not scam semantics. The toll scam clears the line by 0.003. Nudge the
wording and it flips.

This is what the 0.829 transfer number feels like in practice, and it is the
concrete argument for a modern Australian training set.

### Choosing the threshold

A filter that *hides* messages has asymmetric costs, so the obvious move is to
raise the bar above 0.5. The data says don't ([`reports/threshold.md`](reports/threshold.md)):

| threshold | in-dist. ham FP | in-dist. recall | transfer ham FP | transfer recall |
|---|---:|---:|---:|---:|
| **0.50** | 7/972 | 0.924 | **0/109** | **0.708** |
| 0.60 | 2/972 | 0.907 | 0/109 | 0.646 |
| 0.70 | 1/972 | 0.882 | 0/109 | 0.549 |

On cross-corpus transfer there are already **zero** ham false positives at 0.50,
so raising the threshold buys no precision there and costs 125 more missed
scams. In-distribution it trades 6 fewer false positives for 37 more misses.
The shipped default is therefore **0.50**, defined once in
`LinearModel.defaultThreshold` and used by the scorer, the extension and the
probes, so the number in this README is always the number that ships.

This is a product decision as much as a statistical one — if hiding a single
legitimate OTP is unacceptable, 0.60 is defensible. It is one constant.

## Core ML path (transformer, for later)

`scripts/coreml_smoke.py` converts a MiniLM-sized classifier (22.7M params) to
Core ML, checks numerical parity, and benchmarks it:

| | |
|---|---|
| Core ML package | 45.2 MB (fp16, ML Program, iOS 17 target) |
| PyTorch ↔ Core ML max logit difference | 6.17e-05 over 5 probes |
| Latency | p50 0.82 ms, p95 1.18 ms — **measured on the dev Mac, not an iPhone** |

Run on day 1 deliberately, and it earned its place: coremltools 9.0 cannot
convert a traced BERT under NumPy 2.x, raising `TypeError: only 0-dimensional
arrays can be converted to Python scalars` from `mil/frontend/torch/ops.py`
because NumPy 2 removed implicit size-1-array→scalar conversion. Pinning
`numpy<2` fixes it, which forces `pandas 2.2.*` (pandas 3.x will not import
under NumPy 1). Full rationale is commented in `pyproject.toml`; exact working
versions are in `requirements-lock.txt`, which pins third-party packages
only — install the project itself with `uv pip install -e ".[deep,dev]"`.

The linear baseline cannot be exported the easy way — coremltools rejects
`TfidfVectorizer` ("Transformer 'TfidfVectorizer()' not supported"), so shipping
it means exporting vocabulary, idf and coefficients as JSON and scoring in
Swift.

## Limitations

This is **SMS spam detection on legacy corpora**, not modern smishing
detection. Calling it the latter would overstate it. Missing:

- **Modern attack patterns (2024–2026):** parcel-delivery lures, toll-road and
  infringement scams, bank impersonation, MFA-fatigue texts.
- **Benign transactional SMS** — OTPs, delivery notices, bank alerts. This is
  the hard negative class a deployed filter must not flag, and neither corpus
  has it. **This one is now measured, and it is the project's main finding:**
  against 6,266 real business SMS from a live phone the shipped filter junks
  **78%** of them, and **49 of 58** hand-checked Australian messages — bank
  passcodes, myGov codes, parcel notifications. The model's strongest *ham*
  features are `my`, `me`, `ok`, `da`, `got`, `later`: both corpora oppose
  personal chat to bulk commercial text, so the boundary it learned is
  chat-vs-bulk, not legitimate-vs-fraud. See `reports/personal_fp_audit.md`.
- **Realistic base rates.** Mendeley is balanced 1:1:1; real smishing is rare.

Sources checked and *not* auto-fetchable as of 2026-12-12: `smishtank.com/dataset`
→ HTTP 404, and the IMC 2025 "Fishing for Smishing" repo → 404/private. Mirrors
of both sit in `github.com/MarazMia/SMISH_DT`, which carries **no licence** and
republishes other people's data; deliberately not used.

### Data sources and licences

Verified on 2026-12-14 against each publisher's own metadata — Mendeley's
public API, UCI's dataset record, GitHub's licence endpoint — rather than
inferred from how a landing page looks:

| corpus | creators | identifier | licence |
|---|---|---|---|
| UCI SMS Spam Collection (collected 2011, donated 2012) | Tiago A. Almeida, José María Gómez Hidalgo | `10.24432/C5CC84` | **CC BY 4.0** |
| SMS Phishing Dataset (2022) | Sandhya Mishra, Devpriya Soni | `10.17632/f45bkkt8pr.1` | **CC BY 4.0** |
| Balanced spam/smishing dataset (2025) | Miriam Munoz, Muhammad Islam (George Washington University) | `10.17632/vmg875v4xs.1` | **CC BY 4.0** |
| NC State smishing corpus (2022–23) | Nahapetyan et al., `wspr-ncsu/sms-phishing` | IEEE S&P 2024 | **MIT** |

All four permit redistribution with attribution, which settles the question
this section used to leave open: `reports/transfer_misses.md` reproduces 12
Mendeley messages verbatim, and that is within CC BY 4.0. **Changes were
made** — every corpus is deduplicated, re-labelled, subsetted or perturbed by
`src/smishguard/data.py` and `src/smishguard/adversarial.py`; nothing here is
a publisher's file as published, and nothing in this repo is endorsed by any
of them.

The 2025 Mendeley set is a *derivative*, which is why three rows appear above
for one download. Its own description names Mishra & Soni as the LLM's
training data, and this project's audit found 46.4% of its unique texts are
UCI verbatim (`reports/source_audit.md`). CC BY 4.0 warns that "further
permission may be required for any content within the dataset that is
identified as belonging to a third party" — a clause aimed squarely at a case
like this one. It resolves only because every upstream layer is also CC BY
4.0. Had UCI been restrictive, the 2025 licence alone could not have cured it.

One thing the licence does not settle: two of those 12 reproduced messages
carry phone numbers — a fraudster's callback number in each, as published.
CC BY is a copyright licence, not a privacy clearance. They are scammer
contact details from a public research corpus rather than victim data, and
masking the digits would cost the analysis nothing.

One body of third-party data *is* redistributed, deliberately: the Mozilla
Public Suffix List, **MPL-2.0**, compiled into
`ios/.../PublicSuffixData.swift` by `scripts/export_suffix_list.py` with the
Mozilla notice retained. It is needed on the phone because deciding whether
`commbank-secure.id-check.com` is registered to CommBank is not a thing you
can count dots to answer, and the extension never goes to the network.

## Layout

```
src/smishguard/
  data.py      loaders, URL/number masking, template keys, dedup
  near_dup.py  char-ngram similarity, union-find paraphrase families
  split.py     grouped + source-held-out splits, measured leak report
  model.py     the pipeline definition shared by evaluation and export
  urlfeat.py   offline structural URL features (brand-domain verification)
  sender.py    sender-format classification + the ACMA-register rule
  shipped.py   scores through artifacts/model.json, the on-device weights
  adversarial.py  perturbation operators, each one observed in the corpus
  homoglyph.py the three lookalike populations, and the fold that undoes them
tests/
  test_shipped.py          pins shipped.py to values from the Swift suite
ios/
  SmishGuardCore/          Swift package: analyzer + scorer + parity tests
  SmishGuardApp/           Xcode project: host app + MessageFilter
                           (ILMessageFilterExtension) target
  README.md                Xcode wiring and device-testing steps
scripts/
  download_data.py        fetch corpora into data/raw/<source>/
  audit_sources.py     -> reports/source_audit.md
  detect_augmentation.py -> reports/augmentation_artifacts.md
  run_baseline.py      -> reports/baseline.md
  threshold_sweep.py   -> reports/threshold.md
  analyse_misses.py    -> reports/transfer_misses.md
  extract_personal_sms.py  private phone corpus -> data/raw/ (gitignored)
  audit_personal_fp.py -> reports/personal_fp_audit.md
  retrain_experiments.py -> reports/retrain.md
  audit_ncsu.py        -> reports/ncsu_audit.md
  audit_sender.py      -> reports/sender.md
  build_au_eval.py     -> reports/au_eval.md + data/eval/au_campaigns.json
  adversarial_harness.py -> reports/adversarial.md
  diagnose_au_precision.py -> reports/au_precision.md
  coreml_smoke.py      -> models/smoke_minilm.mlpackage
  export_suffix_list.py -> ios/.../PublicSuffixData.swift + BrandData.swift
  export_url_model.py  -> artifacts/model_url.json (arm D), gitignored
                          + artifacts/parity_hosts.json, parity_urlfeat.json
```

Raw data is gitignored. Not because the licences forbid redistribution —
all four permit it, see *Data sources and licences* — but because the repo
has no reason to carry 10,191 rows it did not collect, and because the
personal corpus beside them must never be committed. The download script
ships instead of the corpora.

## Reproducing

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[deep,dev]"
python -I scripts/download_data.py
python -I scripts/audit_sources.py
python -I scripts/detect_augmentation.py
python -I scripts/run_baseline.py     # ~40s on M6: semantic grouping is O(n^2) sparse
python -I scripts/coreml_smoke.py
python -I scripts/export_linear_model.py      # writes artifacts/ (gitignored)
cd ios/SmishGuardCore && swift test            # parity against scikit-learn
```

## Roadmap

- [x] Provenance audit of public corpora
- [x] Semantic near-duplicate detection and leakage-resistant splitting
- [x] TF-IDF + LR baseline with deletion ablations and honest transfer estimate
- [x] Core ML conversion, numerical parity, latency on dev Mac
- [x] Modern benign evaluation set — 6,266 real business SMS from a live
      phone, redacted, gitignored. Mostly held out; a train/test split on
      paraphrase families was added for the retraining experiment below
- [x] Retrain with benign transactional SMS in the training data — **done,
      and it does not work.** False positives collapse (65% → 0.7%) but the
      model then misses *all six* modern Australian scam probes. See
      `reports/retrain.md`
- [x] Modern *malicious* corpus sourced and audited — NC State's SMS gateway
      phishing release (IEEE S&P 2024, **MIT licensed**): 3,329 distinct
      campaigns from 2022–23, zero overlap with UCI or Mendeley. The audit's
      own finding is that the "34% Russian" third of that corpus is not
      Russian — **0.4%** is. 99.5% of it is one crypto operation that
      disguises the four letters of `USDT` with lookalike characters
      (`ÙŠÐТ`) and leaves the rest in ASCII leetspeak, and 8 messages are
      the real article: English prose rewritten in lookalikes. All of it is
      thrown away by the English filter. See `reports/ncsu_audit.md`
- [x] Three-way retrain: corpus + real benign + modern malicious. Best of
      the three arms by a distance — recall on real modern phishing **97.0%**,
      false positives on real benign SMS **1.8%**, corpus F1 held at 0.953.
      Still not shippable: **48.3%** of the hand-verified Australian messages
      are junked. See `reports/retrain.md`
- [x] Structural URL features (`src/smishguard/urlfeat.py`) — brand-domain
      verification, shorteners, subdomain depth, homoglyphs, all offline.
      Australian false positives 48.3% → **34.5%**, recall 97.6%. Helps,
      nowhere near enough
- [x] **Arm F: let the public suffix list decide what a domain is, not a TLD
      list** (`urlfeat.URL_RE_ANY_TLD`). Arm D's 12 features could be switched
      off for the price of a domain — see the bypass entry below — so arm F
      computes the same 12 over a url pattern that parses a scheme-less host
      on any TLD the PSL recognises. `data.URL_RE` is left frozen, since it
      decides `has_url`, `mask()` and the dedup and campaign keys every report
      counts with. Result: held-out Australian phishing recall 96.2% →
      **98.9%**, Australian false positives **unchanged at 34.5%**, and under
      the attack it was built for, **90.0% against arm D's 78.6%** — paired,
      99 campaigns caught only by F against 6 only by D, **p = 8e-23**. Arm
      D's recall swings 11.7 points on the attacker's choice of TLD; arm F's
      swings 0.2. Costs, not hidden: corpus F1 0.943 → 0.942, NC State
      holdout 97.6% → 97.5%, held-out benign false positives identical at
      2.0%, and 0.5 points behind arm D under the `.ru` composite. Designed
      entirely on the training split, with an assert that no Australian row
      was present. Three defects in the first version were caught by
      asserting invariants over all 18,725 messages, not by any test: the
      suffix gate ate IPv4 hosts so `host_is_ip` fitted on zeros and a raw-IP
      link bypassed the arm completely, an email local part doubled `n_urls`,
      and `SCHEME` accepting dots made `below.https://host` return its host
      twice
- [x] Let structure overrule text (`StructuralOverride`) — hypothesis
      confirmed. Australian false positives 34.5% → **22.4%** at **no cost to
      recall** (97.6%), and the "brand verified yet still flagged" category
      went from 10 to **0**. The override is one-directional: it can only
      clear a message, never condemn one
- [x] Widen the brand allowlist, 28 → **66 brands / 82 domains**, enumerated
      by sector rather than by reading which test messages failed. **Changed
      the Australian figure by nothing**, and that is the informative result:
      of the 13 remaining failures, 5 carry no URL and 8 point at marketing
      shorteners and SaaS tenants, never the sender's own domain — none is on
      an allowlisted brand domain
- [x] Use the sender ID (`src/smishguard/sender.py`) — measured, and the
      answer is mostly no. Sender format alone separates my legitimate
      messages from the modern malicious corpus at **89.0% balanced
      accuracy**, and that number is worthless twice over: the legitimate
      corpus has 0% long-number senders *because the privacy filter in the
      extraction script removed them*, and the rest is collection locale,
      since US carriers cannot use alphanumeric sender IDs at all. The one
      defensible use is a rule taken from regulation rather than from the
      data — under the ACMA SMS Sender ID Register, in force since 1 July
      2026, *brand named in the body + raw phone number as sender* is a claim
      to an identity that is not in the register. It reaches **16.3%** of the
      184 Australian-targeted campaigns in the corpus, and its
      false-positive cost is **unmeasurable with this corpus** — the only
      format it fires on is the one that was filtered out. Left unshipped,
      and not only for that: 64.7% of those campaigns impersonated an
      Australian brand *from an alphanumeric sender ID*, so the format that
      looks most trustworthy is the one attackers used most, and 25.5% rotate
      format mid-campaign. The sender may only ever raise suspicion, never
      clear a message — the mirror of the URL override.
      See [`reports/sender.md`](reports/sender.md)
- [x] A held-out **Australian evaluation set** (`reports/au_eval.md`). The
      modern malicious corpus turned out to contain **184 campaigns
      impersonating Australian institutions** — CommBank, ANZ, Bendigo,
      myGov, ATO, NAB, AusPost, Westpac — which had been sitting in
      *training*, where they measured nothing. Pulled out, excluded from
      every arm, and frozen by a sha256 manifest
      (`data/eval/au_campaigns.json`) that the script **verifies and aborts
      on** rather than silently rewriting. First real Australian recall
      figure the project has: the model **actually on the phone catches
      92.4%** [87.6–95.4] of Australian attacks it has never seen, arm C
      **96.7%**. Arms D and E do *not* beat C — they disagree with it on 7
      campaigns, 4 one way and 3 the other, exact McNemar p = 1.00, and
      quoting the net of one would have hidden that — so the features cost
      nothing in recall and add none either; their value is the
      false-positive side. Checked for leakage against all three sources
      (zero campaigns nearest the legacy corpora; 20 are kit-reuse siblings
      of non-AU NC State ones, and recall holds on the 164 that aren't) and
      for the redaction asymmetry (148 of 184 texts altered, zero decision
      flips). Two review-caught construction bugs are written up in the
      report: DoorDash counted as Australian, and 7 campaigns scored on text
      naming no Australian institution at all
- [x] **`urlfeat` ported to Swift, and porting it found two bugs**
      (`ios/.../PublicSuffix.swift`, `UrlFeatures.swift`,
      `scripts/export_suffix_list.py`). The structural URL features and the
      verified-brand override are what take Australian false positives from
      48.3% to 34.5% to **22.4%**, and none of it could run on the phone
      without the public suffix list — deciding that
      `commbank-secure.id-check.com` is registered to `id-check.com` and not
      to CommBank is not a thing you can count dots to answer, and the
      extension never goes to the network. The list is now compiled in
      (MPL-2.0, 7,315 rules including 444 punycode forms the Python side gets
      for free from IDNA decoding), with parity asserted over **42,474
      rows**: the public corpus, every NC State campaign representative under
      all nine adversarial operators, and zero-width/combining/Cyrillic edge
      cases — **0 host mismatches, 0 feature-vector mismatches**. Two of
      those operators exist because of this port: they swap a host onto a TLD
      the bare-domain branch does not match, so `hosts()` returns nothing and
      parity has to hold on the empty case too. That last
      population is the one that matters: ICU and Python need not agree on
      `\b`, and `BRAND_RE`, `CONFUSABLE` and `URL_RE` all depend on it, so
      mostly-ASCII 2012 text could never have tested it.
      `scripts/export_url_model.py` writes the 12 URL-feature weights beside
      the text block, `LinearModel.swift` scores both, and the override is
      behind an explicit `StructuralOverride` flag that is **off by
      default**. Parity: arm D max |Δp| **1.44e-15** over 13,189 rows with
      0 label disagreements, arm E clearing the same 6 messages Python's
      `StructuralOverride` clears. Every parity figure in this README is
      reproducible to the digit from a cold `swift test`, which it was not
      until the scorer stopped summing its sparse dot product in Dictionary
      order — see `LinearModel.swift`. The export is fitted on the *arms'
      training split* rather than on all data, so `retrain.md`'s 34.5% and
      `au_eval.md`'s 96.2% apply to this artifact directly — refitting on
      everything is what once let arm A be scored and called "the shipped
      model". **Arm D is the configuration deployed, and it is on the phone**:
      rebuilt 2026-12-14, with the app reporting 34,148 features and `12
      (arm D)` link features, so the device moves from 82.8% to a measured
      34.5% Australian false positives. First-call cost on hardware, which
      had never been measured: **44 ms** to load the 2.07 MB model and
      **7 ms** for the first score carrying a link — the one that builds
      7,315 public-suffix rules and compiles 66 brand regexes; **1.8–2 ms**
      a message after that, so the tables are paid once. Upper bounds, since
      an Xcode Run build is Debug by default, and from the app target; the
      extension's own log lines have not been read yet. That 1.8–2 ms is two
      samples, and taking seven on arm F showed why that is not a figure:
      **0.8 to 2.1 ms on byte-identical input**, median 1.9, a 2.6× spread
      that is core scheduling and clock ramping rather than anything in the
      model. Treat per-message cost as "1–2 ms on a Debug build" and nothing
      finer. A min-of-50 harness would fix it and is deliberately **not**
      built: it measures app overhead, not detection quality. **The on-device probe
      reproduces the Mac to three decimals on all four samples** — toll
      0.996, parcel 1.000, benign OTP 0.025, benign appointment 0.410,
      against 0.996 / 1.000 / 0.025 / 0.410 in the probe suite, where the
      pre-deploy build scored the toll lure 0.503 and the appointment 0.449.
      That exercises the whole path, public-suffix parse included. It does
      not test Unicode on device: all four samples are ASCII, so an ICU
      difference between iOS and macOS would not show here. Arm E was declined
      despite 22.4%, because it scores §4's vishing probe at 0.0000 where D
      scores it 0.8341: its override trades Australian precision for a live
      bypass rather than a hypothetical one. Two defects surfaced,
      neither findable from the data. (1) **The override could be cleared on
      an attacker's link.** `https://commbank.com.au@evil.ru/login` read as
      host `commbank.com.au` because host characters stop at `@`, so strict
      verification held and arm E forced p=0 on a message the browser sends
      to `evil.ru`; a second link joined by a comma was swallowed by
      `URL_RE`'s greedy match and never examined. **0 of 18,725** real
      messages contain either shape, which is why every data-derived test
      passed, and why no measured number moved when it was fixed —
      `retrain.md` and `au_eval.md` regenerate byte-identical. It was latent
      rather than live: the override is not deployed, and the port is what
      put it under test. (2) **The adversarial harness was not
      reproducible.** `_target_words` sorted by length alone over a `set`, so
      equal-length words were ordered by hash randomisation and every `1
      word` row drifted between runs. Now a total order, byte-identical
      across `PYTHONHASHSEED` values. No headline number depended on it
- [x] **The URL features can be switched off for the price of a domain
      registration, and then arm D is worse than the arm without them**
      (`reports/adversarial.md` §3d). `data.URL_RE` matches a host with no
      `http://` in front of it only when its TLD is in `_BARE_TLDS`, a list
      that deliberately excludes two-letter TLDs colliding with ordinary
      words after a missing space (`"mail id.convey"`, `"Si.como no"`).
      `.co` is one of them. So `ato-gov.pay-now.co` yields **no host**, all
      12 structural features read their benign zero, and the deployed model
      scores that message **0.215** where the same text on `.com` scores
      0.997. Composed with prose homoglyphing it is not a probe artifact:
      arm D holds **78.6%** against arm C's **85.5%** — *adding* the URL
      features costs 6.9 points under the attack aimed at them, where they
      gain 6.6 under the `.ru` swap that leaves them intact. Which TLD is
      worst depends on which model reads it, so neither is labelled "the
      worst case" any more. Found by porting `urlfeat` to Swift and probing
      one message, not from the data — in natural text the shape is 2.16% of
      NC State campaigns and 0.60% of the public corpus (`.io` ×15, `.cc`
      ×7, `.ly` ×5, `.co` ×5, `.ga` ×4). **Not fixed, deliberately**: the
      exclusion is sound, and `URL_RE` also decides `has_url`, `mask()` and
      the dedup and campaign keys every report counts with, so widening it
      means giving `urlfeat` its own regex and re-measuring everything. The
      defect is that a structural feature takes its benign value when parsing
      fails — §3d had written that sentence once and dismissed it as
      unmountable. I then proposed a missing-data signal as the fix and
      **measured it instead of shipping it: it does not work.** The bare
      indicator fires on 1.53% of malicious and 1.68% of benign messages
      within one corpus, and 2.23% against 8.44% of campaigns on the training
      split, because the benign side is full of real `bit.ly` links the same
      list refuses — fitted, it would be learned as *benign*. The one
      structurally-conditioned variant that does separate (an unparsed domain
      with a hyphen: 6 malicious training campaigns, 0 of 5,224 benign) tops
      out at **3.9%** of what the attack blinds and is undone by not using a
      hyphen. The attack reaches **69.9% of NC State campaigns that have a
      parsed host**, so the only real fix is giving `urlfeat` its own regex —
      a new arm and a full re-measure, not a patch. **That arm is built and
      measured: arm F, above.** It holds 90.0% where arm D holds 78.6% under
      this attack (99 campaigns caught only by F, p = 8e-23), raises held-out
      Australian recall to 98.9%, and does not move Australian false
      positives at all. It closes *this* bypass — the one `_BARE_TLDS`
      created — not bypasses in general: the compiled suffix list is also a
      list an attacker can read, and arm F's own first version proved the
      point by reintroducing a worse one in its fix. **A second mechanism,
      found after the arm was built and measured:** the swap does not only
      blind arm D, it can invert it. `URL_RE`'s bare branch stops at the first
      TLD it knows, so in `attacker.co/my.gov.au/verify` it matches
      `my.gov.au` — a path segment, not the authority — and arm D reports the
      government domain as the host, firing `brand_verified` (−0.61) and
      `brand_verified_strict` (−0.82); under arm E the override would have
      cleared the message outright. Arm F reads the authority and calls it a
      mismatch. This did not inform the choice of arm and could not have: it
      surfaced from an invariant asserted over the Swift parity fixture after
      arm F was already measured, the rows that failed belong to the held-out
      Australian set, and the measured prevalence outside that set is **0 of
      3,145 non-Australian campaigns** (1 of the 184 held out) because it
      needs a brand's genuine domain sitting in the path. The tests for it use
      invented hostnames. **Arm F now ships**, replacing arm D on
      2026-12-14. The reason is the spread, not the Australian recall: arm D
      swings 11.7 points on which TLD the attacker registers and arm F swings
      0.2, holding 96.2% under both `.ru` and `.co` where arm D holds 96.1%
      and 91.0%. The Australian gain (96.2% → 98.9%) is *not* the argument —
      7 campaigns discordant at **p = 0.125**, which is not separable from
      chance. What justifies the preference is the paired test under the
      attack itself: 105 campaigns discordant, 99 caught only by F, **p =
      8e-23**. Arm C was never the alternative at 48.3% Australian false
      positives, and arm F holds those at arm D's 34.5%.
      Deploying it needed a Swift change, not a file swap: arm D and arm F are
      indistinguishable from the model file alone — same `format_version`, same
      12 feature names, same 34,148-token vocabulary — so the export now
      records `url_parser` and `LinearModel` refuses a value it cannot parse
      for. A control test flips that one field on arm F's real export and
      confirms the hybrid is caught: max |Δp| **0.816** and 24 flipped
      verdicts, against 6.7e-16 and 0 when the field is right. On device:
      `12 (arm F)`, 43 ms load, 6 ms cold score — indistinguishable from arm
      D's 44 and 7 — and all five probes match the Mac to three decimals,
      including `ato-gov.pay-now.co` at **0.992** where arm D scored it 0.215
      and allowed it through
- [ ] **Australian benign data in *training* — diagnosed; slow, not blocked**
      (`reports/au_precision.md`). Arm C flags 48.3% of the legitimate
      Australian 58, and none of the three obvious explanations is the
      reason. Not too little benign data: 4,196 real received SMS are in
      the benign class, beside 3,617 UCI and 299 Mendeley legacy ham. Not
      brand-naming: Fisher
      p = 1.00. Not links: 678 held-out benign messages *with* links flag
      at **1.6%**. A paired strip test on the 22 linked false positives
      ranks the real causes — removing the Reply-STOP vocabulary clears
      6/22, removing the link clears 15/22, but **appending seven
      Indian-register tokens and removing nothing clears 22/22**, against
      2/22 for length-matched random nouns. So the mechanism is missing
      *acquittal*, not present incrimination: 12 of the 18 strongest
      benign features in the held-out ham appear in **none** of the 22 —
      three Indian mobile networks, an Indian bank, `otp`, and four
      variants of `bit.ly`, which this model treats as a **benign**
      feature (-3.28) because the legitimate senders it learned from
      route through it. (The report shows those brands as `telco A` /
      `bank A`: they are the senders the benign class is made of, and
      that class is the corpus owner's received SMS, so naming them
      names that person's telco and bank. Coefficients and counts are
      published
      unchanged.)
      70.1% of those 4,196 come from TRAI-format Indian sender IDs, so the
      model's idea of a real institution is an Indian one: naming seven
      Australian institutions is worth -0.67 and clears 4/22, where seven
      Indian ones are worth -22.01 and clear all 22. The Spam Act angle is
      real but secondary — Australian commercial SMS carries opt-out
      language 8.5× as often as the training ham (31.0% vs 3.7%) and UCI
      spam fakes it constantly (11.5% of malicious vs 0.0% of ham), so
      `stop` and `text` sit in the top ten features of 34,148 — but the
      bigram that actually marks an unsubscribe facility ranks 144th, and
      stripping all of it clears only 6. **Slow rather than blocked**, and
      an earlier version of this item said blocked on the false grounds
      that `chat.db` was deleted: the working copy was, the live Messages
      database was not, and `extract_personal_sms.py` can be re-run. The
      fix needs Australian institutional SMS in training from a source
      that is not one of the two held-out test sets — re-extracting
      deepens the register without broadening it (same 22 senders),
      donors would broaden it, and arm E supplies the acquittal
      structurally instead, which is measured and undeployed
- [x] **Adversarial harness** (`reports/adversarial.md`,
      `src/smishguard/adversarial.py`, `src/smishguard/homoglyph.py`). Every
      operator is a mutation observed in the corpus, at the intensity observed
      there — counted per canonical campaign, because one bulk operation
      repeating a shape 12,740 times would otherwise set the intensity for
      everybody. It did, in the first version: see the correction in section 1.
      The headline is measured **within one stratum, paired**, on the 2,593
      campaigns that host on `.com`: rewrite the prose in Cyrillic lookalikes
      at the intensity the five real prose campaigns use, and move the link to
      `.eu` — a TLD outside the model's vocabulary entirely, so nothing is
      being probed for, and a campaign in this very corpus already uses it.
      Recall **96.7% → 86.2%**, 272 campaigns broken, p=4e-80. Each half alone
      costs 3.9 and 1.6 points, so almost all of it is the interaction, and
      both halves keep the link resolving. Probing for a TLD rather than
      taking a neutral one brackets that widely — `.top` leaves 91.2%, `.ru`
      leaves 12.7% — so the neutral middle is the number to quote. Three
      further findings. (1) **What carries the robustness is the training
      data, not the architecture.** On the same 814 held-out items under the
      prose-plus-`.ru` composite, retraining is worth **+58.4 points** (25.3%
      → 83.7%) and the structural URL features a further **+6.6** (→ 90.3%,
      p=8e-09) — so, given modern training data, the features add 6.6. An
      earlier draft credited the whole gap to `urlfeat`; arm C is a bag of
      words with no structural feature and holds 83.7%. Both figures are
      conditional on the TLD, which the entry below measures: swap to `.co`
      instead and retraining is worth 3.8 points, not 58.4, while the URL
      features turn **negative**. (2) `confusable_word` catches 100%
      of the 28 ASCII capital-I campaigns (circularly — the selector is a
      subset of the detector) and **0% of the 9 `BENDlGO` campaigns**, 0% of
      any cross-script shape. That blind spot does more than fail to detect:
      campaign 417 names Bendigo *only* as `BENDlGO`, so `brands_claimed`
      returns `[]` and it was **silently excluded from the Australian
      evaluation set**. The AU recall figure is measured on a population an
      attacker can opt out of. The English filter separately discards 12,748
      English phishing messages as "foreign language", including all 8
      examples the corpus has of prose written in lookalikes.
      (3) `StructuralOverride` (arm E, unshipped) can be made
      to **clear** a scam: name a brand, link only to its genuine domain, put
      the payload in a phone number. Arm D scores it 0.834, arm E **0.000** —
      the override creates the miss. That one is a design critique rather than
      a measurement, and the report says so: the corpus contains **0**
      callback-only messages, so nothing here establishes how common the shape
      is. An earlier draft claimed 12, which turned out to be one DHL campaign
      whose link a hardcoded TLD list had missed. (4) Attackers' `route:N` junk tag
      *raises* arm C's recall: it appears in 0 of the 11,154 benign messages
      across both ham corpora, so the tokeniser learnt it as a scam marker.
      Whitespace padding does nothing at all. Six Unicode shapes added to the
      Swift parity fixture; `Analyzer.swift` matches sklearn on all of them
- [ ] Paraphrase robustness, which this harness leaves out: the only
      paraphrase evidence available is Mendeley's thesaurus augmentation,
      which is how that dataset was built rather than how attackers behave
- [x] **Transformer fine-tune, compared on the same split and the same
      operators — it is better at the parts that already worked and *not
      reliably* better at the two that decide what ships**
      (`reports/transformer.md`). MiniLM-L6 fine-tuned on arm F's exact
      training split, asserted rather than assumed: the script refits arm F and
      aborts unless it reproduces its published row to three decimals.
      Hypotheses and configuration were committed in `a167317`, before any
      number existed. **It wins where it does not matter** — corpus holdout F1
      0.968–0.982 against 0.942, NC State recall 98.3–98.6% against 97.5% — and
      the corpus gain is not memorisation, since 0 of 1,861 holdout rows sit
      above 0.8 char-n-gram cosine to training. **It does not fix the
      Australian false positives**, the one axis English pretraining could
      plausibly have moved: 34.5–39.7% against arm F's 34.5%, two seeds worse,
      two tied, none better. So `au_precision.md`'s provenance diagnosis
      survives a 22.7M-parameter attempt to refute it. Held-out AU phishing
      hits 100% on two seeds and that is **not** the headline — arm F already
      catches 182/184, so the most anything can gain is 2 campaigns at p = 0.5,
      exactly as the pre-registered hypothesis said. Cost: **45.2 MB against
      2.07 MB**, 22×, in an extension process whose memory headroom is
      unmeasured.
- [x] **A fourth seed withdrew two of that report's published conclusions.**
      Seed 45 was added after the first three were scored — post hoc, and
      labelled so — to test whether one bad hybrid seed was an outlier. It
      answered a different question. **(1) The claim that the transformer is
      less robust than arm F under the attack arm F exists for is withdrawn.**
      Across four seeds the `.co` composite spans 86.2–95.5% against arm F's
      90.0%: one seed significantly *worse* (p = 0.005), two indistinguishable,
      and seed 45 significantly **better** (p = 2.15e-06). H3's branch — beat arm C
      *and* lose to arm F — fails on both readings of the test. On point
      estimates, which is how the hypothesis is written and how the three-seed
      report read it, 3 of 4 seeds fit and seed 45 is the one that breaks it.
      On the paired tests, 0 of 4 fit, and that was already true of the first
      three (seed 42 is not significantly better than arm C, p = 0.634; seeds
      43 and 44 are not significantly worse than arm F, p = 0.395 / 0.246), so
      on that reading it was never established and seed 45 only made it
      visible. The seed spread on that axis is 9.2 points against the
      4.5-point arm-F-to-arm-C gap it was being used to explain — **the noise
      is wider than the effect**, and three seeds hid it because all three
      happened to land between the two linear arms. The structural reading is still what
      `reports/adversarial.md` supports on its own evidence; this experiment
      simply does not establish it. **(2) The claim that one seed cleared
      hypothesis 1's pre-stated bar is withdrawn** — it clears on neither
      comparator (0 of 4 against arm F, which the hypothesis names; 0 of 4
      against arm C, best p = 0.0386 against a 0.03125 bar), and it was wrong
      before seed 45 existed. Arm F still ships: one deterministic fit, inside
      both transformer bands, at 1/22 the size — and picking a seed for its
      `.co` score would be selecting on a held-out set, which this project's
      rules forbid
- [x] **The hybrid — the transformer given arm F's own 12 features,
      concatenated raw and read by the same linear head — does not steady it
      either.** Under the `.co` composite it spans 83.5–93.4% against arm F's
      90.0%, two seeds above and two below, one significantly worse
      (p = 5.9e-06) and one significantly better (p = 0.0067). Same-seed
      against the text-only transformer, the identical information fused
      identically is significantly **better** on two seeds (p = 7e-05, 0.001)
      and significantly **worse** on two (p = 2e-11, 0.0015). Australian false
      positives span 31.0–37.9% against arm F's 34.5% — seed 45's 31.0% is the
      lowest of any arm in that report, though arms B and E reach 6.9% and
      22.4% in `retrain.md` at costs that removed them from contention, and
      the pre-registered rule still
      declares it uninterpretable, the gap being 3.4 points against a 5.2-point
      floor that four seeds leave unchanged. The benign-false-positive lead
      reported at three seeds (0.9–1.6% against 2.0%) **did not replicate**:
      seed 45 reverses the sign. Two mechanisms proposed, both dead — that the
      transformer memorises through its text pathway so nothing forces it to
      use the features is **refuted** (arm F also fits its own training set at
      99.86%, and zeroing its 12 URL weights only drops that to 98.96%), and
      the replacement, that the hybrid's head reads the features beside a
      moving embedding, is **undercut** by the text-only model swinging just as
      far with no features at all. What moves under reseeding is unexplained
- [x] Linear model exported to JSON + exact Swift reimplementation (parity 4.44e-16)
- [x] `ILMessageFilterExtension` handler written and typechecked against the iOS 27.2 SDK
- [x] Xcode app + extension targets, signed with a free Personal Team and running on a physical iPhone (iOS 27.2.1)
- [x] Filter registration confirmed on device (Settings → Messages →
      Unknown & Spam lists the app)
- [x] On-device parity check — the toll probe reads 0.503 and the benign
      probe 0.449 on the iPhone, both exactly matching the host scorer
- [ ] Real-SMS test — viable via a friend, but only from a sender not in
      Contacts *and* arriving as SMS, never iMessage (see `ios/README.md`)
- [ ] Extension-process latency and memory headroom — the app target is
      measured (44 ms load, 7 ms first linked score, 2026-12-14), but the
      extension gets its own short-lived process with a tighter limit, and
      reading its log needs a real SMS from an unknown sender

## Be ready to explain

Four things in this repo will draw questions in an interview. Rerun the scripts
and read the reports before you need to answer:

1. **Why group on paraphrase families rather than do a random split?** Because
   51.8% of test rows had a near-duplicate in train. Random splitting measured
   memorisation.
2. **Why 0.70 as the similarity threshold?** Chosen by reading pairs on either
   side: at 0.70 every sampled pair is the same message, at 0.60 unrelated
   short texts start merging.
3. **Why delete spans instead of substituting `<URL>`/`<NUM>`?** Because TF-IDF
   tokenises the placeholder to `url`/`num`, so substitution hands the model
   back the shortcut as a clean boolean — the "ablated" models scored *higher*.
4. **How do you know the Swift model matches the Python one?** Not by
   eyeballing it — `swift test` scores all 9,130 corpus rows through both and
   asserts max |Δp| < 1e-9. It reads 4.44e-16, the same on every run.
5. **Your precision is 1.000 — so it never false-alarms?** No, and this is the
   most important thing in the repo. That number is an artifact of the corpora.
   On 6,266 real messages from a live phone the same model flags 78%, including
   49 of 58 hand-checked Australian bank, government and delivery texts. Corpus
   ham is person-to-person chat, so the model learned "not chat" = "fraud".
6. **So fix it by training on the real benign messages?** Tried it, and it
   fails in the opposite direction. False positives drop from 65% to 0.7% —
   and the model then misses all six modern Australian scam probes and catches
   only 5.6% of real modern phishing. It learned that bulk SMS is legitimate,
   not how to tell legitimate bulk from fraudulent bulk.
7. **What finally worked, and why is it still not enough?** Adding a real
   modern malicious corpus (MIT-licensed, IEEE S&P 2024) alongside the real
   benign one: recall on modern phishing 5.6% → **97.0%**, false positives
   1.8%, corpus F1 restored to 0.953. But it still junks **48.3%** of the
   hand-verified Australian messages, and the errors are all courier and
   account notices — the flows the phishing impersonates. A real delivery
   notice and a fake one share almost every word. The remaining signal is
   the sender and the domain, not the text.
8. **You added URL features — did that fix it?** Partly: Australian false
   positives went 48.3% → 34.5%. The interesting part is why it didn't fix
   more. In 7 of the 20 remaining failures `brand_verified` is set — the
   model can see the link really is registered to the brand the message
   names, and flags it regardless. One binary feature loses to ~23,000
   TF-IDF dimensions in a feature union. More features won't help; the
   structure has to be able to overrule the text, not vote against it.
9. **How did you catch the override being unsafe?** By measuring it against
   3,329 real phishing campaigns before wiring it in. One got cleared:
   `anz.com.au.verify42.ga` — registered domain `verify42.ga`, brand as a
   subdomain prefix. (That hostname is invented. The campaign it models is in
   the held-out Australian set; its real host was quoted verbatim throughout
   the parser and its tests until a corpus-wide sweep found it, which is
   exactly the leak the frozen manifest exists to prevent.) Our `URL_RE` stopped at the first recognised bare TLD,
   so the host read as `anz.com.au` and verification passed. The fix re-reads
   the host from source and trims trailing labels until the public suffix
   list recognises one. Wrongly cleared phishing: 1 → 0 *on this corpus* —
   which is a bug count, not a safety guarantee. `reports/adversarial.md`
   section 4 builds a message that strict verification still clears, by
   putting the call-to-action in a phone number no feature reads.
10. **Why did widening the brand allowlist achieve nothing?** Because the
    limit was never allowlist size. The legitimate messages still flagged
    send their links via marketing shorteners, a real-estate application
    portal and a recruiting SaaS tenant — the brand's own domain never
    appears, so brand-domain verification has nothing to verify. A shortener
    used by a supplement retailer and one used by a phishing campaign are
    the same object. (Also worth saying: the allowlist was enumerated by
    sector, not by reading which test messages failed, so the result is a
    real negative rather than a tuning artifact.)
11. **Any bugs that only showed up at scale?** Two, both in URL parsing.
    `URL_RE` truncated `anz.com.au.verify42.ga` to `anz.com.au`, which let a
    real phishing message pass verification. And brand matching used
    substrings, so adding ING made `ing` match *including*, *signing* and
    *Everything* — inflating apparent detection on real phishing from a true
    9.0% to a spurious 75.8%. A short entry in an allowlist is a trap.
12. **The sender ID gets 89% on its own — why not ship it?** Two reasons, and
    the first one I got wrong before a review caught it. I reported the rule
    as costing *zero* false positives across 6,266 real messages. It cannot
    cost anything on that corpus: the rule only fires on long-number senders,
    and the extraction script filters those out — that filter is how personal
    contacts are kept out of a corpus built from my own phone. A test set
    with no instance of the trigger cannot produce a false positive, so the
    honest claim is unmeasurable, not zero. And the real cost isn't zero,
    because alphanumeric IDs are one-way and can't receive replies, so every
    business running *reply Y to confirm* sends from a number. Second, the
    89% itself is confounded: partly mechanical from that same filter, and
    otherwise measuring Australia-versus-America, since US carriers can't use
    alphanumeric IDs at all. What's left is a rule from regulation rather than
    from data — under the ACMA Sender ID Register, "brand in the body, raw
    number as sender" claims an unregistered identity — and it reaches only
    16.3% of Australian-targeted campaigns, because 64.7% of them impersonated
    a brand *from an alphanumeric ID*. So the sender may only raise suspicion,
    never clear a message.
13. **Do you have any real Australian attack data?** Yes, and I had it
    without knowing. The NC State corpus is US-collected, but 184 of its
    campaigns impersonate Australian institutions — CommBank, ANZ, Bendigo,
    myGov, ATO. They were in my training set, measuring nothing. Pulling them
    out gave the project its first honest Australian recall figure: the model
    on the phone catches **92.4%** of Australian attacks it has never seen,
    and the retrained arm C gets 96.7%. Three things made it a real test
    rather than a flattering one. A campaign counts as Australian if *any*
    member names a brand, because in some only a few do and flagging just the
    representative would have left near-duplicate siblings in training. They
    were removed *after* the split, so the rest of the holdout stayed
    comparable. And the manifest is *verified*, not rewritten, so editing the
    brand list aborts the run instead of quietly changing what I test on. Two
    bugs got caught in review, both worth knowing: I was scoring arm A and
    calling it "the shipped model" when the two differ by 4 points, and my
    "Australian" brand list included DoorDash. The honest limit: membership is
    decided by the same brand list that drives the URL features, so it
    measures brand impersonation and says nothing about "Hi Mum" scams or
    generic toll texts.
14. **How robust is it to someone trying to evade it?** Not very, and the
    number took four attempts to measure honestly. Within the 2,593 campaigns
    that host on `.com`, two moves — rewrite the prose in Cyrillic lookalikes
    at the intensity the corpus's five real prose campaigns use, and move the
    link to `.eu` — take recall from **96.7% to 86.2%**, 272 campaigns
    broken, p=4e-80. `.eu` matters: it is outside the model's vocabulary
    altogether, so nothing is being probed for, and a UPS campaign in the
    corpus already hosts there. Each half alone costs 3.9 and 1.6 points, so
    nearly all of it is the interaction, and both keep the link resolving. The
    cause is vocabulary, and the paired `.eu`-alone row is what shows it:
    removing just that one token costs 3.9 points, because `com` is the only
    feature in the model's top twenty by coefficient×idf that fires on more
    than 3% of modern campaigns — the rest are UCI-era SMS-spam words like
    `txt`, `150p` and `ringtone`.
    Given modern training data, retraining is worth **+58.4 points** under the
    harshest composite and the structural URL features a further **+6.6**. The
    floor is p = 0.1837, the intercept, when no token is known. Four mistakes
    got corrected on the way, and they are the actual content. I counted per
    message, so one crypto operation disguising `USDT` — 99.5% of the corpus's
    Cyrillic — set the "observed intensity" for everyone; the genuine article
    is 8 messages in 5 campaigns substituting a median 50% of their words. My
    first operator homoglyphed the URL too, which no attacker can do since the
    link must resolve. I credited arm D's whole advantage to the URL features
    without putting arm C in the same table. And I headlined a 25-point gap
    between `.com` and non-`.com` campaigns as the cost of the missing
    feature, when removing that feature *within* one stratum moves it a
    quarter as far — the gap is mostly Italian Binance, French Netflix and
    property spam, which is what those campaigns are, not what they lack.
15. **Why quote 0.829 and not 0.956?** They answer different questions:
   in-distribution versus transfer to messages unlike the training data. The
   second is the one a deployed filter lives or dies by.
