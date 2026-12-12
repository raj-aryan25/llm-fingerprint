# System One Models: A Review

*Jev, its open alternatives, how they work, how to build one, and what goes wrong*

**Compiled:** 2026-12-10. This is a web-research review. The topic dates from September 2026, so everything here comes from pages read during the review, not from prior knowledge.

**Evidence labels used throughout:**
- **[V]**: verified against a primary source, such as vendor docs, a GitHub README or source file, a LICENSE, a Hugging Face card or API, or an arXiv abstract or HTML.
- **[S]**: secondhand, from a third-party article, a search snippet, or another project's description of a project.
- **[I]**: my own inference.

**How sources were read:**
- All pages were read through a fetch tool that returns a model-written summary of the page. Numbers marked [V] were reported by that tool from the primary page. Spot-check any number before you rely on it in a publication.
- Part of the reading was split across three parallel research passes:
  - encoder-style alternatives;
  - LLM-based alternatives;
  - papers and criticism.
- I re-checked the load-bearing items myself: TypeSafe docs and blog, Kev `model.py`, Laya `common.py`, the arXiv abstracts of the key papers, the Archer Hume post, Crivo, NDM, Ettin, GLiNER2, PostHog jeeves, the Gemini and OpenAI decision APIs, and the Name That LLM repos.

**What could not be read:**
- Reddit, X/Twitter, LinkedIn, Forbes, and Kaggle competition pages (Kaggle pages render with JS only).
- Coverage from these is secondhand or missing.

---

## 0. Executive summary

1. **"System One model" is TypeSafe AI's name for a model that takes typed input and returns a typed output distribution.** You send a `state` (text, JSON or images) and named typed questions. The model returns a probability distribution per question over a caller-defined closed set: choice (1–255 options), score (1–10 ordered levels), noul (P(true)) and box (an image bounding box). No text is generated. [V] https://docs.typesafe.ai/api/system-one.md
2. **The name comes from Kahneman's fast/slow framing.** It refers to fast, intuitive System 1 decisions. Slow, deliberate System 2 work is left to LLMs, people, or code. TypeSafe says the name signals an emphasis on fast, focused judgments, not a claim of human-like cognition. [V] https://docs.typesafe.ai/concepts/system-one.md
3. **Jev is closed.** TypeSafe has published no architecture, weights, training data or paper. Training is called "RLCD" (Reinforcement Learning for Calibrated Decisions) and is never specified. [V] https://typesafe.ai/blog/introducing-system-one-models-and-jev
4. **Black-box probing has narrowed down the design.** Probing and independent papers point to a large pretrained transformer, most likely a decoder LLM. It encodes the shared state once, runs isolated per-question branches, reads options jointly, and has a non-generative readout head. It is not a BERT classifier. [V for the probing results, I for the conclusion] (Hume; Denney & DiGiuseppe; Deußer et al.; see §2.9)
5. **The "193.6× faster / 444.6× cheaper" claims are TypeSafe's own.** They come from TypeSafe's workflow evals, scored against TypeSafe's own reference labels. The figures match ratios against the slowest and costliest LLM rows. [V for the figures, I for the derivation]
   - Against LLMs of similar accuracy, the advantage is about 25–32× in speed and 8–76× in cost.
   - Independent papers find about 3–12× speed against mid-tier LLMs. One found no cost advantage over GPT-6 Luna at batch prices (§2.6).
6. **There are dozens of open alternatives, in two families:**
   - **Decoder LLM readouts.** These read the logits of option letters or codes, or use a pointer head over option-end hidden states (Kev, Nimble, SemIf, Rizzo Flow, NanoJev, mpuig/system-one, jeeves, "Releasing the Inner Jev").
   - **Encoder cross-encoders with option markers.** These are typically ModernBERT, mmBERT or Ettin models with one `[MASK]` per option and a scalar scorer (Laya, Von, Crivo, NDM, openJev-verdict, Phocinae, Julia-1).
   - Most expose a Jev-compatible `POST /v1/systemone`.
7. **The accuracy evidence is mixed:**
   - Fine-tuned open LLM readouts of 9B–31B match or beat Jev on community suites (Kev-27B, Jeeves, Gemma-4-31B + LoRA).
   - Jev still leads on knowledge-heavy multiple-choice questions (MMLU-Pro).
   - Small encoders (17M–400M) are far cheaper. They lag zero-shot but are competitive once trained in-domain.
8. **Nobody supports dependent (hierarchical) questions inside one call.** This covers Jev, Gemini Decision 1, the OpenAI Decisions API and every open project checked. The documented patterns all live in client code:
   - Ask speculative questions in parallel and let code pick the branch.
   - Descend a tree with per-node Choice, using beam search with product or geometric-mean path scores.
   - Fall back to the parent class when confidence is low.
   - Add an explicit "none of these" option per node.
   - Push readings forward through a deterministic rubric (NDM paper). See §8.
9. **Calibration is the selling point and the weakest link.** It is good on clean closed-set classification in major languages. It is poor out of distribution, on post-cutoff facts, on chance questions, and under multilingual shift. Every serious open project fits post-hoc temperatures on held-out data. Shipped checkpoints are usually overconfident until refit (§6).
10. **Typed outputs do not, on their own, buy accuracy over a plain label-probability readout.** That is the audit finding (Tang & Zheng). With a few hundred in-domain labels, ordinary fine-tuned classifiers beat zero-shot Jev (Šuppa & Kopčan; Sophos). The "it's a classifier again" critique is largely right about the mechanism. The real novelty is packaging: open-schema zero-shot decisions, shared-state batching, and calibrated probabilities as a product contract.
11. **For LLM authorship attribution (Kaggle Name That LLM, 18 classes), a System One model gives no zero-shot advantage.** The option names carry no stylistic signal. What works there is supervised training on outputs from the same models, larger readers (LoRA LLMs above ModernBERT above DeBERTa), and diverse ensembles. Family-then-model hierarchies have not helped in public experiments (§10).

---

## 1. Scope and what was checked from the original brief

| Brief item | Finding |
|---|---|
| Jev: TypeSafe AI commercial model, unveiled 2026-09-15, first "System One Model" | **Confirmed** [V]. Limited early access began 15 Sep 2026, alongside a $40M seed led by DCVC. https://typesafe.ai/blog/introducing-system-one-models-and-jev, https://en.wikipedia.org/wiki/Jev_(AI_model) |
| Returns typed values with probabilities and confidence, no text | **Confirmed** [V]. Noul returns only a probability with no `confidence` field. Choice and score return `confidence`, computed by a fixed formula from the distribution (§2.4). |
| Architecture, weights, data and recipe not public | **Confirmed** [V]. The blog FAQ lists "Is Jev just a smaller LLM?" and "Where does our training data come from?" with no answers on the page. |
| DataCamp roundup lists Laya, Nimble, Kev, SemIf, Rizzo Flow, Von, NanoJev | **Confirmed** [V]. Author Abid Ali Awan, page metadata 2026-09-23. https://www.datacamp.com/blog/top-open-source-jev-alternatives. Several details in it are wrong or out of date (§3.1). |
| Nimble releases model, training recipe and data pipeline | **Mostly true** [V]. The repo has no root LICENSE (issue #14), and later checkpoints moved to CC-BY-NC-4.0. |
| Kev based on a public reconstruction of Jev | **True** [V]. The reconstruction is Archer Hume's black-box probing essay "Jev's Architecture Unmasked" (17 Sep 2026). |
| mpuig "system-one", MIT, Apple MLX | **True** [V]. https://github.com/mpuig/system-one. It is a small research prototype (3 stars) and distills from a jev-1.13.0 teacher. |
| "Up to ~193× faster" | **The vendor's own figure** [V]: "193.6× faster, 444.6× cheaper" from TypeSafe's workflow evals, and the vendor itself calls it "on the higher end". Independent figures are much lower (§2.6). |

---

## 2. Jev (TypeSafe AI)

### 2.1 Company, timeline, people

**Company and founders** [V] (https://en.wikipedia.org/wiki/Jev_(AI_model), TechCrunch)
- TypeSafe AI, San Francisco, founded 2024.
- Founders: Diogo Almeida (CEO; about four years at OpenAI on RLHF/InstructGPT/ChatGPT/GPT-4), Erik Gafni, Sasha Sheng.

**Funding**
- $40M seed led by DCVC, announced at launch. [V] (The Register; Wikipedia)
- Forbes' headline calls it a "$200 Million Startup", which reads as a valuation. [S]
- A later $870M Series A at a $7.5B valuation led by a16z (https://typesafe.ai/blog/series-ai) was reported by one research pass. I did not re-check it myself. [S]

**Release history** [V] (https://docs.typesafe.ai/models.md, https://docs.typesafe.ai/changelog.md)
- **2026-09-15:** limited early access with `jev-1.13.0`.
- **2026-10-14:** `jev-1.14.0` added:
  - better multilingual support;
  - the `box` primitive;
  - images in state, instructions and criteria (also back-ported to 1.13);
  - an opt-in 262k long context (also on 1.13).
- **Aliases:** `jev-latest` and `jev-preview` both point to 1.14.0, and aliases move without notice.

**Name** [V] (Wikipedia, citing TechCrunch and The Register): it honours W. S. Jevons and the Jevons paradox.

### 2.2 The "System One" framing

Source for this subsection: https://docs.typesafe.ai/concepts/system-one.md and the launch post [V].

**The core idea**
- Kahneman's *Thinking, Fast and Slow*: System 1 is fast and intuitive, System 2 is slow and deliberate.
- System One models "make fast, structured decisions that software can use directly." In TypeSafe's words: "unstructured state in, typed probabilistic decisions out."

**What they explicitly don't do**
- They do not write replies, produce code, or explain their reasoning.

**Software role**
- Code owns the control flow, and the model answers narrow, atomic questions (https://docs.typesafe.ai/concepts/how-to-build-with-system-one.md).
- Hard cases escalate to a person or a reasoning model (System 2) when confidence is low.

**Claim vs. reality**
- The launch post says System 1 "is often seen as error-prone" and argues it can be made reliable through calibration.
- The docs concede that calibration is a population property and "does not guarantee that any single answer is correct".

### 2.3 API surface

Sources: https://docs.typesafe.ai/api/system-one.md and https://api.typesafe.ai/openapi.json [V].

**Endpoint and auth**
- `POST https://api.typesafe.ai/v1/systemone`, authenticated with `Authorization: Bearer`.
- `GET /v1/models` lists aliases. Versioned IDs are accepted even when not listed.
- **SDKs:** Python `typesafe-sdk` (`client.system_one(state=…, questions=…, model=…)`) and JavaScript. [V] (docs SDK pages, DataCamp tutorial)

**Request fields**
- `model` (string).
- `state` (string, object or array). With JSON state, questions can point at paths such as `support.tickets[0].message`.
- `questions` (an object keyed by your names).
- `assets` (optional images, used through placeholders; also sendable as multipart).

**Headers**
- `TypeSafe-Danger-Zone-Images: true` (required for images and box).
- `TypeSafe-Danger-Zone-Long-Context: true` (raises the limits to 262k).

**Question primitives**

| Type | Input | Output |
|---|---|---|
| `choice` | `instructions`, `criteria` = object of 1–255 option names → optional descriptions | `choice` (argmax), `probabilities` (sums to ~1), `confidence` |
| `score` | `instructions`, `criteria` = array of 1–10 ordered level descriptions (index = score) | `score` = probability-weighted mean level (can be fractional), `probabilities`, `legend`, `confidence` |
| `noul` | `instructions`, optional `criteria` {true, false} | `noul` = P(true) in [0,1], no confidence |
| `box` (1.14) | `instructions` (image required) | `box` {top, bottom, left, right} as fractions, `confidence` or null |

**Other details**
- Option descriptions, levels and criteria may themselves be JSON (https://docs.typesafe.ai/primitives/advanced.md).
- There is no limit on the number of questions. The binding limits are context:
  - 64k per request (state plus all questions);
  - 32k per question (state plus one question);
  - both rise to 262k with the long-context header.
- Response: `{model, answers{…}, usage{input_tokens, output_tokens}}`. Input tokens are billable; output tokens are "currently free".
- **Price:** $0.042 per million input tokens ($42 per billion tokens) for both models. [V] https://docs.typesafe.ai/models.md
- **Rate limits:** per organisation, in tokens/s and requests/s. Values appear only in the console; over-limit requests get HTTP 429.
- **Customer data:**
  - Jev is "not fine-tuned or LoRA-adapted with customer data".
  - Customisation happens only through state, instructions, criteria and decomposition.
  - Requests are not used for training. [V] models page
- **Independence:** questions in a request are "evaluated in parallel and in isolation against the same state", so no question can see another's answer. [V] https://docs.typesafe.ai/introduction

### 2.4 Confidence: exact formulas

Source: https://docs.typesafe.ai/confidence.md [V].

**Choice** (n options):

    confidence = (p_max − 1/n) / (1 − 1/n)

This is an affine rescaling of p_max, so for a fixed n it adds no information beyond p_max.

**Score** (n levels, m = the modal level):

    confidence = max(0, 1 − Σ_i p_i·|i − m| / MAD_unif)
    MAD_unif = (1/n) Σ_i |i − (n−1)/2|

This penalises probability mass on distant levels. For example, (0, .5, .5) gives 0.25, while (.5, 0, .5) gives 0.

**Noul:** no confidence field. The docs suggest |2p − 1| if you need one.

**Guidance in the docs:**
- Tune thresholds on your own data and scale them to risk.
- Starting points: noul above 0.7 means yes and below 0.3 means no; route a Choice below 0.67 to a human.
- **The docs make no empirical calibration claim.** They publish no ECE figures or reliability diagrams. [V]

### 2.5 Training (RLCD) and what is and isn't disclosed

**Disclosed** [V] (https://docs.typesafe.ai/introduction/machine-learning-primer.md, launch post, TechCrunch)
- The name RLCD.
- It is contrasted with RLHF (which rewards sycophancy and causes mode collapse) and RLVR.
- It optimises for "epistemically honest probabilities".
- Jev is trained on synthetic data only.
- The model is a "new model architecture, parallel sampler … and training method", and outputs "all probabilities in parallel instead of autoregressively".
- Choice cardinality up to 255. Above that, a "two-stage scoring process" is used.

**Not disclosed** [V by absence]:
- reward or loss;
- base model;
- parameter count;
- data sources;
- public-benchmark results;
- reliability diagrams.

**Community guesses**
- Wikipedia notes RLCD is "suspected" to be supervised learning with miscalibration-penalising terms such as Brier. [S]
- The NDM paper shows that the expected REINFORCE gradient of a Brier-reward policy equals half the negative Brier gradient. So direct proper-scoring-rule training reaches the same optimum as an "RLCD-style" policy gradient without sampling variance. [V] https://arxiv.org/html/2610.25553v1

### 2.6 Performance claims and the vendor evals

**Launch-post claims** [V]
- Latency of 70–500 ms, against 3–329 s for LLMs.
- 40–200× faster.
- "193.6× faster / 444.6× cheaper" (homepage), taken from workflow evals.

**The launch post's own caveats** [V]
- Measured from West Coast laptops.
- "can't prove it isn't subsidized".
- The workflows were written by TypeSafe's own capabilities team.
- The reference labels are the averaged predictions of GPT-6 Astra and Fable 5.1.
- The LLMs ran through TypeSafe's own System One wrapper.
- The 0% type-error rate is guaranteed by schema, "not empirical".

**The evals** (https://evals.typesafe.ai) [V via research pass]
- Four workflows: Security Incidents, Agent Trace Observability, Invoice Processing, Customer Service.
- Accuracy means agreement with the Astra + Fable consensus.

| Model | Accuracy | $/case | s/case |
|---|---|---|---|
| Jev | 67.8% | 0.0004 | 0.4 |
| sol | 74.1% | 0.0836 | 23.3 |
| Opus 5 | 73.1% | 0.1761 | 37.8 |
| terra | 67.9% | 0.0304 | 10.1 |
| Sonnet 5 | 67.8% | 0.1174 | 78.1 |
| luna | 66.8% | 0.0033 | 12.9 |
| DS v4 Pro | 65.5% | 0.0413 | 86.5 |
| DS v4 Flash | 64.4% | 0.0059 | 51.9 |
| Haiku 4.5 | 53.6% | 0.0195 | 12.5 |

**Where 444.6× and 193.6× come from** [I]
- 444.6× ≈ Opus 5's cost / Jev's cost.
- 193.6× ≈ Sonnet 5's or DS v4 Pro's time / Jev's 0.4 s.
- Against the equal-accuracy rows (terra, luna), the gains are about 25–32× in speed and 8–76× in cost.
- Against the best model (sol), Jev is about 6 points less accurate.

**Independent measurements** [V via papers]
- **JevVibe (arXiv 2609.34963):** 6.27× lower median latency and 55.9× lower cost than GPT-5.6-Sol on 50-way CWE classification.
- **Denney & DiGiuseppe (arXiv 2610.06625):** no cost advantage over GPT-6 Luna at batch prices.
- **Red Hat (https://developers.redhat.com/articles/2026/10/02/benchmarking-ai-decision-models-against-traditional-guardrails):** about 350 ms for Jev against 54 ms for a DeBERTa guardrail classifier.
- **Navya AI:** $18.57 per million decisions against $16.30 for a one-token gpt-4.1-nano call. [S]

### 2.7 Vendor-documented failure modes ("model jaggedness")

Source: https://docs.typesafe.ai/model-jaggedness.md [V]. Each is listed with TypeSafe's recommended workaround.

1. **Literal reading.** It answers the question as written, not as meant.
2. **Math and numbers.** Counting, hex/RGB/binary, and score levels are weakly calibrated numerically. *Do it in code.*
3. **Date and time comparison.** *Extract parts with a Choice, then compare in code.*
4. **Indirection.** Double negatives and multi-hop questions degrade answers.
5. **Large or irrelevant state** (context rot).
6. **Adversarial content.** State is "not hostile by default", so injection is possible.
7. **Contradictory instructions vs criteria.**
8. **Option-order bias.** It leans toward the first option. *Reorder and check consistency.*
9. **Generation.** Chaining Choices to generate text is slow and poor.

### 2.8 Vendor patterns relevant to this review

**Dependent decisions** [V] (https://docs.typesafe.ai/concepts/how-to-build-with-system-one.md)
- Ask A plus every question that might matter for B in one request (speculative fan-out).
- Then code reads A and picks which of B's answers to use.
- There is no native dependency mechanism.

**Hierarchical classification cookbook** [V] (https://docs.typesafe.ai/cookbooks/hierarchical_classification.md)
- One Choice per node over its direct children, always asked against the original document.
- Greedy descent vs. beam search (K=3, the K beam questions issued in parallel per level).
- Path score = geometric mean of edge probabilities: "doesn't penalize a deep leaf just for taking more decisions."
- Single-child nodes are not counted as decisions.
- Results: on CPC, Shopify and MeSH, beam found 3/3 expected leaves vs. greedy 2/3. Greedy lost the Shopify case to an early mistake.
- Settings: `BEAM_WIDTH=3`, `EPSILON=1e-9`, `jev-1.14.0`.

**Confidence fallback cookbook** [V] (https://docs.typesafe.ai/cookbooks/classification_using_confidence.md)
- 60 10-K filings, one Choice over 75 SIC major groups.
- If confidence ≥ 0.9, keep the group; otherwise report its division (one of 10).
- Accuracy: always-group 42/60 (70%) → fallback policy 51/60 (85%). Confident subset 26/28.
- The 0.9 cutoff was not tuned or validated, per the page.

**SDE cascade cookbook (System 1 as verifier for a cheap LLM)** [V] (https://docs.typesafe.ai/cookbooks/sde_cascade.md)
- gpt-6-luna answers.
- Jev checks six rule-violation nouls, phrased so that true means broken.
- Escalate to gpt-6.1-sol-high if the schema fails or max P(broken) exceeds the threshold.
- On 1,000 NATURAL PLAN scheduling tasks:
  - luna alone: 92.6% at $0.156 per 1k;
  - sol alone: 98.1% at $1.890 per 1k;
  - cascade at threshold 0.18: 98.1% at $1.307 per 1k with 53.6% escalated;
  - cascade at threshold 0.58: 94.9% at $0.261 per 1k.
- Jev's checks cost about $0.04 per 1k.
- 72 of luna's 74 errors passed the schema check.

**Other patterns** (https://docs.typesafe.ai/patterns.md): fan-out, noul-screen, companion-noul ("none fits" check), confidence routing, probability routing, composite scoring. [V index]

### 2.9 Black-box reverse engineering ("public reconstruction")

**Archer Hume, "Jev's Architecture Unmasked"** (17 Sep 2026, about 10k API calls on jev-1.13.0) [V] https://archerhume.com/posts/jevs-architecture-unmasked

*Evidence for a shared state with isolated branches:*
- Input tokens add up as one shared prefix plus per-question suffixes.
- Latency is nearly flat up to about 100 questions (86.5 → 610 ms for 1 → 1,500 questions).
- Latency grows mainly with state length (57.5 → 218 ms for 360 → 29,835 tokens).
- A secret placed in a sibling question is invisible (p = 0.00); placed in the state, it is visible (about 0.90).

*Evidence that options are read jointly (listwise):*
- Position effects in a reference-card test.
- Adding an irrelevant option shifts the log-odds of the existing options (+0.38 → +0.11).
- This rules out independent per-option logits.

*Other findings:*
- **Readout:** a final-position slot head or a pointer-style scorer over option-final hidden states. The test was inconclusive, with a 200-option test slightly favouring the pointer.
- **Tokenizer:** matches none of 192 public tokenizers. The closest was Qwen (348/415 probes); the vocabulary resembles o200k but splits digits differently. This rules out an *unchanged* public tokenizer, not a public base model.
- **`output_tokens`:** a billing artefact, not evidence of generation.
- **MoE:** explicitly speculative.
- **Calibration:** MMLU ECE 0.031 over 1,200 items, but 990 of them fell in the 0.9–1.0 bin. Some mid bins were off (0.5–0.6 predicted 52.8% vs. 39.3% observed). Modular exponentiation was badly underconfident.

*Author's caveats:* one account, one region, small samples, "quite speculative".

**Kev's README** says it is "based on the architecture described in Jev's Architecture Unmasked". [V] https://github.com/jaredpalmer/kev

**Output forensics from papers** [V via research pass]
- Probabilities sit on a 0.01 grid. Choice can return exact 0, while noul stays within [0.01, 0.99].
- Repeated calls usually give the same decision (96–100%), but identical probability vectors only 19–87% of the time.
- `output_tokens` is fixed per schema (38–97).
- Answers depend on JSON key order (arXiv 2610.11436).
- Its knowledge reaches 2024 events but misses sampled 2025–26 events (arXiv 2610.04985, 2611.26716).
- Denney & DiGiuseppe conclude its outputs are indistinguishable from an LLM behind a constrained output head. [V for the abstract; the forensic details come from the paper HTML via the research pass]

**Other claims**
- **Modaic**, "Jev is probably Qwen3.5-35B-A3B" (https://modaic.dev/blog/latency-doesnt-lie; HN id 50648823). Modaic is a competitor and the claim was disputed on HN. [S]
- **Sebastian Raschka** guesses a ModernBERT-like encoder with the data as the secret sauce (https://sebastianraschka.com/blog/2026/jev-classification-generalization.html). [S]
- On the launch HN thread, an account apparently belonging to the CEO accepted the label "Large Classification Model" as "very accurate!" and called the architecture "close to the chest". [S] https://news.ycombinator.com/item?id=49717558

**My read** [I]
- Several signals point to a large pretrained decoder LLM, post-trained with a constrained decision readout over a serialised prompt using shared-prefix KV:
  - world knowledge with a late-2024 cutoff;
  - a 64k–262k context;
  - joint option reading;
  - sensitivity to serialisation and key order;
  - open LLM logit readouts that match its accuracy and calibration.
- These fit that picture better than a BERT cross-encoder.

### 2.10 Independent evaluations (selected)

There are about 323 arXiv hits for "Jev" as of December 2026. Most are applications. [V] https://arxiv.org/search/?query=Jev&searchtype=all

| Paper | What | Key results |
|---|---|---|
| Deußer et al., arXiv 2609.37647 | 37 datasets, jev-1.13.0, 346k requests for <$10; baselines Qwen3.8-27B and Gemma-4-E4B (exact option probabilities) | Beats Qwen on 27/37 (none of Qwen's leads significant) and Gemma on 37/37. Choice probabilities "well calibrated" (pooled ECE 0.028 vs. Qwen 0.063, but the dataset-mean ECE ties Qwen at 0.074 vs. 0.075). Calibration breaks on agent tasks (ALFWorld 35% success). [V abstract; ECE numbers S via research pass] |
| Tang & Zheng, arXiv 2609.32160 | Audit of 28 early papers | "the typed readout itself has not shown an independent accuracy advantage" over label-probability readouts. Gains are mainly latency and cost. 14-item evaluation checklist. [V abstract] |
| Denney & DiGiuseppe, arXiv 2610.06625 | 7 political-science replications vs. GPT-6 Luna and Qwen3.8-27B | Comparable accuracy. No cost advantage at Luna batch prices. Better calibrated than Luna's token probabilities, but not consistently better than Qwen's. [V abstract] |
| Do Rosario & Atef, arXiv 2610.20634 | RAG claim verification (495 items) vs. a frontier LLM | Accuracy statistically tied at about 187× lower cost. Jev admits 23.2% of unsupported claims vs. 14.1%. **A confidence-gated cascade did no better than random escalation at the same rate.** [V abstract] |
| JevVibe, arXiv 2609.34963 | 50-way CWE classification | Top-1 0.458 vs. GPT-5.6-Sol 0.495. Top-5 0.836 vs. 0.814. Macro-F1 0.269 vs. 0.360. [V] |
| DICE, arXiv 2610.14404 | Attacks on the adapters around Jev | Changes to state, question polarity or stale answers subvert pipelines (6/6, 11/12, 12/12). A polarity check defends. [V] |
| Jev-as-a-Judge (PT-BR IR), arXiv 2610.23346 | Relevance labelling and reranking | Quadratic κ 0.52–0.82; BM25 + Jev nDCG@10 0.333 → 0.633 on Quati. [V] |
| Šuppa & Kopčan, arXiv 2611.20191 | Jev dropped into 24 ACL papers | Wins only 4/38 against label-trained methods, and 0/5 when more than 300 labels exist. A LoRA Qwen-27B closes 97% of the gap with 500 labels. [S via research pass] |
| JEVal, arXiv 2610.03935 | 11k items | Jev 78.4% vs. an open SII-Decision-27B at 79.2% (ECE 0.015). Long-context accuracy drops from 93.5% (4–8k tokens) to 74.5% (about 20k). [S] |
| System1-Arena, arXiv 2610.21244 | 92k questions, 30 models | Jev 72.6% (8th), Brier 0.349, p50 321 ms. [S] |
| TypedBench, arXiv 2610.11392 | | Under-confident (refit T = 0.66). Accuracy swings of 24 points with wording. Its confidence ranks its own errors well (best AURC). [S] |
| Red Hat (blog) | Guardrails | Prompt injection: 86.35% vs. DeBERTa 89.01%. [S] |
| Sophos (blog) | Banking77 | Jev 83% vs. bge-small + logistic regression 93%. [S] https://www.sophos.com/en-us/blog/jevs-paradox-hidden-cost-of-cheap-ai-decisions |

### 2.11 Comparable commercial APIs (all independent-question designs)

**Google, Gemini Decision 1** (`gemini-decision-1`), announced 2026-11-11 [V] https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/
- Question types noul, choice (2–255) and score.
- Up to 1,000 questions and 256K tokens per request.
- Text, image, audio, video and PDF inputs.
- 150–250 ms end to end.
- $0.10 per million input tokens; output free.
- Claims the "lowest calibration error" on its own suite. Questions are independent.

**OpenAI, Decisions API**, GA [V] https://developers.openai.com/api/docs/guides/decisions
- `POST /v1/decisions` with `gpt-6-luna` only.
- Question types predicate, choice and score (2–10 levels); 1–400 questions per request.
- $0.10 per million input tokens.
- No calibration claims.
- "For decisions that depend on an earlier answer, send separate requests."

**Others:** Perplexity Decider, Cloudflare Clef-Flash, Liquid AI d1, Microsoft Decision-1 and others appear in community catalogs (ollaya README; awesome-jev). [S]

---

## 3. Open-source alternatives

### 3.1 Corrections to the DataCamp roundup

| Project | DataCamp says | Reality (primary sources) |
|---|---|---|
| Laya | ModernBERT-large + mmBERT, 322–421M, `pip install laya` | Correct. Apache-2.0. It now also has a second "Vega" lane that uses frozen Qwen3.5 decoder readers. [V] |
| Nimble | Qwen3.5-9B rank-16 LoRA, `bespokelabs/Bespoke-Nimble-9B` | Correct for v1. Later versions: v3 is LoRA r64 and v4/v4.1-max is a full 27B model on Qwen3.8-27B, both **CC-BY-NC-4.0**. The repo has **no root LICENSE** (issue #14). [V] |
| Kev | Qwen3.5 0.8B/4B/9B | Also comes in **kev-27b** (full fine-tune of Qwen3.8-27B). The small models use `-Base` checkpoints. `pip install kev` installs an unrelated package. [V] |
| SemIf | Two URLs | They are one repo: `TheoLeeCJ/SemIf` redirects (301) to `SemIf-OpenJev`. Dormant since 2026-09-23. [V] |
| Rizzo Flow | Spark-X2.5 | Correct, and the base is **not Qwen** (`XHToken/Spark-X2.5-4B`/`-1.7B`). Maximum of 26 options. [V] |
| Von | `wfzyx/von-1.0` | That ID redirects to `wfzyx/von`. **The repo was archived on 2026-10-19**, and the README now recommends `LiquidAI/d1-omni-600M`. [V] |
| NanoJev | General decision model | The released checkpoint is trained **only on 4 game tasks**. It is a decoder (Qwen3-0.6B), serves `/api/evaluate` rather than `/v1/systemone`, has no ordinal model for score, and its HF card has no license. [V] |

### 3.2 Master comparison table

"Family": D = decoder LLM readout; E = encoder cross-encoder. Stars are from the GitHub API on 2026-12-10.

| Project | Repo / HF | License | Params / backbone | Family and readout | Loss | Calibration | Jev-compatible API | Maturity |
|---|---|---|---|---|---|---|---|---|
| **Laya** | github.com/NandhaKishorM/laya; `convaiinnovations/laya` (421M), `-multilingual` (322M), `-typed-decisions` | Apache-2.0 | `answerdotai/ModernBERT-large`, `jhu-clsp/mmBERT-base`, plus a ~25M head | E: `[MASK]` per option; 2-layer transformer head; type embedding; MLP scorer; softmax | "rlcd" = REINFORCE with group advantage on a proper-score reward (log + spherical + RPS) + soft CE; soft-CE alone scored *better* (0.790 vs. 0.7715) | Temperature per (type × option-count bucket) via LBFGS; conformal sets; shipped checkpoints overconfident (mean ECE 0.466 → 0.081 after refit) | Yes, `/v1/systemone` | ★36k, about 3.2k commits, very active |
| **Nimble** | github.com/bespokelabsai/nimble; `bespokelabs/Bespoke-Nimble-9B` (+v2, v3, `Nimble-v4-max`) | No repo LICENSE; weights Apache-2.0 (v1/v2), CC-BY-NC-4.0 (v3/v4) | `Qwen/Qwen3.5-9B` (chat) LoRA r16; v4 = 27B | D: single-token option codes (A–Z, then 2-letter codes); softmax over candidate logits | Hard-label CE over candidate logits | v1 T = 2.179 (ECE 0.128 → 0.066); latest T = 1.0, unfitted | Hosted `/v1/systemone` via `openjev-sglang` | ★2.3k; "built in one day" |
| **Kev** | github.com/jaredpalmer/kev; `jaredpalmer/kev-{0.8b,4b,9b,27b}` | Apache-2.0 | Qwen3.5-{0.8B,4B,9B}-Base + LoRA r16; 27B full FT | D: no LM head. **PointerHead**: q(h_`<decide>`)·k(h_`</opt>`)/√256; block-causal question isolation | CE (options for soft CE, Brier, focal, RPS, perm-KL) | One temperature per checkpoint (2.19–2.41; 27B 1.32) | Yes, full, incl. `/permute`, `/separate` | ★10.6k, 364 commits, active |
| **SemIf** | github.com/TheoLeeCJ/SemIf-OpenJev | MIT | Training-free; default `Qwen/Qwen3.5-4B` | D: letter logits A–P; shared-prefix mode | none | Optional per-workload temperature | No | ★5k, dormant |
| **Rizzo Flow** | github.com/Rizzo-AI-Academy/rizzo-flow; `rizzoaiacademy/rizzo-flow` (4B), `-1.7b` | Apache-2.0 | Spark-X2.5 + LoRA r16, merged to GGUF | D: letter logits via llama.cpp; KV sharing | Soft CE to target distributions | `rizzo calibrate` per-primitive temperature | Yes, `:8017/v1/systemone` | ★980, quiet since 2026-09-25 |
| **Von** | github.com/wfzyx/von (archived); `wfzyx/von` | Apache-2.0 | ModernBERT-large → `tasksource/ModernBERT-large-nli` → Von (395M) | E: `[MASK]` markers, MLP scorer, independent-option masks | Listwise CE + 0.5·Brier ("RLCD" in name only, no RL) | Input-conditioned temperature fitted in-sample on 231 items (warned not to transfer) | Yes | Archived |
| **NanoJev** | github.com/TianyuCodings/NanoJev; `C-Tianyu/NanoJev@unified-games-v1`; `C-Tianyu/NanoJev-Data` | MIT code; weights unlabelled | `Qwen/Qwen3-0.6B` | D: per-candidate sequence, last-token pool, scalar head + set-attention head | CE / soft CE to Jev teacher probabilities | None | No (`/api/evaluate`) | ★2.6k; games only |
| **mpuig/system-one** | github.com/mpuig/system-one; `mpuig/system-one-qwen3-0.6b`, `-minicpm5-2b-q8` | MIT | Qwen3-0.6B / MiniCPM5-2B-Base LoRA r16 (MLX) | D: letter logits A–Z | Soft CE + optional RPS | Per-primitive temperatures; `POST /v1/calibrations` | Yes (shape only) | 3 stars; prototype |
| **Crivo** | github.com/tardellirs/crivo-decision-encoders; `tardellirs/crivo-{17m,32m,68m,150m,400m,1b}`; arXiv 2610.30970 | Code Apache-2.0; **weights CC BY-NC 4.0** | Ettin encoder / reranker families | E: joint `[OPT]` markers; per-option ablation | CE + 0.5·Brier + distillation from Crivo-400M | None fitted; overconfident in every bin (ECE 0.076 at 17M → 0.158 at 1B) | Own API | Research |
| **NDM (Softplan)** | arXiv 2610.25553 | n/a | mmBERT-base (about 110M trained body + 197M frozen embeddings + 6.4M new) | E: prefix-tree serialisation, **block attention mask + logical positions** (order-invariant, question-isolated), set head, adequacy logit | Log-loss + Brier, RPS for score, curriculum | Per-primitive temperature (+ bias for noul); abstention prior shift | n/a | Paper |
| **PostHog/jeeves** | github.com/PostHog/jeeves | MIT | Qwen3.5-9B LoRA r16 + Kev-style pointer head | D + reasoning: thinks only when confidence < 0.9 | SFT 1 epoch | Separate temperatures, direct 1.52 / post-reasoning 5.42 | `systemone` | ★476 |
| **openJev-verdict-2.0** | github.com/Heman10x-NGU/openJev-verdict-2.0; `heman10x/openJev-verdict-2.0` | Apache-2.0 | `answerdotai/ModernBERT-base` (150M) | E: `[MASK]` markers + out-of-fold confidence head | CE + permutation-KL | Separate confidence head | Yes | Small |
| **Phocinae-Largha-150M** | github.com/Phocinae/Phocinae-Largha-150M-v1 | Apache-2.0 | `jhu-clsp/mmBERT-small` (144M) | E: Laya-style | CE + Brier, option-flip augmentation | | Yes | Reports contamination honestly (0.906 headline vs. 0.791 clean) |
| **Julia-1** | `SupersonicLabs/Julia-1` | Apache-2.0 | mmBERT-small (144M) | E | n/a | | No | No pipeline |
| **jeff** (Markewich) | github.com/logan-markewich/jeff | MIT | Zero-shot `knowledgator/gliformer-large-v1` | E: sigmoid scores, T = 3.2 | none | | Yes | ★323 |
| **GLiNER2.5-Decide** | `fastino/GLiNER2.5-Decide` | Apache-2.0 | DeBERTa-v3-large (340M) | E (GLiNER2 schema) | n/a | | No | |
| **Beveridge-Large-C** | `sathiskumarjothi0/Beveridge-Large-C`; arXiv 2611.18655 | Apache-2.0 | ModernBERT-large + 3.5M decision net | E | n/a | Fixed temperatures | `/v1/decide` | |
| **"Releasing the Inner Jev"** | arXiv 2610.17205 (Geuter, Cheng, Alvarez-Melis) | Artifacts released; license unstated | Gemma 4 31B/12B, Qwen3.6-27B, Qwen3.5-4B | D: option-letter logits at last token | Supervised LoRA on DecisionBank (261,561 decisions) | | | Zero-shot Gemma-4-31B 79.6 vs. Jev 80.1; LoRA → 89.0 on OpenDecisions [V abstract] |
| **LLM-as-Jev** | arXiv 2610.02076 (Li, Wagle) | | Qwen3.5-4B, Qwen3-0.6B | D: training-free readout | KL-anchored fine-tuning | | | "Thinking Jev" adds budgeted reasoning [V abstract] |

Sources: per-row repo and HF pages [V] unless marked. Crivo, NDM, Kev `model.py`, Laya `common.py`, jeeves and the arXiv abstracts were re-read directly. Other rows come from the research passes.

The awesome lists catalogue about 144 Jev-like entries (https://github.com/kydlikebtc/awesome-jev, https://github.com/andyrewlee/awesome-system-one). The "Hitchhiker's Guide" survey (arXiv 2610.33775) counts more than 70 reproductions and proposes five families: encoder classifiers, reward models, non-autoregressive decision engines, contrastive decision models, and extraction models. [V abstract]

### 3.3 Project notes (beyond the table)

**Laya** [V]

*Input layout:*
- `[CLS] <type> question: instructions [SEP] [MASK] opt0 [MASK] opt1 … [SEP] state [SEP]`.
- Each option is limited to 48 tokens.
- `head_max_len` is 192 and `max_len` is 512 (English).
- An optional "parallel" layout gives options the same position ids and masks them from each other. It needs transformers 5.

*Head:*
- One head is shared by all primitives.
- A type embedding is added to every token.
- noul = P(option "true"); score = Σ i·p_i.
- An "act" head (CLS + [top1, margin, normalised entropy, k/255]) predicts act vs. escalate.

*Confidence:*
- The quantity calibrated is `answer_confidence = max(p)`.
- The reported `confidence` is `1 − H/log k`, which the docs explicitly say is not Jev's formula.

*Training:* 4 epochs over about 30k questions takes about 4–5 h on 2×T4 (Kaggle).

*Benchmarks:*
- LocalLLaMA/typed-decisions: 0.766 accuracy vs. Jev's published 0.727.
- Base checkpoints are below majority class when zero-shot (0.36).
- Banking77: Jev 0.870 vs. Laya 0.492.

*Known issues:*
- Non-Latin scripts collapse (Khmer: 0.000 accuracy at 0.952 confidence).
- Degrades above about 20 options.
- Multilingual score position bias.
- Issues #1546, #1244 and #1245: a shipped temperature of 0.1006 lies outside the [0.5, 5] clamp.

Sources: https://raw.githubusercontent.com/NandhaKishorM/laya/main/laya/common.py, https://raw.githubusercontent.com/NandhaKishorM/laya/main/laya/train.py, BENCHMARKS.md, docs/finetune.md.

**Nimble** [V] (https://github.com/bespokelabsai/nimble)

*Data curation:* contrastive pairs that differ in one "focus fact" (≤8 words) and flip the label.
- Labels are derived in code and checked by separate LLM calls plus evidence ablation.
- The original set is 2,676 train / 324 eval across 10 domains, generated with "GPT-5.6 Sol".
- The current checkpoint uses 12,026 rows, adding banking77, MultiNLI, BoolQ, AG News, DBpedia and TREC.

*Training:* LoRA r16, lr 5e-5, effective batch 8, 1 epoch, BF16, 2,048-token prompts.

*Results:*
- 90.1% agreement on 324 held-out synthetic items vs. Jev 1.13's 93.2%.
- 74.8% vs. 76.0% macro on 13 human-labelled public subsets.
- 106 ms median on H100.

*Design notes:*
- The MLX `ParallelScorer` pre-fills the shared prefix once and batches field suffixes.
- The CUDA path re-runs the whole prompt per field.
- "Fields cannot depend on each other."

**Kev** [V] (https://github.com/jaredpalmer/kev, `kev/model.py`)

*Format:* `<state> … <q> instr <opt> o1 </opt> … <decide>`.
- Delimiters reuse rare Qwen special tokens (`<|fim_prefix|>`, …), so no new embeddings are needed.
- On attention-only bases, a block-causal mask lets each question see only the state and itself, with positions restarting after the state.
- On hybrid Gated-DeltaNet bases, each question becomes its own row with the state KV replicated. Packed and separate runs agree within 4e-6 (fp32).

*PointerHead:* `z = (k(h_opts) @ q(h_decide)) / sqrt(256)`, then softmax. The temperature is applied only at eval.

*Type mapping:* noul = [no, yes] (2 options); score = the expected index.

*Training data (`decision-v7`):*
- 10k examples from 10 public datasets;
- 896 generated policy items;
- 1,680 items from 60 compositional if/and/or/unless rule structures (`kev/composition.py`).
- Kev-27B: 145,840 records with states up to 32k tokens, on 8×H200.

*Results:*
- Accuracy on new sources (dev/test): Kev-9B 0.820/0.852; Kev-27B 0.851/0.889; Jev (dev) 0.857.
- MMLU-Pro: Kev-27B 0.675 vs. Jev 0.840.
- Speed: 18.1 ms for 6 questions with Kev-4B on H100.

*Issues:* #48, accuracy falls with states longer than the 384-token training states.

**SemIf** [V] (https://github.com/TheoLeeCJ/SemIf-OpenJev)
- The README says it "reproduces the interface pattern, not Jev's model".
- Softmax over the offered options "is not calibrated operational confidence".
- Scores 0.845 vs. Jev's published 0.883 on the same 102 rows.
- On an RTX 3090: 21 decisions in 1.02 s vs. 5.33 s with generated JSON.
- Issue #40 is titled "don't be fooled, this is hot garbage".

**Rizzo Flow** [V] (https://github.com/Rizzo-AI-Academy/rizzo-flow)
- **Training data:** 28,321 questions from three sources:
  - `tasksource/procedural-typed-decisions` (Apache-2.0);
  - `ZefanCai/Open-Jev` (CC0);
  - `Praveenrajus/jev-bench` (license "other").
- **Training run:** 41 minutes on one RTX PRO 6000.
- **typed-decisions test:**

  | Model | Accuracy | Brier |
  |---|---|---|
  | Rizzo Flow 4B | 0.648 | 0.205 |
  | Base model | 0.574 | 0.480 |
  | Jev 1.13 | 0.727 | 0.148 |

- **Missing-evidence accuracy got worse** after fine-tuning: 0.583, down from 0.750 for the base model.

**Von** [V] (https://github.com/wfzyx/von)
- **Training data:** a corpus of about 290k decision items, mostly from templates.
- **Distillation stream:** `prepare_distill_dataset.py` builds a stream "distilled from Jev 1.13". It is optional, and whether the shipped weights used it is not stated.
- **JevBench v1.4:** Von 1.2 scores 27.5 composite vs. Jev 1.13's 63.3.
- **Issue history:**
  - #4/#5: the published weights lacked the head and answered at random.
  - #13: the calibration file was never loaded.

**NanoJev** [V] (https://github.com/TianyuCodings/NanoJev)
- **Data:** games (Maze, Snake, ViZDoom Basic, Predict Position), with labels from RL experts and Jev `native_probs` teacher fields.
- **Training:** 600 steps on 1×A100.
- **ViZDoom Basic:** 128/128 vs. Jev's 56/128.
- **Maze:** 4/10 vs. Jev's 7/10.

**mpuig/system-one** [V] (https://github.com/mpuig/system-one)
- **Data:** scenarios generated with `deepseek-v4p1-flash`, labelled by a pinned jev-1.13.0 teacher.
- **0.6B model:**
  - Dev: 82.0% accuracy, ECE 0.020.
  - In-family test: 77.6%.
  - Out-of-family: 66.5%, ECE 0.076.
- **2B-q8 model:** about 195 ms p50 on an M4 Max.
- **Caution on distilled weights:** the README tells users to check TypeSafe's terms before distributing distilled weights.

**Crivo** [V] (arXiv 2610.30970; https://github.com/tardellirs/crivo-decision-encoders)
- **Key ablation, joint vs. per-option reading (32M, 3 seeds):**
  - Per-option reading beats joint by +5.8 skill points at matched steps, and by +2.8 at roughly matched compute.
  - The advantage appears **only from a reranker initialisation** (`cross-encoder/ettin-reranker-32m-v1`). From raw `jhu-clsp/ettin-encoder-32m` the two readers are indistinguishable.
- **Option-order robustness:**
  - Per-option reading flips 0% under reordering, by construction.
  - Joint readers flip 12–23%.
  - Qwen3-0.6B and Gemma-3-1B-it flip 76% and 67%.
- **Cost:** per-option needs 5–13× more encoder passes. Median latency is at most about 2× higher, but the mean is more than 4× higher.
- **Latency:** Crivo-32M runs at 21.9 ms on 16 CPU threads; the per-option 32M at 41 ms.
- **Accuracy:** on 145 unseen System1-Arena tasks, 17M scores 0.414 and 1B scores 0.496. That equals or beats a 435M DeBERTa-v3-large zero-shot classifier (0.414).
- **Loss ablation:** removing Brier changes skill by +0.002 (null). Removing distillation changes it by −0.003 (small).

**NDM, "Narrow Decision Models"** [V] (https://arxiv.org/html/2610.25553v1)
- **Serialisation:** a prefix tree (state → question → options).
- **Mask and positions:** each block attends to itself and its ancestors. Positions are logical, so sibling options share positions.
- **What the structure gives:** exact option-order invariance, question isolation, state KV caching, and exact "slicing" of large option sets.
- **Heads:**
  - a relative set head (2 layers, width 384, no positions, zero-initialised);
  - a per-option "adequacy" logit;
  - noul = sigmoid([h_Q; h_S]).
- **Losses:**
  - log-loss + Brier (choice);
  - + RPS (score);
  - BCE + Brier (noul).
- **Calibration:** per-primitive temperature, bounded and shrunk toward the synthetic-data temperature.
- **Hierarchical org-chart routing** (§8).
- **Block vs. pair encoding:** at equal tokens, block encoding reaches lower NLL (0.819 vs. 1.024).
- **Real legal data:** 91.2% agreement with a production LLM classifier vs. 90.2% for TF-IDF + logistic regression.
- **Runtime:** 49 minutes on one RTX PRO 6000 for the minimal validation.

### 3.4 Datasets and benchmarks used by the community

| Name | What | License / notes |
|---|---|---|
| `LocalLLaMA/typed-decisions` | 4 workflows × 400 cases (300 train / 100 test), 5 questions each; synthetic | Apache-2.0 [V]. Gold labels are reportedly from a ~4B teacher sampled 3×, with a self-agreement ceiling of about 0.735 [S]. Jev 1.13 is reported at 0.727 / Brier 0.148 [S]. |
| `tasksource/procedural-typed-decisions` | About 396k rows (360k train), procedural, exact rule-derived labels, 18 task configs incl. `taxonomy_routing`, levels 0–4 | Apache-2.0 [V]. Jev 1.13 kappa falls with difficulty (graph_navigation 0.90 → 0.17). |
| `ZefanCai/Open-Jev` | Redistributable decision set | CC0 [S] |
| `Praveenrajus/jev-bench` | JevBench configs | License "other" [S] |
| `C-Tianyu/NanoJev-Data` | 18,760 game decisions | No license tag [V] |
| OpenDecisions / DecisionBank | 2,352-question validation set / 261,561 training decisions (arXiv 2610.17205) | Released; license unstated [V abstract] |
| Decision Index | Community leaderboard; HF Space `multimodalart/jev-decision-index`; https://github.com/apolinario/decision-index | [S] |
| System1-Arena, JevBench, JEVal, TypedBench | Paper benchmarks | See §2.10 |

---

## 4. How System One models work internally

### 4.1 Two architectural families

**A. Decoder-LLM readout.** Used by Kev, Nimble, SemIf, Rizzo Flow, mpuig, NanoJev, jeeves, LLM-as-Jev, Inner Jev, and probably Jev itself [I].

*Serialisation:* the state and one question with labelled options go into a chat or plain prompt.

*Readout variants:*
1. **Letter or code logits.** Softmax over the LM-head logits of single-token option codes ("A", "B", … or 2-letter codes) at the answer position.
   - Every code must be exactly one token in context (Nimble, SemIf, Rizzo, mpuig).
   - Limits: 26 options with letters; up to 255 with Nimble's two-letter single-token codes.
2. **Pointer head (Kev).** Drop the LM head. Project the hidden state at `<decide>` and at each option's closing token, then score each option by dot product.
   - Multi-token options are pooled at their closing token.
   - Any number of options works.
3. **Per-candidate scalar (NanoJev).** One sequence per candidate, last-token pool, scalar head, optional set-attention across candidates.

*Shared state:*
- Prefill the state once and branch the questions (prefix KV cache / block-causal mask).
- This is why latency is almost flat in the number of questions.
- Hybrid linear-attention bases (Gated DeltaNet) cannot use masks, so they replicate the cached state per row instead.

*Strengths:* world knowledge, long context, zero-shot over arbitrary options, and inherited instruction following.

*Weaknesses:* 0.6B–27B parameters, label-name and option-order sensitivity, and GPU needs.

**B. Encoder cross-encoder with option markers.** Used by Laya, Von, Crivo, NDM, Verdict, Phocinae, Julia-1 and mateolafalce.

*Serialisation:*
- `[CLS] type/question [SEP] [MASK] opt1 [MASK] opt2 … [SEP] state [SEP]`.
- Bidirectional attention lets every option marker see the state and the question.

*Readout:*
- An MLP scorer on each marker's hidden state gives one logit per option, followed by a softmax within the question.
- Optionally, a small set-transformer over the marker vectors (Laya, NDM).

*Variants:*
- **Joint:** all options in one sequence. Cheap, but order-sensitive (12–23% flips at small scale).
- **Per-option:** one (question + option, state) pair per option, scored like a reranker, with a softmax across them. Order-invariant by construction, but 5–13× more passes.
- **Block mask** (NDM; Laya "parallel"): options share logical positions and cannot see each other. Order-invariant at single-pass cost. It needs custom 4D masks, which are supported in transformers 5 for ModernBERT-family models per Laya [V].

*Strengths:* 17M–400M parameters, CPU-viable (Crivo-32M at 22 ms on CPU), cheap fine-tuning.

*Weaknesses:* little world knowledge, weak zero-shot (Laya base 0.36), and ~512–8k context.

### 4.2 Schema and type conditioning

- **The type is conditioned in the input.** It enters as a type token or type embedding (Laya `nn.Embedding(3, d)`), a "Question type:" line (NanoJev), or a role marker (NDM).
- **Most projects reduce every primitive to Choice:**
  - **noul** = a 2-option choice (Kev, Von, Laya; Von adds null-prompt debiasing), or a dedicated sigmoid on [h_Q; h_S] (NDM). NanoJev's `[0, z]` logits are equivalent to sigmoid(z).
  - **score** = a choice over the level texts, read as the expectation Σ i·p_i. Ordinal structure is added only through RPS loss (Laya, NDM, mpuig option, Kev `--ord_w`). No project uses a cumulative-link ordinal head [V by absence].
  - **multi-label** = several independent nouls, one per label (Jev docs; Deußer measured a multi-label noul ECE of 0.168).
  - **structured objects** = decomposition into atomic questions assembled in code. Jev "is not trained to generate text": extract candidates with regex or an LLM, then pick with a Choice.
  - **numbers and dates** = Choice over enumerated parts, then compute in code (Jev docs). Rizzo adds a `numeric` type with anchors.
  - **box** = only Jev 1.14 and a few multimodal projects (Valen) [S].
- **Option descriptions are part of the conditioning.** Label names dominate definitions in both Laya and LLM readouts (arXiv 2610.02586 [S]). NDM replaces 30% of option names with opaque codes during training to force the model to read descriptions [V].

### 4.3 Where probabilities and confidence come from

- **Probabilities** are a softmax over per-option logits restricted to the declared set. That is a head over hidden states, or LM-head logits restricted to the code tokens. This is "constrained decoding of length one". No sampling is involved.
- **Confidence** is not a separate learned quantity, with two exceptions:
  - openJev-verdict trains a separate out-of-fold confidence head;
  - Laya has an act head.
- **Confidence formulas in use:**
  - Jev, Kev, Von, Rizzo, mpuig: (n·p_max − 1)/(n − 1).
  - Laya: 1 − H/log k.

### 4.4 Losses actually used

| Loss | Who | Evidence |
|---|---|---|
| Listwise CE over options (hard labels) | Nimble, Kev, NanoJev (gold), Crivo | Default everywhere |
| Soft CE / KL to teacher distributions | Rizzo, mpuig, NanoJev (teacher), Laya (soft-CE term), Crivo (distillation), "Commit or Abstain" (label-free distillation into Qwen3-8B → "well calibrated") | Crivo ablation: removing distillation costs −0.003 |
| + 0.5·Brier | Von, Crivo, Phocinae, NDM | Crivo ablation: removing Brier gives +0.002 (null) |
| RPS for ordinal levels | Laya, NDM, mpuig, Kev (optional) | No ablation found |
| Permutation-KL / option-shuffle augmentation | Kev (optional), openJev-verdict, Phocinae (option flips), Laya `--shuffle-options` | Targets order bias |
| "RLCD" (REINFORCE with a proper-score reward) | Laya | **Lost to soft-CE** on typed-decisions (0.7715 vs. 0.790) [V]. NDM shows the expected gradient equals the Brier gradient [V]. |
| Explicit "none of the above" / abstention option and none-pairs | Kev (`--p_none_pair 0.25`), NDM, Rizzo (`__insufficient__`) | NDM abstention AUROC: explicit option 0.79 > adequacy 0.76 > parent fallback 0.68 |

### 4.5 Calibration methods

- **Post-hoc temperature scaling is universal.** The scope varies:
  - one global temperature (Kev, Nimble v1);
  - per primitive (mpuig, Rizzo, NDM, Beveridge);
  - per primitive × option-count bucket (Laya: 2 / 3–5 / 6–10 / 11+, fitted by LBFGS on NLL on held-out data, clamped to [0.5, 5]);
  - input-conditioned (Von: temperature from entropy, length and K).
- **Extras:**
  - Laya: conformal sets (α = 0.10), risk-controlled abstention, and a Wilson-bounded "review line".
  - NDM: selective classification / learn-then-test / conformal risk control when real calibration data exists, plus an abstention-prior shift.
- **Known limits:**
  - "A single temperature cannot reorder confidences" (Kev README).
  - Temperatures do not transfer across distributions (Von's warning; Molas's essay).
  - Two-decimal rounding (Jev) makes conformal sets degenerate (arXiv 2611.20191 [S]).

### 4.6 Synthetic data, distillation and teachers

**Teacher-free procedural data with exact labels:**
- `tasksource/procedural-typed-decisions`;
- Von's procedural generator;
- Kev's compositional rule structures;
- NDM: spec → frozen hashed rules → text realisation, with validity guards against shortcuts and leakage.

**LLM-generated, code-labelled data:** Nimble's contrastive focus-fact pairs, checked by separate LLM calls and evidence ablation.

**LLM-teacher soft labels:**
- Laya: teacher unnamed.
- LocalLLaMA typed-decisions: a ~4B teacher sampled 3× [S].
- Crivo: its own 400M model as teacher.

**Jev as teacher:** Von (optional stream), NanoJev, mpuig, Commit-or-Abstain.
- "200 Jev-labelled examples lift a 0.6B NanoJev from 49% to 92% agreement" (arXiv 2610.04985 [S]). This shows how cheaply Jev can be extracted, and creates ToS risk.

**Public classification datasets recast as decisions:** banking77, MNLI, BoolQ, AG News, DBpedia, TREC, SST-5, Yelp, IMDB and others (Kev, Nimble, jeeves with about 453k questions from about 175 sources).

---

## 5. How to build one from scratch (evidence-weighted recipe)

### 5.1 Decide what you actually need

| If… | Then | Evidence |
|---|---|---|
| The label set is **fixed** and you have ≥ a few hundred labels | A plain fine-tuned classifier with a fixed head usually wins. Typed-decision packaging is optional. | Šuppa & Kopčan (label-trained methods beat Jev; 0/5 when >300 labels); Sophos (bge-small + LR 93% vs. Jev 83%) |
| Options change at inference (open schema, zero-shot over new labels or criteria) | A System One reader, with options in the input | The whole ecosystem |
| You need world knowledge or long context | A decoder readout (Qwen/Gemma + LoRA + pointer or letter head), 4B–31B | Kev, Inner Jev, jeeves; encoders lag on MMLU-like tasks |
| You need CPU, <50 ms, <100M parameters | An encoder reader (Ettin / ModernBERT / mmBERT), per-option or block-masked | Crivo, NDM, Laya |

### 5.2 Step-by-step recipe (small encoder reader)

**1. Define primitives.**
- Implement choice as the core. Treat noul as a 2-option choice (or a sigmoid head), and score as a choice plus an expectation plus RPS.
- Keep a fixed serialisation:
  - JSON state;
  - backticked paths;
  - option name plus description;
  - an optional explicit "none of these" option.

**2. Pick a backbone.**
- **≤50M parameters:**
  - `jhu-clsp/ettin-encoder-17m` (MIT; 7 layers, d = 256, 8k context) [V];
  - `jhu-clsp/ettin-encoder-32m` (MIT; 10 layers, d = 384) [V];
  - `cross-encoder/ettin-reranker-32m-v1` (Apache-2.0; about 31.9M; fine-tuned from ettin-encoder-32m; also comes at 17.6M as `ettin-reranker-17m-v1`) [V].
  - Ettin requires `transformers>=4.48` [V].
- **150M–400M:** `answerdotai/ModernBERT-base/large`, `jhu-clsp/mmBERT-small/base` (multilingual).
- **Alternatives:**
  - `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` (NLI zero-shot);
  - GLiNER2 (`pip install gliner2`; `fastino/gliner2.5-small-v1` is 74M on DeBERTa-v3-xsmall, Apache-2.0) [V].

**3. Choose the reader.**
- **Per-option with a reranker init** is best at 32M (Crivo: +5.8 skill, 0% order flips) [V].
- **Block-masked joint** has the best loss per token at about 110M (NDM) [V], but needs custom masks.
- **Plain joint `[MASK]` layout** is the simplest (Laya/Von), but must be trained with option shuffling and optionally a permutation-KL term.

**4. Build the head.**
- Scorer: LayerNorm → Linear → GELU → Linear(d, 1) on the marker, or the reranker head.
- Optional: a set-transformer over options (zero-initialised residual, as in NDM and NanoJev).
- Optional: a separate abstain/adequacy logit.

**5. Get data.**
1. Public classification and NLI sets recast as decisions.
2. Procedural, rule-labelled data (tasksource procedural set, Apache-2.0).
3. LLM-generated contrastive pairs with code-derived labels (Nimble recipe).
4. In-domain labelled data.

Then:
- Deduplicate and audit for contamination (Phocinae lost 11.5 points once cleaned).
- Replace about 30% of option names with opaque codes (NDM).
- Add "none" pairs (Kev uses 25%).

**6. Set the losses.**
- Listwise CE (soft targets when you have teacher distributions), plus RPS for ordinal questions.
- Brier is optional (null in Crivo's ablation).
- Use distillation when you have a stronger teacher (small but real gain).
- Skip "RLCD"-style REINFORCE. It underperformed soft-CE in Laya and is equivalent in expectation to proper scoring (NDM).

**7. Set the optimisation.**
- AdamW, weight decay 0.01.
- Encoder lr 1.5e-5–3e-5; head lr 1e-4–5e-4 (Laya 2.5e-5 / 1e-4; Von 1.5e-5 / 7.5e-5; Crivo head_lr 5e-4).
- Warmup 6–8%, cosine decay, gradient clipping at 1.0, 1–4 epochs.
- Optional stage 0: freeze the backbone and train only the heads (NDM).

**8. Calibrate.**
- Fit temperatures on a calibration split that is disjoint from early stopping. Use per-primitive (and per option-count bucket) temperatures, fitted with LBFGS on NLL.
- Report ECE-15, Brier, NLL and AURC.
- For risk control, add conformal or learn-then-test thresholds.
- Keep full-precision probabilities; don't round.

**9. Evaluate.**
- Split by group (prompt, source or template), never at random.
- Measure:
  - **order-flip rate** under permutation;
  - **label-name swap rate** (yes/no swaps flip half of Jev's answers [S]);
  - irrelevant-option sensitivity;
  - long-context degradation;
  - "none"/abstention behaviour on items with no correct option;
  - adversarial or injected state.
- Compare against:
  - a fixed-head classifier;
  - a TF-IDF + logistic-regression baseline;
  - an LLM letter-logit readout.

**10. Serve.**
- Encode shared state once if the architecture allows (block mask or prefix KV).
- Expose `/v1/systemone`-compatible JSON if you want SDK reuse (Kev, Laya, Von, mpuig all do).
- Pin model versions with their fitted temperatures.

### 5.3 Recommended small test model for a hierarchical two-step decision

This is the design I recommend, assembled from the evidence above [I]. It is sized for CPU or a single modest GPU.

**Backbone (default):** `cross-encoder/ettin-reranker-32m-v1`
- Apache-2.0, about 31.9M parameters, 8k context.
- It is a reranker head on `jhu-clsp/ettin-encoder-32m` (MIT).
- Load it with `sentence_transformers.CrossEncoder`, as the model card shows, or load the encoder with `transformers.AutoModel` and add your own scorer.
- Packages: `pip install "torch>=2.3" "transformers>=4.48" sentence-transformers scikit-learn`. Exact version pins are not verified.
- **CPU-first variant:** `cross-encoder/ettin-reranker-17m-v1` (17.6M; license assumed to match the 32m model, not verified), or `jhu-clsp/ettin-encoder-17m` (MIT) with your own head.

**Reader: per-option scoring**
- Score each option o_j of question k with one pair:
  - `text_a = "[step k] {instruction_k}" + (k == 2 ? " | given: {decision_1} = {a}" : "")`
  - `text_b = "{option_j name}: {option_j description} [SEP] {state}"`
- The logit is z_j. Then P_k(j) = softmax_j(z_j / T_k).
- The order flip rate is 0 by construction.
- Cost is K1 + Σ|children| passes of a 32M model.
- **Fallback for many options:** if a question has more than about 50 options, switch to the joint `[MASK]`-marker layout on `jhu-clsp/ettin-encoder-32m` with option shuffling.

**Conditioning (step 2 on step 1):**
- Step 2's option set is restricted to `children(a) ∪ {NONE}`.
- The outcome a of step 1 is injected as text in the query: a conditional schema.
- **Training:**
  - teacher forcing with the gold parent for positives;
  - plus about 25% "wrong-parent" negatives whose target is NONE. Sample the wrong parents from the step-1 model's own top errors once it exists, i.e. a form of scheduled sampling.
- This stops step 2 from being confidently wrong when step 1 erred (the exposure-bias fix).

**Loss:** `L = CE_list(step 1) + CE_list(step 2 | gold parent) + λ·CE(step 2 | wrong parent → NONE)`, with λ ≈ 0.5.
- Use soft targets if teacher distributions exist.
- Add RPS if either step is ordinal.
- Brier is optional.
- Optimiser: AdamW, lr 3e-5 (encoder) / 3e-4 (head if separate), 3 epochs, batch 16–32 pairs grouped by question, max_len 512.

**Composition: exact marginalisation, not greedy**
- For every parent a (or the top-3 parents when K1 is large; beam K=3 per the Jev cookbook):
  - `J(a, b) = P1(a) · P2(b | a)` for each `b ∈ children(a)`
  - `J(a, NONE) = P1(a) · P2(NONE | a)`
- Leaf distribution: `P(b) = J(parent(b), b) / Σ_{a', b'≠NONE} J(a', b')`.
- Coherent parent marginal: `P(a) = Σ_b P(b)`.
- Prediction = argmax_b P(b), not the greedy path.
- For a fixed depth of 2, the product and the geometric mean rank leaves identically. The geometric mean only matters for variable-depth trees.
- Singleton parents (one child) need no step-2 call.

**Calibration**
- Fit T1 on held-out step-1 NLL.
- Fit T2 on held-out step-2 NLL using a mix of gold and predicted parents.
- Then fit one final T_leaf on the composed leaf distribution (temperature on log J), because independently calibrated steps do not guarantee a calibrated product.
- Evaluate ECE-15 / Brier / NLL / AURC for P1, for P2, and for the composed P(b).

**Abstain/fallback:** if max_b P(b) < τ_leaf but max_a P(a) ≥ τ_parent, output only the parent. This is the Jev SIC cookbook policy (70% → 85%), with thresholds tuned on validation data.

**Baselines to beat (mandatory):**
1. A flat leaf softmax on the same encoder (mean-pool + Linear(d, K_leaf)), which gives coherent parent probabilities by summation for free.
2. The classic fixed-head hierarchy: head1 = Linear(d, K1); head2 = Linear(d + emb(a), K_leaf), masked to children(a), teacher-forced.
3. TF-IDF + logistic regression.

If the per-option reader does not beat (1), the typed-decision interface is buying nothing for a fixed label set.

---

## 6. Problems and criticisms

### 6.1 Calibration

**Where Jev is good:**
- Clean closed-set classification: pooled ECE 0.028 (arXiv 2609.37647), MASSIVE about 0.02, CLINC150 0.007.

**Where it fails** [S unless noted]:
- **Thresholds don't transfer across locales:** an English-calibrated 95% threshold holds in only 8 of 51 locales (arXiv 2610.36311).
- **Post-cutoff news:** SmoothECE 0.305 (arXiv 2610.01006).
- **Chance questions:**
  - a fair die gets 0.80 on "one";
  - a Choice puts 0.98 on a stated 40% outcome.
- **Missing answers:** NONE is chosen in only 7% of arithmetic cases where it is correct.
- **Agent tasks:** ALFWorld ECE 0.247, BabyAI 0.469.
- **Probability coherence:** single-label yes/no probabilities sum to 1.14.
- **Literal certainty:** at p = 1.00 it was right on only 724/728 MASSIVE items, i.e. not literally certain.

**Conflicting verdicts on its confidence** [S]:
- TypedBench finds Jev *under*-confident (refit T = 0.66).
- Hume finds mixed bins [V].
- "Jev is poorly calibrated" (maximumeffort substack) says its distributions are too peaked.
- "Jev Can't Be Calibrated" (Molas, https://www.alexmolas.com/2026/09/23/jev-cant-be-calibrated.html): one model cannot be calibrated for every distribution.

**No vendor evidence:** TypeSafe has published no reliability diagram [V by absence].

**Open models have the same problem:**
- Shipped open checkpoints are typically overconfident until refit: Laya ECE 0.466 → 0.081; Crivo is over-confident in every bin and gets worse with size [V].
- Kev: "a single temperature cannot reorder confidences" [V].

### 6.2 Order, label-name and framing bias

**Jev itself:**
- The docs admit a first-option bias [V].
- Swapping yes/no names flips 50.5/100 Jev answers vs. ≤6.5 for fine-tuned decision models (arXiv 2610.00346 [S]).
- Shuffling options changes the Choice on 68–74% of 32-option questions (arXiv 2610.35826 [S]).
- One irrelevant option shifts log-odds by 0.2–0.5 nats (arXiv 2610.16655 [S]).
- Ordinal compression: accuracy falls from 70.9% at 2 levels to 13.6% at 14 levels (arXiv 2609.38827 [S]).

**Open models:**
- Joint encoders flip 12–23%; small LLM readers flip 67–76%.
- Per-option and block-mask readers flip 0% by construction (Crivo, NDM) [V].

### 6.3 Robustness and security

**Naive injection rarely works:**
- 0 flips in 10,240 email tests (FlipJev, arXiv 2610.38895).
- 1.8–3.5% success on InjecAgent (arXiv 2609.28613).

**Persuasive or optimised content does work:**
- JevAdvBench (arXiv 2609.31142): 46% attack success; task override 92%, and a 0.8 confidence gate still passes 98%-wrong answers.
- Jev-specific injection: 97–100% (arXiv 2610.04985).
- Two-shot poisoning: 79–86%, with ECE rising from 2.2% to 47.2% (arXiv 2611.27679).
- Judge-injection success: 23.3% vs. 0.4–2.3% for generative judges (arXiv 2611.00505).
- (All [S].)

**Pipeline-level attacks:** DICE shows the adapters around the model are the weak point (state extraction, question polarity, answer reuse) [V].

**Model drift:** behaviour differs between 1.13 and 1.14 (JevBreak, arXiv 2611.03759 [S]). Aliases move silently [V].

### 6.4 Generalisation limits

- **Long context:** JEVal shows a drop from 93.5% at 4–8k tokens to 74.5% at about 20k [S]. Kev #48: accuracy falls for states longer than the 384-token training states [V].
- **Hard reasoning, knowledge and judging:**
  - JudgeBench 82 vs. 93–95 for reasoning judges [S].
  - DiagnosisArena 59.8 vs. 82.4 [S].
  - MathQA −17.7 [S].
  - Graph navigation kappa 0.17 at level 4 [V].
- **Agents:** Jev as a controller lowers success (mobile agents 57.5 → 44.3) [S].
- **Encoder alternatives:**
  - non-Latin collapse (Laya Khmer);
  - English only (Von, Crivo);
  - weak zero-shot (Laya base 0.36; Von JevBench 27.5 vs. 63.3) [V].

### 6.5 "It's just a classifier / BERT again"

**The critique:**
- Launch-HN commenters called Jev a zero-shot classifier, "GLiNER with a fitting harness", DeBERTa or BART. They argued that softmaxed label-token probabilities from any LLM give the same thing [S] (https://news.ycombinator.com/item?id=49717558; Red Hat thread HN id 49933476).
- "Jev in 25 Lines of Python" (Qwen3-0.6B logits parody; HN id 49812769; https://www.nobodywho.ai/posts/jev-in-25-lines/) [S].

**Evidence behind the critique:**
- Tang & Zheng: no independent accuracy advantage of the typed readout over label-probability readouts [V abstract].
- Inner Jev: zero-shot Gemma-4-31B letter logits reach 79.6 vs. Jev's 80.1 [V abstract].
- AUROC 0.801 vs. 0.802 against a Qwen-3.5-9B readout (arXiv 2611.25289 [S]).

**Counterpoints:**
- Raschka [S] and KDnuggets ("the problem is old") [S].
- My read [I]: the product delivers shared-state batching, a stable typed contract, and better-than-average calibration at very low price. Those are engineering wins, not a new learning principle.
- The "BERT" version of the critique is likely wrong about the mechanism: the evidence points to an LLM readout (§2.9). The "classifier" version is right.

### 6.6 Benchmarks and marketing

- **Self-built evals:** the workflow evals were written by TypeSafe's own team and scored against LLM consensus labels. The headline multipliers are against the slowest and costliest rows (§2.6).
- **Unverified hosting claim:** DigitalOcean's explainer misattributes TypeSafe's eval numbers to DataCamp, and lists Jev in DO's serverless catalogue, which I could not verify [S].
- **"Can't hallucinate":** the claim is format-only. The vendor says the 0% type-error rate is "not empirical" [V].
- **Doom demo:** uses a structured text state, not pixels [V, The Register].
- **Alleged paid creator campaign:** unconfirmed [S] (https://techbytes.app/posts/attention-costs-100k/).
- **Open-model benchmarks:** the open-model ecosystem also mostly cites copied Jev numbers rather than running Jev. Laya says so explicitly [V].

### 6.7 Licensing and reproducibility

**Jev:**
- No weights, hosted only, waitlist.
- Customer fine-tuning is not offered.
- Lock-in is weak in practice, because Jev-compatible open servers exist (Kev, Laya, Von) [V/S].

**Open-project license issues** [V]:
- Nimble's repo has no LICENSE.
- Nimble v3/v4 and the Crivo weights are non-commercial.
- `openjev-sglang` has no license.
- NanoJev's weights have no license.
- Several projects train on Jev outputs (Von's optional stream, NanoJev, mpuig), which may conflict with TypeSafe's terms. mpuig warns about this explicitly.

**Reproducibility gaps:**
- The teacher model is unnamed in Laya.
- Data is not released for Crivo (teacher logits) or jeeves (reasoning chains).
- Shipped artefacts have been broken: Von's weights lacked the head (#4/#5) and its calibration file was never loaded (#13); Laya ships an out-of-range temperature (#1245) [V].

---

## 7. Relation to prior art

| Prior art | What it is | How System One models differ (if at all) |
|---|---|---|
| Encoder fine-tuned classifiers (BERT, DeBERTa-v3, ModernBERT arXiv 2412.13663) | Fixed label set, linear head | The options go **in the input**, so the label set is open at inference. The model architecture is otherwise the same. For fixed labels with data, a classic classifier is as good or better (§5.1). |
| Zero-shot NLI classifiers (e.g. `MoritzLaurer/deberta-v3-*-zeroshot-v2.0`, Laurer et al. arXiv 2312.17543) | Per-label "premise entails hypothesis" scoring | Essentially the per-option reader with a softmax across options. Von starts from `tasksource/ModernBERT-large-nli` [V]. System One adds typed primitives, multi-question batching and calibration. |
| Cross-encoder rerankers (e.g. Ettin rerankers) | Query–document relevance | Per-option System One reading is a reranker over options. Crivo shows reranker initialisation is what makes per-option reading win [V]. |
| SetFit (arXiv 2209.11055) | Few-shot contrastive sentence-embedding fine-tuning + a logistic-regression head | Fixed labels, not open-schema. A strong few-shot baseline for one fixed decision. |
| Embeddings + linear head | Frozen encoder plus logistic regression | Sophos: bge-small + LR beat Jev on Banking77 (93 vs. 83) [S]. Mandatory baseline. |
| GLiNER / GLiNER2 (arXiv 2507.18546; `pip install gliner2`, Apache-2.0) | Schema-driven encoder for NER, classification and structured extraction, with confidence and label constraints (`Classifier` implication rules) | The closest encoder prior art for schema conditioning. GLiNER2.5-Decide is a decision fine-tune [V]. HN called Jev "GLiNER with a fitting harness" [S]. |
| LLM logprob / label-token classification | Read the next-token probabilities of label tokens | Exactly what SemIf, Nimble, Rizzo, mpuig and Inner Jev do. Jev's typed readout shows no independent accuracy advantage over it (Tang & Zheng) [V]. |
| Constrained / structured decoding (Outlines, XGrammar, JSON mode) | Grammar-masked generation | A System One readout is constrained decoding of length one, with the full distribution returned and no sampling. Multi-field objects become parallel questions rather than a sequential JSON decode. |
| Router models (e.g. RouteLLM arXiv 2406.18665) and cascades (FrugalGPT arXiv 2305.05176) | Predict which model or route should handle a query | A System One choice is a general router. Cascades are a first-class pattern in the Jev docs. |
| Guard models (Llama Guard, Prompt Guard, ShieldGemma, DeBERTa injection classifiers) | Safety classifiers | Jev is competitive on content safety but 4th on prompt injection vs. a DeBERTa classifier, at about 6× its latency (Red Hat) [S]. |
| Reward models | Scalar preference heads | Listed by the "Hitchhiker's Guide" survey as one of five System 1 families [V abstract]. |

**Bottom line** [I]: the new combination is:
- open-schema options in the input;
- many independent typed questions over one shared encoded state;
- calibrated probabilities and a confidence contract;
- an LLM-scale pretrained reader;
- a cheap API.

Each ingredient has a precedent. The packaging and the price are new.

---

## 8. Hierarchical and multi-step (dependent) decisions

### 8.1 What exists natively

**Nothing, in any of these products** [V]:
- Jev, Gemini Decision 1 and the OpenAI Decisions API all answer questions independently. OpenAI says to "send separate requests" for decisions that depend on an earlier answer.
- Nimble: "Fields cannot depend on each other".
- Kev isolates questions by construction.
- Laya has no `depends_on` field.
- Von's TOML "chains" are deterministic numeric/date operators feeding a second round, not learned dependencies.

**In-question composition:**
- Kev trains on compositional if/and/or/unless rules *inside* one question's state [V].
- tasksource has a `taxonomy_routing` task [V].

### 8.2 Patterns in use (all client-side)

1. **Speculative fan-out, then branch in code** (Jev docs). Ask A and every candidate B question in one parallel request, then use the B answers on A's branch. This costs one round trip. P(B | A) is *not* modelled: each B answer is computed without knowledge of A.
2. **Chained calls with a conditional schema.** Call 1 asks A. Call 2 builds the B question from A's outcome: the options are A's children, and A's outcome is stated in the state or instruction. This is the only pattern that actually conditions B on A. It costs two round trips (or K1 parallel calls if you enumerate A).
3. **Tree descent with per-node Choice** (Jev cookbook; NDM).
   - Greedy, beam (K=3) or exhaustive search.
   - Path score = product, geometric mean (depth-neutral), or minimum of edge probabilities.
   - Beam fixes greedy's unrecoverable early errors (3/3 vs. 2/3) [V].
4. **Explicit "none of these" per node** (NDM).
   - At a node, abstention means "belongs here, but to no more specific unit". At the root it means triage.
   - Explicit-option abstention AUROC is 0.79, against 0.76 for adequacy and 0.68 for parent fallback [V].
   - Jev's companion-noul pattern ("does any option fit?") is the API-level analogue.
5. **Confidence fallback to the parent level** (Jev SIC cookbook: 70% → 85%) [V].
6. **Push-forward through a rubric** (NDM). Compute a composed decision exactly from independent readings:
   P(u = k) = Σ P(a)·P(t)·P(σ)·1[R(a, t, σ, d) = k]
   This adds no inference cost, but assumes conditional independence of the readings [V].
7. **Cross-label constraints in an encoder.** GLiNER2's `Classifier` supports implication rules between tasks [V]. The internals are not documented.
8. **Classic hierarchical classification** (pre-System One prior art):
   - a local classifier per parent node;
   - a global flat leaf softmax with parent marginals by summation (coherent by construction);
   - hierarchy-constrained losses (e.g. C-HMCNN, arXiv 2010.10151);
   - a conditional head with teacher-forced parent embeddings.

### 8.3 How to compose probabilities correctly [I]

- **Joint:** P(a, b | x) = P(a | x) · P(b | x, a). Only pattern 2 (or a trained conditional head) estimates P(b | x, a). Pattern 1 estimates P(b | x), which is fine only when B's question doesn't depend on A.
- **Leaf marginal for a strict tree:** P(b | x) = P(parent(b) | x) · P(b | x, parent(b)). Enumerate all parents when K1 is small and decide by MAP over the joint, not greedily.
- **Calibration does not compose automatically:**
  - Step-2 calibration measured on gold parents is optimistic on predicted parents (exposure bias).
  - Product of calibrated factors ≠ calibrated product, because errors correlate.
  - Fit a final temperature on the composed leaf distribution.
- **Depth normalisation:** the geometric mean only matters for variable depth. At fixed depth, rankings by product and by geometric mean are identical.
- **"None" mass:** with a NONE option at step 2, renormalise over real leaves, or route the NONE mass to abstention.

---

## 9. Combining System One models with LLMs (System 1 + System 2)

| Pattern | Source | Evidence |
|---|---|---|
| **S1 verifies S2 (rule checks on a cheap LLM's output, escalate on fire)** | Jev SDE cascade | 92.6% → 98.1% (= the strong model's accuracy) at 69% of its cost, or 94.9% at 14% of its cost; Jev checks about $0.04 per 1k [V] |
| **Confidence-gated escalation (S1 first, S2 on low confidence)** | Jev docs (`confidence < 0.8` → review); arXiv 2610.20634 | **Caution:** on RAG claim verification, the confidence gate did **no better than random escalation** at the same rate [V]. Always run a random-escalation control. |
| **Reason-when-unsure inside one model** | PostHog jeeves | Answer directly; if calibrated confidence < 0.9, generate up to 2,560 reasoning tokens, then score with the pointer head. Separate temperatures (1.52 direct, 5.42 post-reasoning, because reasoning makes it overconfident). 0.905 vs. Jev 0.857 on its test split with 39% reasoned [V]. "Thinking Jev" (arXiv 2610.02076) is similar [V abstract]. |
| **Agreement gating (accept the LLM's answer only if S1 agrees)** | Commit or Abstain, arXiv 2610.29961 | Halves the LLM's wrong citations [V abstract] |
| **LLM as teacher / label source; S1 as student** | Jev docs (an ensemble of reasoning models makes labels); Nimble (GPT-5.6 Sol data); Laya (unnamed teacher); NDM (LLM-drafted seeds, rule labels) | Distillation helps slightly (Crivo); label-free distillation gives a well-calibrated local model (Commit or Abstain) |
| **LLM as reader / backbone (S1 is the LLM with a typed head)** | Kev, Nimble, Inner Jev, LLM-as-Jev | Fine-tuned 9–31B readers match or beat Jev |
| **S1 outputs as features for classical ML** | Jev docs (AutoResearch → CatBoost); composite scoring | Docs only [V] |
| **S1 as router / controller for agents** | Jev patterns; agent papers | Mixed: Jev as controller lowered mobile-agent success and raised cost per attempt 19% [S] |

**Practical rules** [I]:
1. Tune escalation thresholds on your own data, with a random-escalation control.
2. Calibrate every component separately, and re-calibrate after any reasoning step.
3. Prefer verifying S2 with narrow S1 rule checks over asking S1 to make the hard call itself.
4. Escalation share is the main cost lever; confidence ordering is a secondary one.

---

## 10. Application note: LLM authorship attribution (Kaggle "Name That LLM")

### 10.1 The competition

Sources: ReconScribe guide (https://reconscribe.com/name-that-llm-kaggle-competition-2026/) [S], and repos [V].

**Task:** identify which of 18 LLMs wrote a 40–250-word passage.

**The 18 classes** (ReconScribe) [S]:
- **OpenAI (5):** gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra.
- **Google (4):** gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash.
- **Anthropic (5):** claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5.
- **Qwen (1):** qwen3.8-max.
- **ZAI (2):** glm-5.3, glm-5.3-flash.
- **Moonshot (1):** kimi-k3.

**Data:** train has 2,699 passages over 150 prompts. Test has about 4,000 passages on **unseen prompts**.

**Metric:** balanced accuracy. The public leaderboard uses about 40% of the test set and the private about 60%.

**Rules:**
- Code competition with internet off.
- 9 h runtime on P100 / 2×T4.
- External data and models must be public or "reasonable".
- $50k prize pool.
- Timeline: start 2026-10-14; entry deadline 2027-01-06; final submission 2027-01-13.

**Scores reported** (all self-reported, time-sensitive):
- Top public leaderboard: 0.593 on 2026-10-17 (ReconScribe) [S]; a later search snippet said about 0.835 [S, unverified].
- TF-IDF + LR: about 0.28–0.32 balanced accuracy out-of-fold [V] (https://github.com/charleslow/llm-naming, https://github.com/tannxin/name-that-llm-open).
- Frozen Qwen3.5-9B mean-pool probe: 0.341 on fold 0, beating last-token pooling (0.228) [V charleslow].
- Encoder ensembles: about 0.43–0.445 public [V tannxin].
- External same-model data plus a Qwen2.5-1.5B LoRA + ModernBERT + DeBERTa + TF-IDF blend: 0.567 public. Its components on train.csv:

  | Component | Score on train.csv |
  |---|---|
  | Qwen LoRA | 57.7% |
  | ModernBERT-base | 54.8% |
  | DeBERTa-v3-base | 51.1% |
  | DeBERTa trained on train.csv only | 21.3% |

  [V] https://github.com/goldentom42/name-that-llm

- A Qwen3-8B LoRA public notebook is reported at 0.592 [S].

### 10.2 What the evidence says

- **The biggest lever is external data from the same models.** goldentom42 used a pool of about 212k passages. Larger LLM readers beat encoders, and diverse blends help [V].
- **Transformer outputs were overconfident.** Temperature > 1 helped blending [V goldentom42].
- **Hierarchy (vendor → model) has not helped in public experiments.** tannxin tried auxiliary family losses, an independent family head and within-family margins; none passed its advancement criteria [V].
- **Hard pairs:** gemini-3.7-flash vs. 3.8-flash sit near chance for all models (pairwise 50–60%) [V goldentom42].
- **Validate by prompt group.** GroupKFold by `prompt_id` is essential; random splits leak prompt style [V].
- **Research background:** fine-tuned embedding classifiers reach 97.1% on a 5-way vendor task (ChatGPT/Claude/Grok/Gemini/DeepSeek). The signal is largely word-level (it survives shuffling). Distinguishing the *same* model under different decoding tops out at 59% (Sun et al., "Idiosyncrasies in LLMs", ICML 2025, arXiv 2502.12150) [V]. This implies vendor-level attribution is far easier than version-level attribution [I].

### 10.3 Suitability of System One models here [I]

- **Jev and hosted decision APIs:** unusable at scoring time (internet off), and meaningless zero-shot. Nothing in pretraining tells a model which 2026 model wrote a passage, and the option names carry no stylistic signal.
- **An open System One reader trained on the 18 labels:** effectively a classifier whose label embedding is the option name. It gives no advantage over a fixed 18-way head and costs K× more passes if read per-option.
- **Where the typed-decision approach does help:**
  - calibrated distributions for ensembling and escalation;
  - coherent vendor marginals (sum the leaf probabilities);
  - a principled two-stage design if you want to escalate only within-vendor confusions to a heavier model.
- **Recommended stack:**
  1. **S1 base:** a small calibrated encoder (Ettin-32M/ModernBERT-base flat 18-way head), plus TF-IDF char n-grams and stylometry, all temperature-scaled.
  2. **S2 reader:** a LoRA'd 1.5–9B LLM classifier (mean-pooled hidden states + linear head, or a Kev-style pointer head). Optionally add surprisal features from a small LM.
  3. **Escalation:** send items to S2 when S1's top-2 leaves fall within the same vendor with a small margin, or when max P is low.
     - Check that this beats random escalation at the same share.
     - Check that S2 fits in the 9 h on 2×T4 for about 4k passages (it should for ≤9B in 4-bit; not verified).
  4. **Final output:** a calibrated weighted blend. Optionally apply prior correction for balanced accuracy, though it gave only ±0.4 in goldentom42.
- **Using LLMs as teachers:** frontier LLMs cannot label authorship, so "LLM-as-teacher" here means *generating more passages from the same 18 models*. That must comply with the external-data rules.

---

## 11. What I could not verify

- **Jev's internals:** architecture, base model, parameter count, RLCD objective, training data. Nobody outside TypeSafe can verify these. Every architectural statement beyond "shared state, isolated questions, joint options, non-generative readout" is inference.
- **Coverage not read directly:**
  - the Forbes article ("$200 Million Startup");
  - MarkTechPost's 1.14 coverage cited by Wikipedia ("262k context"), which a research pass could not find;
  - the $870M Series A (reported via one research pass, not re-checked).
- **Sources I could not reach:**
  - Reddit, X and LinkedIn threads, including Niels Rogge's post on Jev decoding;
  - Kaggle competition pages (JS-rendered);
  - the Laya preprint (doi 10.20944/preprints202611.0781.v1).
- **Name That LLM details:** the official 18-label list and the current top leaderboard score (0.835 comes from a search snippet only).
- **Paper bodies:** many results were read via the HTML or the summarising fetch tool, not line by line. Items marked [S] in §2.10, §6 and §9 came from the research passes and were not re-opened by me.
- **Small-model specifics:**
  - the license of `cross-encoder/ettin-reranker-17m-v1` (assumed Apache-2.0 like the 32m);
  - whether the ettin rerankers load cleanly with `AutoModelForSequenceClassification` (the model card shows the `CrossEncoder` path);
  - exact package version pins.
- **Exact 193.6× baseline:** the vendor doesn't name the row. The derivation in §2.6 is mine.
- **DigitalOcean's claims** of serverless Jev availability, LangChain human-match results and a chess win.

---

## 12. Sources

**TypeSafe / Jev (primary)**
- https://typesafe.ai/blog/introducing-system-one-models-and-jev
- https://docs.typesafe.ai/introduction · https://docs.typesafe.ai/llms.txt · https://docs.typesafe.ai/concepts/system-one.md · https://docs.typesafe.ai/api/system-one.md · https://api.typesafe.ai/openapi.json
- https://docs.typesafe.ai/primitives.md · https://docs.typesafe.ai/confidence.md · https://docs.typesafe.ai/models.md · https://docs.typesafe.ai/changelog.md
- https://docs.typesafe.ai/introduction/machine-learning-primer.md · https://docs.typesafe.ai/model-jaggedness.md · https://docs.typesafe.ai/concepts/how-to-build-with-system-one.md
- https://docs.typesafe.ai/cookbooks/hierarchical_classification.md · https://docs.typesafe.ai/cookbooks/classification_using_confidence.md · https://docs.typesafe.ai/cookbooks/sde_cascade.md · https://docs.typesafe.ai/patterns.md
- https://evals.typesafe.ai

**Encyclopedic and press**
- https://en.wikipedia.org/wiki/Jev_(AI_model)
- https://techcrunch.com/2026/09/18/a-new-kind-of-ai-model-from-a-chatgpt-inventor-is-thrilling-developers/
- https://www.theregister.com/ai-and-ml/2026/09/16/typesafe-ai-debuts-model-for-machines-that-plays-doom/5296711

**Secondary explainers**
- https://www.datacamp.com/blog/top-open-source-jev-alternatives · https://www.datacamp.com/blog/system-one-models-jev · https://www.datacamp.com/tutorial/jev-api-tutorial
- https://www.truefoundry.com/blog/typesafe-ai-jev · https://www.digitalocean.com/resources/articles/what-is-jev · https://www.sanity.io/glossary/jev-typesafe-ai-model · https://gist.github.com/pjburnhill/adf8d28efcad9df037bfdece178ef965

**Reverse engineering, criticism and community**
- https://archerhume.com/posts/jevs-architecture-unmasked
- https://modaic.dev/blog/latency-doesnt-lie
- https://sebastianraschka.com/blog/2026/jev-classification-generalization.html
- https://www.kdnuggets.com/what-everyone-is-getting-wrong-about-typesafe-ais-jev
- https://www.alexmolas.com/2026/09/23/jev-cant-be-calibrated.html
- https://maximumeffort.substack.com/p/jev-is-poorly-calibrated
- https://heikojoergschick.substack.com/p/where-jev-does-and-does-not-belong
- https://developers.redhat.com/articles/2026/10/02/benchmarking-ai-decision-models-against-traditional-guardrails
- https://www.sophos.com/en-us/blog/jevs-paradox-hidden-cost-of-cheap-ai-decisions
- https://www.navyaai.com/blog/jev-typesafe-limitations-production
- https://builder.aws.com/content/3JmH7ON9tBtYKBo0r4TIQbEgzQr/jev-after-eight-days-of-independent-tests-level-with-mid-price-llms-behind-the-frontier
- https://www.nobodywho.ai/posts/jev-in-25-lines/
- HN threads: https://news.ycombinator.com/item?id=49717558 (launch), ids 49812769, 50648823, 49933476, 49816899, 50023450

**Comparable commercial APIs**
- https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/
- https://developers.openai.com/api/docs/guides/decisions

**Open-source projects**
- https://github.com/NandhaKishorM/laya (+ `laya/common.py`, `laya/train.py`, BENCHMARKS.md, docs/finetune.md) · https://huggingface.co/convaiinnovations/laya
- https://github.com/bespokelabsai/nimble · https://github.com/bespokelabsai/nimble/issues/14 · https://huggingface.co/bespokelabs/Bespoke-Nimble-9B · https://docs.bespokelabs.ai
- https://github.com/jaredpalmer/kev (+ `kev/model.py`) · https://huggingface.co/jaredpalmer/kev-4b · https://huggingface.co/datasets/jaredpalmer/kev-suites
- https://github.com/TheoLeeCJ/SemIf-OpenJev
- https://github.com/Rizzo-AI-Academy/rizzo-flow · https://huggingface.co/rizzoaiacademy/rizzo-flow
- https://github.com/wfzyx/von · https://huggingface.co/wfzyx/von
- https://github.com/TianyuCodings/NanoJev · https://huggingface.co/C-Tianyu/NanoJev · https://huggingface.co/datasets/C-Tianyu/NanoJev-Data
- https://github.com/mpuig/system-one · https://huggingface.co/mpuig/system-one-qwen3-0.6b
- https://github.com/tardellirs/crivo-decision-encoders
- https://github.com/PostHog/jeeves
- https://github.com/Heman10x-NGU/openJev-verdict-2.0 · https://github.com/Phocinae/Phocinae-Largha-150M-v1 · https://huggingface.co/SupersonicLabs/Julia-1 · https://github.com/logan-markewich/jeff · https://huggingface.co/fastino/GLiNER2.5-Decide · https://huggingface.co/sathiskumarjothi0/Beveridge-Large-C · https://github.com/mateolafalce/system-one-model · https://github.com/djhoomin/local-system-one
- https://github.com/ekzhang/openjev-sglang · https://github.com/ollaya-dev/ollaya · https://github.com/apolinario/decision-index
- https://github.com/kydlikebtc/awesome-jev · https://github.com/andyrewlee/awesome-system-one

**Datasets**
- https://huggingface.co/datasets/LocalLLaMA/typed-decisions
- https://huggingface.co/datasets/tasksource/procedural-typed-decisions

**Backbones and prior art**
- https://huggingface.co/jhu-clsp/ettin-encoder-17m · https://huggingface.co/jhu-clsp/ettin-encoder-32m · https://huggingface.co/cross-encoder/ettin-reranker-32m-v1 · Ettin paper arXiv 2507.11412
- https://github.com/fastino-ai/GLiNER2 · arXiv 2507.18546
- ModernBERT arXiv 2412.13663 · Laurer et al. zero-shot NLI arXiv 2312.17543 · SetFit arXiv 2209.11055 · RouteLLM arXiv 2406.18665 · FrugalGPT arXiv 2305.05176 · C-HMCNN arXiv 2010.10151 · temperature scaling (Guo et al.) arXiv 1706.04599

**Papers on Jev and System One models**
- 2609.37647 (Deußer et al.) · 2609.32160 (Tang & Zheng) · 2610.06625 (Denney & DiGiuseppe) · 2610.20634 (Do Rosario & Atef) · 2609.34963 (JevVibe) · 2610.14404 (DICE) · 2610.23346 (Jev-as-a-Judge, PT-BR)
- 2610.17205 (Releasing the Inner Jev) · 2610.02076 (LLM-as-Jev) · 2610.29961 (Commit or Abstain) · 2610.30970 (Crivo) · 2610.25553 (NDM) · 2610.33775 (Hitchhiker's Guide survey)
- Read via research passes only: 2610.03935 (JEVal), 2610.21244 (System1-Arena), 2610.11392 (TypedBench), 2611.20191, 2610.36311, 2610.01006, 2611.11480, 2610.00346, 2610.35826, 2610.16655, 2609.38827, 2610.38895, 2609.31142, 2610.04985, 2611.27679, 2610.18612, 2611.03759, 2611.00505, 2612.12159, 2609.34024, 2610.13092, 2610.24649, 2611.25289, 2610.11436, 2610.29052, 2610.02586
- All available at https://arxiv.org/abs/<id>.

**LLM authorship attribution**
- https://www.kaggle.com/competitions/name-that-llm (page not readable) · https://reconscribe.com/name-that-llm-kaggle-competition-2026/
- https://github.com/goldentom42/name-that-llm · https://github.com/tannxin/name-that-llm-open · https://github.com/charleslow/llm-naming · https://github.com/ZQ051031/kaggle-name-that-llm
- Sun et al., "Idiosyncrasies in Large Language Models", arXiv 2502.12150 (ICML 2025)
