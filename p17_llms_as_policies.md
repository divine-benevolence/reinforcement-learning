---
title: "Step 17 — How LLMs Are Trained: the LLM as a Policy"
description: "Pathway step 17. How a large language model is built — pre-training, supervised fine-tuning, post-training — and why generating an answer is an episode in a token-level MDP with a sequence-level reward. The reference model, the KL penalty and its closed-form optimum, and LoRA, which makes RL on a small model fit on one GPU."
---

[← Back to Contents](./README.md)

# How LLMs Are Trained: the LLM as a Policy

> **The one-sentence version:** A language model learns language and knowledge by predicting the next token on trillions of tokens, learns to follow instructions by copying good examples, and is then improved with reinforcement learning, where it is literally a policy choosing one token at a time, scored at the end of its answer and kept on a leash — a KL penalty — near the model it started from.

{% include stepkit.html %}

*Leg E follows the shared core into the other world: training models. Most ideas here wear the purple “training models” tag, and they are the ones you need to post-train a small language model yourself.*

## Stage 1 · Pre-training: predict the next token

A modern LLM is a transformer that reads a sequence of tokens (sub-word pieces; a vocabulary of roughly 100,000–250,000) and outputs, at every position, a probability distribution over the next token. <dfn id="c-pretraining">Pre-training</dfn> fits it to an enormous corpus of web text, books and code — Qwen2.5 and Llama 3 each saw well over ten trillion tokens — with one loss: the cross-entropy of the actual next token. It is self-supervised learning at scale: every position in every document is a free labelled example.

This is where nearly all the compute goes, and where knowledge, grammar, reasoning patterns and coding ability come from. The result is a *base model*: a superb autocompleter. Ask it a question and it may answer, or continue with three more questions, because that is what the text it saw often did.

## Stage 2 · Supervised fine-tuning: copy good answers

To turn an autocompleter into an assistant, fine-tune it on examples of the behaviour you want: (prompt, ideal response) pairs, often formatted with a *chat template* that marks the user’s turn and the assistant’s turn. The loss is the same next-token cross-entropy, applied only to the response tokens. That is <dfn id="c-sft">supervised fine-tuning (SFT)</dfn>, and you met it in Step 16 under another name: it is <span class="term" data-t="behavior-cloning">behaviour cloning</span>, with human-written answers as the expert demonstrations.

SFT is cheap, stable and remarkably effective; InstructGPT used about 13,000 demonstrations. But it inherits behaviour cloning’s limits. The model can only be as good as its demonstrations; it never sees its own mistakes; and for many tasks it is far easier for a person to *judge* an answer than to *write* the ideal one.

## Stage 3 · Post-training: where RL comes in

Everything after pre-training is called <dfn id="c-post-training">post-training</dfn>: SFT, then one or more rounds of learning from feedback — human preferences (Step 18), automatic checks of correctness (Step 19), or both. That feedback stage is <span class="term" data-t="rl">reinforcement learning</span>: the model produces answers, the answers are scored, and the model is updated to produce better-scoring answers. It is what turned GPT-3 into InstructGPT and ChatGPT, and what turned instruction-following models into the “reasoning” models that think for thousands of tokens before answering.

<figure class="plate"><div class="fig" data-fig="llmpipeline"><noscript>The LLM training pipeline: pre-training on web text; SFT on demonstrations; preference tuning (RLHF or DPO); RL with verifiable rewards.</noscript></div><figcaption><b>How an LLM is trained.</b> Click each stage. From the third box on, it is reinforcement learning.</figcaption></figure>

An open, fully documented example of the whole pipeline is AI2’s Tülu 3 (2024): SFT, then DPO on preference data, then RL with verifiable rewards — the same three stages you will run on a small model in Chapter 18.

## The LLM is a policy

Here is the central idea of this leg. Given a prompt *x* and the tokens generated so far *y*<sub>&lt;t</sub>, the model outputs a softmax over the vocabulary and samples the next token. That is a <span class="term" data-t="categorical-policy">categorical policy</span>, with tokens as actions. Seen this way the model is π<sub>θ</sub>(*y*ₜ ∣ *x*, *y*<sub>&lt;t</sub>) — <dfn id="c-llm-policy">the LLM as a policy</dfn> — and everything from Steps 11–13 applies: <span class="term" data-t="rollout">rollouts</span> are sampled answers, ∇ log π is the gradient of the token log-probabilities, and PPO’s ratio is a ratio of token probabilities.

The environment is unusual, and it is worth spelling out as an <span class="term" data-t="mdp">MDP</span>. In the <dfn id="c-token-mdp">token-level MDP</dfn>:

- the **state** is the prompt plus every token generated so far — fully observed, trivially Markov;
- the **action** is the next token, from a vocabulary of ~150,000;
- the **transition** is deterministic: append the token;
- the **episode** ends at the end-of-sequence token or a length limit;
- the **reward** is usually zero for every token except the last.

<figure class="plate"><div class="fig" data-fig="tokenmdp"><noscript>An LLM answering a prompt drawn as an MDP: states are growing token sequences, actions are tokens, transitions append the token, and a single reward arrives when the answer ends.</noscript></div><figcaption><b>The token-level MDP.</b> The dynamics are trivial; all the difficulty is in the reward.</figcaption></figure>

That last point matters. The usual signal is a single <dfn id="c-sequence-reward">sequence-level reward</dfn> for the whole response: a reward model’s score, or 1 if the final answer is correct and 0 otherwise. It is the ultimate <span class="term" data-t="sparse-reward">sparse reward</span>, and the <span class="term" data-t="credit-assignment">credit-assignment</span> question — which of 500 tokens deserves the credit? — is hard. Many LLM RL methods sidestep it by treating the whole response as a single action, which makes the problem a <span class="term" data-t="contextual-bandit">contextual bandit</span>: the prompt is the context, the response is the arm, the score is the payout. GRPO and RLOO, in Step 19, take exactly this view.

## The leash: a reference model and a KL penalty

An RL-trained policy will push towards whatever the reward likes, and rewards are imperfect. Left alone, it can drift into text that scores well but is unnatural, repetitive or wrong — and lose the fluency and knowledge it started with. So post-training keeps a frozen copy of the starting (usually SFT) model, the <dfn id="c-reference-model">reference model</dfn> π<sub>ref</sub>, and penalises the policy for moving away from it. The objective becomes:

maximise  𝔼<sub>x, y∼π<sub>θ</sub></sub>[ *r*(*x*, *y*) ] − β · KL( π<sub>θ</sub>(· ∣ *x*) ‖ π<sub>ref</sub>(· ∣ *x*) )

The second term is the <dfn id="c-kl-penalty">KL penalty</dfn>: the <span class="term" data-t="kl-divergence">KL divergence</span> from Step 13, now measured against a fixed anchor rather than the previous iterate. In practice it is estimated from the sampled tokens as Σₜ [log π<sub>θ</sub>(*y*ₜ ∣ …) − log π<sub>ref</sub>(*y*ₜ ∣ …)]. β sets the length of the leash.

This objective has a closed-form optimum:

<div class="eq" markdown="1">
<span class="eq-k">The optimum of the KL-regularised objective</span>
π\*(*y* ∣ *x*) ∝ π<sub>ref</sub>(*y* ∣ *x*) · exp( *r*(*x*, *y*) / β )
</div>

The best policy is the reference model, reweighted by exponentiated reward. Small β trusts the reward completely; large β barely moves. The code checks the formula on four possible answers to one prompt by brute-force gradient ascent:

```python
import numpy as np

answers = ["correct, polite", "correct, terse", "wrong, confident", "flattering nonsense"]
pi_ref = np.array([0.25, 0.15, 0.45, 0.15])        # the SFT model's probabilities for four answers
reward = np.array([1.0, 0.7, -0.5, 0.9])           # a reward model's scores (it rather likes flattery)

for beta in [5.0, 0.5, 0.05]:
    closed = pi_ref * np.exp(reward / beta); closed /= closed.sum()        # pi* proportional to pi_ref * exp(r / beta)
    z = np.log(pi_ref).copy()                                              # brute force: gradient ascent on logits
    for _ in range(20_000):
        pi = np.exp(z - z.max()); pi /= pi.sum()
        g = reward - beta * (np.log(pi / pi_ref) + 1)                      # d objective / d pi
        z += 0.5 * pi * (g - pi @ g)                                       # chain rule through the softmax
    pi = np.exp(z - z.max()); pi /= pi.sum()
    kl = np.sum(closed * np.log(closed / pi_ref))
    print(f"beta={beta:<4}  closed form {np.round(closed, 3)}  gradient ascent {np.round(pi, 3)}  "
          f"E[reward] {closed @ reward:.3f}  KL {kl:.3f}")
```

```text
beta=5.0   closed form [0.287 0.162 0.382 0.169]  gradient ascent [0.287 0.162 0.382 0.169]  E[reward] 0.361  KL 0.010
beta=0.5   closed form [0.524 0.172 0.047 0.257]  gradient ascent [0.524 0.172 0.047 0.257]  E[reward] 0.852  KL 0.443
beta=0.05  closed form [0.924 0.001 0.    0.075]  gradient ascent [0.924 0.001 0.    0.074]  E[reward] 0.992  KL 1.149
```

At β = 5 the policy barely moves from the reference. At β = 0.5 it shifts most of its probability to the good answers — and also raises “flattering nonsense”, because the reward model likes it. At β = 0.05 it bets almost everything on the highest-scoring answer. Whether that is good depends entirely on whether the reward is right; the lab lets you make the reward model wrong and watch what a small β does with that.

<div class="lab" data-lab="klreg" id="lab-klreg"></div>

## Fitting RL on one GPU: LoRA

RL post-training needs the policy, the reference model, and often more models in memory at once, plus optimiser state and sampled answers. Full fine-tuning of even a 7-billion-parameter model needs several large GPUs. <dfn id="c-lora">LoRA</dfn> (low-rank adaptation; Hu et al., 2021) freezes the pre-trained weights and learns, for chosen weight matrices *W*, a low-rank update *W* + *BA*, where *B* and *A* have a small inner dimension *r* (8–64). For Qwen2.5-0.5B with rank 16 on every linear layer, that is about 8.8 million trainable parameters — under 2% of the model — so optimiser memory nearly vanishes.

LoRA has a bonus in RL: switch the adapter off and you have the original model. The reference model costs no extra memory.

```python
# no-run: a policy, its reference model and per-token KL with LoRA (illustrative; needs torch, transformers, peft)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()                                   # ~8.8M trainable of ~0.5B

def answer_logprobs(m, ids, n_prompt):
    logits = m(ids).logits[:, :-1].float()                           # position t predicts token t + 1
    logp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return logp[:, n_prompt - 1:]                                    # only the answer tokens: the policy's actions

prompt = tok.apply_chat_template([{"role": "user", "content": "What is 17 * 3?"}],
                                 add_generation_prompt=True, return_tensors="pt")
ids = model.generate(prompt, max_new_tokens=64, do_sample=True, temperature=1.0)   # one rollout = one episode
logp = answer_logprobs(model, ids, prompt.shape[1])                                 # log pi_theta, per token
with torch.no_grad(), model.disable_adapter():                                      # adapter off = pi_ref
    logp_ref = answer_logprobs(model, ids, prompt.shape[1])
kl_estimate = (logp - logp_ref).sum()                                # sum over tokens: KL(pi || pi_ref) for this answer
```

<div class="callout ml"><span class="ct">ML brain</span>Through an optimiser’s eyes, the three stages differ only in where the training signal comes from. Pre-training: the next token of a document. SFT: the next token of a demonstration. RL: a scalar score of the model’s <i>own</i> sample, turned into token-level weights by the policy gradient. The KL penalty is a trust-region regulariser in function space, like weight decay towards a pre-trained checkpoint (L2-SP) but measured on outputs rather than parameters. And the closed-form optimum is a Boltzmann distribution: β plays the role of temperature.</div>

<div class="callout kid"><span class="ct">Say it to a child</span>First, a robot reads every book in the library until it can finish any sentence. Then it copies a teacher’s good answers, so it learns how to answer questions politely. Then it practises: it answers questions, gets a score, and tries to get better scores. But it is told “don’t change too much from how you were,” so it doesn’t start saying silly things just because they get points.</div>

<div class="recap"><span class="rk">So far</span>
<ol>
<li><b>Pre-training</b>: next-token prediction on trillions of tokens; <b>SFT</b>: behaviour cloning on (prompt, ideal answer); <b>post-training</b>: SFT plus learning from feedback (RL).</li>
<li><b>The LLM is a policy</b>: a categorical distribution over the next token.</li>
<li>The <b>token-level MDP</b>: state = prompt + tokens so far, action = next token, deterministic append, reward at the end.</li>
<li>A <b>sequence-level reward</b> scores the whole answer; treating the answer as one action makes it a contextual bandit.</li>
<li>The <b>reference model</b> is the frozen starting model; the <b>KL penalty</b> keeps the policy near it; the optimum is π* ∝ π<sub>ref</sub> exp(r/β).</li>
<li><b>LoRA</b> trains a low-rank update; disabling it recovers the reference model for free.</li>
</ol></div>

## Checkpoint: now you can decode this

<div class="overheard"><span class="oh-k">Overheard at the reading group</span><p class="oh-q">“<b data-t="pretraining">Pre-training</b> gives you the knowledge; <b data-t="sft">SFT</b> gives you the format. Everything after that — <b data-t="post-training">post-training</b> proper — treats <b data-t="llm-policy">the LLM as a policy</b> in a <b data-t="token-mdp">token-level MDP</b> with a single <b data-t="sequence-reward">sequence-level reward</b>. Keep a frozen <b data-t="reference-model">reference model</b>, add a <b data-t="kl-penalty">KL penalty</b>, and do it all with <b data-t="lora">LoRA</b> so the reference is just the adapter switched off.”</p><span class="oh-who">— an ML engineer, onboarding a new teammate to the post-training team</span></div>

## Key Takeaways

- Pre-training (next-token prediction) supplies knowledge and nearly all the compute; SFT (behaviour cloning on demonstrations) supplies format and instruction following.
- Post-training with feedback is RL: the model samples answers, they are scored, the policy gradient raises the probability of better ones.
- Generation is a token-level MDP with trivial dynamics and a sparse, end-of-answer reward; it is often treated as a contextual bandit.
- The KL penalty to a frozen reference model limits drift and reward exploitation; its optimum is the reference reweighted by exp(r/β).
- LoRA makes RL on small models practical on one GPU, and makes the reference model free.

## Check Yourself

<details class="check"><summary>In the token-level MDP, what are the state, action and transition?</summary><p>State: the prompt plus all tokens generated so far. Action: the next token. Transition: deterministic — the chosen token is appended to the state.</p></details>
<details class="check"><summary>Why is SFT alone not enough?</summary><p>It can only imitate its demonstrations, never learns from its own mistakes (distribution shift), and requires someone to write ideal answers — while judging answers is often far easier than writing them.</p></details>
<details class="check"><summary>What happens to π* as β → 0 and as β → ∞?</summary><p>As β → 0, all probability goes to the highest-reward answer (pure reward maximisation). As β → ∞, π* → π<sub>ref</sub> (no change).</p></details>
<details class="check"><summary>Why does LoRA make the reference model free?</summary><p>The base weights are frozen and the policy is base + low-rank adapter. Disabling the adapter gives back exactly the base (reference) model, with no second copy in memory.</p></details>

<div class="bridge"><span class="bk">Where this goes next</span>The objective needs a reward r(x, y). For “be helpful and harmless” nobody can write that function down. Step 18 learns it from human comparisons — RLHF — and then shows how DPO skips the reward model altogether.</div>

## References

| Source | Author / Org, Year | Link | What this step takes from it |
|---|---|---|---|
| Language Models are Few-Shot Learners (GPT-3) | Brown et al. / OpenAI, 2020 | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) | Pre-trained base models |
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. / OpenAI, 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | SFT → reward model → PPO; per-token KL penalty; dataset sizes |
| Fine-Tuning Language Models from Human Preferences | Ziegler et al. / OpenAI, 2019 | [arXiv:1909.08593](https://arxiv.org/abs/1909.08593) | The KL-penalised RL objective for language models |
| Qwen2.5 Technical Report | Qwen Team, 2024 | [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) | Pre-training scale; the Qwen2.5 models used in this guide |
| The Llama 3 Herd of Models | Llama Team / Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Pre-training scale; a production post-training pipeline |
| Tülu 3: Pushing Frontiers in Open Language Model Post-Training | Lambert et al. / AI2, 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | An open SFT → DPO → RLVR recipe |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., 2021 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | LoRA |
| PEFT | Hugging Face, 2024 | [github.com/huggingface/peft](https://github.com/huggingface/peft) | `LoraConfig`, `get_peft_model`, `disable_adapter` |
| Transformers | Hugging Face, 2024 | [github.com/huggingface/transformers](https://github.com/huggingface/transformers) | Model loading, chat templates, generation |
| A General Theoretical Paradigm to Understand Learning from Human Preferences | Azar et al., 2023 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) | The closed-form KL-regularised optimum (also derived in the DPO paper) |
| LLM training (this guide, Chapter 14) | divine-benevolence, 2026 | [Chapter 14](14_llm_training.md) | The same ideas at reference depth |
