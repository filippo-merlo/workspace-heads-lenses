# workspace-heads-lenses: executable plan

Status: plan agreed on 2026-12-07. Stages 0 to 4 were run on 2026-12-07. The paper draft (Stage 5) was finished on 2026-12-08, in `paper/workspace_heads_lenses.tex`.

## 1. Goal

We fit six lenses on Qwen3.5-9B. We then test how well each lens reads single heads and how well it edits single heads. We read and edit only heads. A lens fitted on the residual stream is applied to each head's write. We never read the residual stream itself as a result.

The project answers three questions:

- Q1. Does the point where a lens is fitted change how well it reads and edits heads? We fit each Jacobian lens once at the block output and once before the block's MLP. Everything else is held equal.
- Q2. Do the LRP rules of the R-lens help at heads, and do they help in the same way at both fit points?
- Q3. Do the expert weights of the J++ lens help at heads, once the lens is fitted as its authors fit it?

The project is new and self-contained. It lives in `/project/fmerlo/workspace-heads-lenses`. It holds the code for fitting and evaluating, the result records, and a paper written for publication.

- No code is imported from `head_level_jlens`. Code from that project may be copied in only after it is read, cleaned and covered by tests in the new repository.
- The paper does not cite or mention the Head-JLens paper. That paper is not published, and this project replaces it. Every method is described and justified as this project's own.

## 2. The six lenses

| Name | Backward pass | Fit point in block l | Extra step |
|---|---|---|---|
| J-post | plain gradient | block output, after the MLP | none |
| J-pre | plain gradient | residual stream after the token mixer is added, before the MLP norm | none |
| R-post | LRP rules | block output | none |
| R-pre | LRP rules | before the MLP | none |
| J++-post | LRP rules | block output | 8 experts per layer, mixed with weights learned on dev items |
| Logit | none | none, the final norm and unembedding are applied directly | none |

J-post, R-post and J++-post are the three lenses as their authors define them, fitted at the block output. J-pre and R-pre move the fit point to where a head's write enters the residual stream.

All Jacobian lenses come from two fit runs.

- **J run.** One plain backward pass per prompt records the gradient at both anchors of every block. This gives J-pre and J-post.
- **R run.** One LRP backward pass per prompt records the gradient at both anchors. The same gradients are summed in two ways:
  - over all positions, which gives R-pre and R-post;
  - at the post anchor only, by the cluster of each source position, which gives the 8 expert sums of J++-post.

So J-pre and J-post share the exact same prompts, positions and output rows. R-pre, R-post and the J++ experts also share them. The expert sums add about 7% to the cost of the R run, as the J++ authors report.

J++-post needs two more steps, both as in the J++ authors' code (`safety-research/jpp_lens`, commit `d7efc0d`):

- **Clusters.** For each layer, we take block-output activations on 1,000 WikiText-103 sequences. We scale each activation to unit length, subtract the mean, and project onto the top 64 principal components. We then run k-means with 8 clusters. This step needs only forward passes.
- **Weights.** For each layer, we learn one weight per expert on the dev items (Section 5.1). We use the authors' objective, which is computed on the residual stream readout of that layer, and their optimizer settings. Weights are learned once. They are then fixed and used to read and edit heads.

## 3. Model and heads

Facts from the local config (`/data/huggingface_cache/models--Qwen--Qwen3.5-9B`, snapshot `c202236`):

- 32 blocks, `d_model` 4096, vocabulary 248,320.
- 24 blocks use Gated DeltaNet and 8 use gated softmax attention. The attention blocks are 3, 7, 11 and so on up to 31. The model therefore repeats a group of three DeltaNet blocks and one attention block.
- Each DeltaNet block has 32 value heads of width 128, written back through `linear_attn.out_proj`.
- Each attention block has 16 query heads of width 256, written back through `self_attn.o_proj`.
- This gives 24 × 32 + 8 × 16 = 896 heads.
- The checkpoint class is `Qwen3_5ForConditionalGeneration`. We load only the text model.

**Head write.** A head's write is its slice of the output projection times its own output, `w = W_O[:, C_h] z_h`. This is a vector of width 4096. For an attention head, `z_h` is taken after the output gate. For a DeltaNet head, it is taken after the gated RMSNorm. The writes of a block's heads add up to the token mixer's output. Stage 1 checks this sum on the real model.

**Head readout.**
- A Jacobian lens reads a head in block l as `W_U (g ⊙ J_l w)`. Here `J_l` is the lens of block l at its fit point, and `g` is the final norm's gain.
- The Logit lens reads it as `W_U (g ⊙ w)`.

**What the paper says about the two head types.** The paper states the difference in a few sentences in the setup section. The two kinds of head differ in width and in where their output is taken. The fit does not differ. Every lens is fitted on the residual stream and never sees heads. The LRP rules use the plain gradient through both attention and DeltaNet, as the J++ authors do on their Qwen model. The head type matters only when we take a head's slice of the output projection. The method section stays general, and the numbers above go in the setup section.

**LRP scope on Qwen,** as in the J++ authors' table for their Qwen model:
- the LN rule on the residual-stream RMSNorms;
- the identity and half rules on the gated MLPs;
- the plain gradient through attention, Gated DeltaNet and all linear layers.

The fit and both experiments run the plain PyTorch DeltaNet code. On Qwen3.5-4B, the fused kernels of flash-linear-attention failed our accuracy checks.

## 4. Fit settings

- 64 WikiText-103 sequences of 128 tokens, as in the J++ post (Table 5). See D1.
- The first 16 positions and the final position of each sequence are skipped.
- Target: the output of the last block, before the final RMSNorm.
- Anchors: pre and post in every block. Block 31 has only a pre anchor, because its output is the target.
- Sums are kept in 32-bit floats.

## 5. Evaluation

### 5.1 Items and the dev/test split

- **Reading items.** The five sets of Gurnee et al. (2026): multihop, multilingual, typo, association and poetry. In multihop and multilingual, we keep only the items Qwen3.5-9B answers correctly, as both the J++ and R-lens authors do.
- **Split.** We split the reading items into dev and test with the J++ code's rule. Within each set, 20% of the items go to dev, using a fixed seed. The J++ weights are learned on dev items only. Every lens is scored on the test items only, so all six lenses are compared on the same items.
- **Editing items.** Verbal report and intermediate replacement, from Gurnee et al. Stage 0 checks that no editing prompt is also a dev item.
- Every run saves the answer for every item: the expected answer, the predicted answer, whether it is correct, and the full reply. Every report checks whether a run gave the same answer to all items.

### 5.2 Selection rule, the same for reading and editing

A head carries a concept when that concept ranks high in the head's own lens readout. Ranks are taken over the full vocabulary. An item's concept may have several candidate tokens, e.g. with and without a leading space. The best candidate counts.

Because each head is compared only with itself, the rule does not depend on head width or on the scale of a lens. Ties in rank are broken by the concept's score minus that head's mean score over the vocabulary, divided by that head's standard deviation.

### 5.3 Reading

- **Metric.** pass@1. An item is a hit when, at the item's readout position, at least one of the 896 heads ranks the intermediate first.
- **Average.** The mean over the five sets, each set weighted equally, on test items.
- **Chance.** We also score each item against the intermediate of another item from the same set. This gives the rate of hits that 896 heads produce by chance.
- The readout position is the one the J++ code uses. Stage 0 confirms it from the code.

### 5.4 Editing

One protocol for every lens. It follows Gurnee et al. and the J++ code where they apply, and differs only where heads require it.

1. **Band.** Blocks 8 to 23, the middle half of the model.
   - The band is fixed before any result, so no lens shapes it.
   - It holds four whole groups of three DeltaNet blocks and one attention block, so its mix of head types matches the whole model. That gives 448 heads: 384 DeltaNet and 64 attention.
   - Like Gurnee et al. and the J++ code, it leaves out the early blocks and the final blocks.
2. **Heads.** The 64 heads in the band whose readout ranks the source concept highest, by the rule of Section 5.2. The readout is taken at the final prompt token. The source concept is the one the model currently uses, e.g. the true intermediate.
3. **Edit.** The coordinate swap of Gurnee et al., with the swapped coordinates clamped to their clean-pass values. It is applied in each chosen head's own coordinates, along the lens directions `W_O[:, C_h]ᵀ J_lᵀ (g ⊙ w_c)` of the two concepts.
   - Applied at every position except position 0, as in the J++ code.
   - Strength α = 1 for every lens. We do not pick a best strength for each lens.
4. **Success.** The target answer becomes the model's top word. Trials where the clean answer is not already the top word are left out, as in the J++ code.
5. **Controls,** both from the J++ code, at the same heads:
   - swapping the answer itself, which shows whether the edit can work at all;
   - swapping toward an unrelated token, which shows the chance rate.
6. **Edit size.** The mean edit norm is recorded for every lens and task.

### 5.5 Reporting

- **Main table.** One row per lens. Columns:
  - reading pass@1;
  - reading chance;
  - verbal report success, as a count out of n;
  - intermediate replacement success, as a count out of n;
  - mean edit norm.
- **Figure 1.** Reading pass@1 of the best head in each block, for each lens.
- **Figure 2.** Editing success against the number of heads, 8, 16, 32, 64 and 128, at α = 1, for each lens.
- **Appendix:**
  - reading per set;
  - editing at α = 2;
  - DeltaNet heads and attention heads apart;
  - the J++ weights learned on four more dev/test splits, because the last study found the J++ gain depended on the split.
- **Fit check.** We read the residual stream with J-post, R-post and J++-post, with the J++ authors' metric. That metric is recall@10 at seven equally spaced layers with Readout Filtering. Their numbers for Qwen3.5-9B are J 34.2, R 37.5 and J++ 55.0. If ours are far from these, we stop and find the cause. The check goes in the setup section in one sentence. It is not a result.

## 6. Repository layout

```
workspace-heads-lenses/
  README.md            what the project is, install, how to fit and evaluate
  pyproject.toml       uv, pinned versions
  src/whlens/
    model.py           load the text model, find blocks, anchors and heads
    heads.py           head slices and head writes, for both block types
    lrp.py             the three LRP rules, forward unchanged
    fit.py             one backward pass, many anchors, pooled and expert sums
    jpp.py             clustering and expert weights
    lenses.py          load and apply the six lenses to head writes
    items.py           item sets, correctness filter, dev/test split, hashes
    select.py          the rank rule of Section 5.2
    read.py            reading
    edit.py            the swap, the band and the controls
    report.py          tables and figures from the saved records
  scripts/             one entry point per stage
  tests/               a tiny random Qwen3.5 model for every numerical check
  data/                items with source and SHA-256
  results/             records and reports, one folder per experiment
  paper/               workspace_heads_lenses.tex, figures, bib
```

The package name `whlens` is a proposal.

## 7. Stages and gates

Each stage ends with a short report in chat and a commit. A stage with GPU work starts only after the user says yes to that stage. GPU commands set `CUDA_DEVICE_ORDER=PCI_BUS_ID`. GPU 4 is broken and is never used.

### Stage 0. Design (no GPU)

1. Reread Gurnee et al. (2026), the J++ post and the R-lens post. Use the LessWrong GraphQL API for the two posts. Write a table of each protocol with section anchors.
2. Read the J++ code at commit `d7efc0d` for the details the posts leave out. These include the readout position, the weight objective and the swap. Settings found only in code are written as our own design choices.
3. Check for overlap between editing prompts and reading items.
4. Write `paper/design.tex` with the questions, lenses, Qwen setup, both experiments and the open decisions.
5. Gate: the user approves the design.

### Stage 1. Code and checks (CPU, then a few GPU minutes)

1. Build the package and tests on the tiny model. The tests check:
   - head writes add up to the token mixer output;
   - the LRP forward pass equals the plain forward pass;
   - the fit with many anchors equals separate fits with one anchor each;
   - the pooled sum of the experts equals R-post;
   - the 64-prompt fit is the same whatever the shard split;
   - the rank rule picks DeltaNet heads at their base rate (768 of 896) for random concepts. This check is also run on the real model in step 2.
2. On Qwen3.5-9B: the head-sum check on 4 prompts, the base-rate check, and a timing pilot of 2 prompts for each fit run.
3. Gate: report the measured cost and the total GPU-hours, and get a yes for Stage 2.

### Stage 2. Fit (GPU)

1. Fit the clusters for J++-post (forward passes only).
2. Run the J fit and the R fit, sharded across free GPUs, in the background.
3. Merge the shards. Check for NaNs, and check that one shard gives the same result when run twice.
4. The cost is unknown until the pilot. On Qwen3.5-4B a 64-prompt fit took about 1.5 GPU-hours. Qwen3.5-9B has a wider residual stream, so expect a few times more.

### Stage 3. Items, weights and the fit check

1. Filter the items by correctness on Qwen3.5-9B, save every answer, and make the dev/test split.
2. Learn the J++ weights on the dev items.
3. Run the fit check against the J++ post.
4. Gate: report how the numbers compare before moving on.

### Stage 4. Reading and editing (GPU)

### Stage 5. Paper (see Section 8)

## 8. Writing the paper

The paper is `paper/workspace_heads_lenses.tex`, built with Tectonic through `~/.local/bin/tex-keep-notes`. It must read as a finished publication and stand on its own.

Writing uses these skills, in this order, for every section:

1. `research-integrity` while drafting. Every claim gets its evidence:
   - a number comes from the run record that produced it;
   - a citation comes from text read this session, with a section anchor;
   - a setting found only in someone's code is written as our design;
   - nothing is called new because a search found nothing.
2. `plain-writing` for the first pass on wording. This means everyday words, complete sentences, no dashes, and no jargon left unexplained.
3. `reader-expectations-prose` (Gopen and Swan) for the second pass. Each sentence puts known information first and the new point at the end, and the subject and verb stay close.
4. `scientific-coding` for all code that produces numbers in the paper.

House rules for the text:

- The abstract says what each experiment tests and what it finds, in words, with no numbers. It ends on the main finding, not on a caveat.
- The method section has no model-specific numbers. Those go in the setup.
- Results prose gives patterns in words and does not repeat numbers that are in the tables.
- The conclusion is short. Caveats go in a Limitations section.
- Explanations stay at the level of detail of Gurnee et al. and give no derivations they do not give.
- Tables and figures are made by `report.py` from saved records, never copied by hand.
- Each section is shown to the user in full in chat before it goes into the file.
- The paper cites studies, not code. Repository links go only in a Data availability section.

## 9. Decisions

Agreed on 2026-12-07:

- Only heads are read and edited. Residual readouts appear only as the fit check.
- One reading metric (pass@1, best head, full vocabulary) and one editing protocol (Section 5.4).
- The same rank rule chooses heads for reading and editing.
- J++ is included at the block output only.
- The paper does not cite the Head-JLens paper.
- The difference between DeltaNet and attention heads is stated briefly, together with the fact that it does not change the fit.

Decided on 2026-12-07:

- D1. Fit data: 64 WikiText-103 sequences of 128 tokens, as the J++ authors use.
- D2. Statistics: none. Results are reported as counts out of n and as rates, with no intervals and no tests. The J++ and R-lens posts report their tables the same way. The Limitations section states the number of items and trials, so readers can judge small differences. The four extra J++ splits in the appendix show how much one result moves with the choice of dev items.
- D3. Edit size: the edit norm is reported next to every success rate. An extra run with equal edit norms is added only if the norms differ a lot between lenses.
- D4. Hosting: a new private GitHub repository from Stage 0 on. The lenses go to Hugging Face only when the paper is done.
- D5. Name: `workspace-heads-lenses`.

## 10. Sources read on 2026-12-07

- Ayonrinde and Lindsey (2026), J++ Lens, LessWrong `nc9dHfcB22JdMzGbr`. Read: Experimental Setup, Table 1, Table 3, Appendix G, Appendix I.
- Blank, Bhatia and Nanda (2026), R-lens, LessWrong `nv8oedrnLXKRzNEL9`. Read: Methods, Evals, Metrics, and the ablation and probe sections.
- Gurnee et al. (2026), Transformer Circuits. Read on the coordinate swap, the swap experiments at all positions over the workspace range, and the two-hop swap success measure. Stage 0 rereads Appendix A.6.
- J++ code, `safety-research/jpp_lens` at `d7efc0d`. Read:
  - `causal_evals/probe_swap.py` and `runner.py`, for the swap at the readout layers, every position except 0, the scales and the two controls;
  - `workspace_lens/config.py`;
  - `readout_eval_items.py`, for the 20% dev split by set.
