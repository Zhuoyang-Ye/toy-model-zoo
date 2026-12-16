"""Prose for the entry 04 page. Result statements are written after reading results/summary.json;
numbers on the page come from the data (data-k elements)."""

DESCRIPTION = ("Toy Model Zoo, entry 04: a small MLP learns to compose permutations of five objects. "
               "Its weights and logits are decomposed with the character table of S5 to see which matrix representations it learned.")

LEDE = ("Composing permutations depends on the order, so the circle trick from modular addition can't work as it is. "
        "Representation theory offers the replacement: turn each permutation into a matrix, multiply the matrices, and read off the trace. "
        "Does a small network discover that, and do different seeds pick the same matrices?")

FACTS = [("n_seeds", "seeds"), ("gen_range", "epoch test acc reached 99%"),
         ("fve_range", "logit variance explained by characters"), ("abl", "test accuracy, key irreps removed")]

EXTRA_JS = r"""
window.EXTRA_K = (() => {
  const S = D.seeds;
  const tg = S.map(s => s.t_gen).filter(x => x != null);
  const rng = (xs, f) => xs.length ? (f(Math.min(...xs)) === f(Math.max(...xs)) ? f(Math.min(...xs)) : `${f(Math.min(...xs))} to ${f(Math.max(...xs))}`) : "—";
  const P = x => (100 * x).toFixed(1) + "%";
  const singles = S.flatMap(s => s.key_idx.map(r => s.ablate_single_acc[r - 1]));
  return { gen_range: rng(tg, x => x.toLocaleString("en-US")), fve_range: rng(S.map(s => s.total_fve), P),
           any_range: rng(S.map(s => s.fve_any_function), P), abl: rng(S.map(s => s.ablate_key_acc), P),
           abl_others: rng(S.map(s => s.ablate_others_acc).filter(x => x != null), P),
           worst_single: singles.length ? P(Math.min(...singles)) : "—",
           f_e: Math.round(S.reduce((t, s) => t + s.f_identity, 0) / S.length),
           f_next: Math.round(S.reduce((t, s) => t + s.f_next, 0) / S.length),
           restr_max: (x => x >= 0.01 ? x.toFixed(3) : x.toPrecision(2))(Math.max(...S.map(s => s.restricted_loss_all))) };
})();
"""

BODY = r"""
<section>
  <p class="eyebrow">1 · The task</p>
  <h2>A group where order matters</h2>
  <div class="col">
    <p>S<sub>5</sub> is the group of all 120 ways to rearrange five objects. The network sees two rearrangements a and b and has to output their composition a·b, one of 120 answers, for all 14,400 ordered pairs after training on 40% of them. Unlike addition mod p, a·b and b·a are usually different.</p>
    <p>The model follows Chughtai, Chan &amp; Nanda (2023): separate embeddings for the left and right input, concatenated, one ReLU layer of 128 units, and an unembedding back to the 120 elements, trained full-batch with AdamW and weight decay 1.0.</p>
  </div>
</section>

<section>
  <p class="eyebrow">2 · The algorithm to look for</p>
  <h2>Multiply matrices, read off a trace</h2>
  <div class="col">
    <p>A representation of the group assigns each element a matrix so that composing elements means multiplying their matrices. S<sub>5</sub> has seven irreducible representations, of sizes 1, 1, 4, 4, 5, 5 and 6, and every representation is built from these. The trace of an element's matrix is its character, and characters only depend on the element's cycle type.</p>
    <p>Chughtai et al. describe an algorithm any network could use, for any finite group: embed a and b as the matrices ρ(a) and ρ(b), multiply them, and score each candidate answer c by the trace of ρ(a)ρ(b)ρ(c)<sup>−1</sup>, which is the character χ<sub>ρ</sub>(a b c<sup>−1</sup>). That trace is largest exactly when c = a b, because then the product is the identity matrix. For modular addition, the one-dimensional representations are the rotations of entry 01's clock.</p>
  </div>
  <div class="eq">logit(c) ≈ Σ<sub>ρ</sub> w<sub>ρ</sub> · χ<sub>ρ</sub>(a · b · c<sup>−1</sup>)</div>
  <div class="col"><p>Because characters of different irreps are orthogonal, the share of the logits each irrep explains can be measured separately and added up. The same characters split any weight matrix into seven parts, one per irrep. A random matrix puts d²/120 of its weight on an irrep of dimension d, so a learned preference stands out against that baseline.</p></div>
  <!--CHARTABLE-->
  <p class="cap">Character table of S<sub>5</sub>. Columns are cycle types (for example 3·2 is a 3-cycle times a disjoint swap); each entry is the trace of that irrep's matrix for any element of the class. The code checks that the rows are orthonormal.</p>
</section>

<section>
  <p class="eyebrow">3 · What each network learned</p>
  <h2>Same algorithm, different building blocks</h2>
  <div class="col">
    <p>All <span data-k="n_seeds"></span> networks learned the task perfectly, after a long wait: test accuracy reached 99% at epoch <span data-k="gen_range"></span>, against epoch 400 for the training set. Each one builds its logits from a small set of irreps, but not the same set:</p>
    <ul id="seedList"></ul>
    <p>This is the universality question in miniature. The algorithm is the same across seeds, composing representations and reading off characters, but which representations a network uses depends on its initialization, as Chughtai et al. also found.</p>
  </div>
  <div class="fig"><div id="fvePlot" class="plot" style="height:300px"></div></div>
  <p class="cap">Share of each network's centered logit variance explained by each irrep's character term χ<sub>ρ</sub>(a · b · c<sup>−1</sup>). The trivial irrep is left out because centering removes it.</p>
  <div class="fig">
    <div class="controls"><label>Network</label><div class="chips" id="seedChips"></div></div>
    <div id="energyPlot" class="plot" style="height:300px"></div>
  </div>
  <p class="cap" id="seedCap"></p>
  <p class="cap">The weights agree with the logits: the irreps a network uses hold far more than their chance share (gray marks, d²/120) of its embedding and unembedding weight.</p>
</section>

<section>
  <p class="eyebrow">4 · Breaking it</p>
  <h2>Every key irrep can be spared, but not all of them</h2>
  <div class="col">
    <p>The causal test deletes irreps from both embeddings and re-runs the network on the held-out pairs. Deleting all of a network's key irreps drops it to <span data-k="abl"></span> test accuracy (chance is 0.8%). Deleting every other irrep leaves it at <span data-k="abl_others"></span>.</p>
    <p>Deleting any single key irrep costs surprisingly little: the worst case leaves <span data-k="worst_single"></span>. The networks keep partly redundant copies of the computation in different representations, each able to carry most of the task alone. Entry 03 found something similar for modular addition, where models mixed two algorithms.</p>
  </div>
  <div class="tbl"><table>
    <thead><tr><th>Network</th><th>Train ≥ 99%</th><th>Test ≥ 99%</th><th>Key irreps</th><th>Logit variance explained</th><th>Test acc</th><th>Key irreps deleted</th><th>All others deleted</th></tr></thead>
    <tbody id="seedRows"></tbody>
  </table></div>
  <div class="tbl"><table>
    <thead><tr><th>Network</th><th>sign</th><th>standard</th><th>standard × sign</th><th>5d (3,2)</th><th>5d (2,2,1)</th><th>6d (3,1,1)</th></tr></thead>
    <tbody id="singleRows"></tbody>
  </table></div>
  <p class="cap">Second table: test accuracy after deleting one irrep at a time from both embeddings. Bold marks the network's key irreps.</p>
</section>

<section>
  <p class="eyebrow">5 · How complete the explanation is</p>
  <h2>About half the logits follow the group; the rest never matters</h2>
  <div class="col">
    <p>The character terms explain <span data-k="fve_range"></span> of each network's centered logit variance. The paper's main run reached 84.8%, so these networks follow the algorithm less completely. One difference is that this model's hidden layer has a bias term and theirs does not; they also trained for 250,000 epochs.</p>
    <p>A broader test asks how much of the logits is any function at all of the group element a · b · c<sup>−1</sup>, not just its trace. <span id="anySentence"></span> Whatever is left does not depend on a · b · c<sup>−1</sup> at all: it is input-specific variation among the wrong answers. It never decides the output. Averaged over inputs, the correct answer's logit is about <span data-k="f_e"></span> while the strongest wrong answer's is about <span data-k="f_next"></span>, and keeping only the key irreps' character terms still gives a loss of at most <span data-k="restr_max"></span>.</p>
  </div>
  <div class="tbl"><table>
    <thead><tr><th>Network</th><th>Character (trace) terms</th><th>Any function of a · b · c<sup>−1</sup></th><th>Correct-answer logit</th><th>Strongest wrong answer</th></tr></thead>
    <tbody id="fitRows"></tbody>
  </table></div>
  <p class="cap">Share of centered logit variance explained, and the average logit given to the correct answer and to the highest-scoring wrong answer, as a function of a · b · c<sup>−1</sup>.</p>
</section>

<section>
  <p class="eyebrow">6 · Watching it form</p>
  <h2>Grokking again, over a far longer plateau</h2>
  <div class="col">
    <p>The same progress measures as entry 01 show the same three phases, much slower. The training set is memorized within a few hundred epochs. Through the long plateau, the restricted loss (logits reduced to the key irreps' character terms) keeps falling while test accuracy stays near zero: the algorithm is being built underneath the memorization. Then test loss collapses, and the excluded loss (those terms removed) rises as weight decay strips out the memorized lookup.</p>
  </div>
  <div class="fig"><div id="progPlot" class="plot" style="height:340px"></div></div>
  <p class="cap">Progress measures for the network selected above, from saved checkpoints. Restricted loss is over all 14,400 pairs; excluded loss over the training pairs.</p>
</section>

<section>
  <p class="eyebrow">Setup and limits</p>
  <h2>How this was run</h2>
  <div class="tbl"><table><tbody>
    <tr><th>Task</th><td>a · b for a, b ∈ S<sub>5</sub>, (a·b)(i) = a(b(i)); 40% of the 14,400 pairs for training</td></tr>
    <tr><th>Model</th><td>Left and right embeddings (256 each), concatenated, ReLU layer of 128, unembedding to 120 logits</td></tr>
    <tr><th>Training</th><td>Full-batch AdamW, lr 1e-3, weight decay 1.0, β = (0.9, 0.98); 5,000 more epochs after test accuracy reaches 99% (at most 160,000)</td></tr>
    <tr><th>Continuation</th><td>Runs first stopped 5,000 epochs after test accuracy reached 99% (seed 2 instead hit the 160,000-epoch cap at 98.8%). Because the logits were still being cleaned up, each was continued to 25,000 epochs after it passed 99%, matching the length of the paper's cleanup phase. The optimizer's running averages had not been saved, so they were rebuilt over 1,000 steps without moving the weights; the training curves continue smoothly across the join.</td></tr>
    <tr><th>Seeds</th><td><span data-k="n_seeds"></span>, each with its own data split and initialization</td></tr>
    <tr><th>Key irreps</th><td>Those explaining at least 1% of the centered logit variance</td></tr>
  </tbody></table></div>
  <p class="col"><b>Limits.</b> The irrep decomposition uses characters only, so it measures how much of each representation a weight matrix contains, not the exact basis the network chose inside it. Three seeds show whether seeds can differ, not how often each choice occurs.</p>
  <pre class="code">cd entries/04-s5-composition
python train.py       # 3 seeds
python analyze.py     # results/summary.json + s5.png
python build_page.py</pre>
</section>
"""

REFERENCES = ("References: Chughtai, Chan &amp; Nanda (2023), A toy model of universality: reverse engineering how networks learn group operations.")
