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
  const fv = S.map(s => s.total_fve), ab = S.map(s => s.ablate_key_acc);
  const rng = (xs, f) => xs.length ? (Math.min(...xs) === Math.max(...xs) ? f(Math.min(...xs)) : `${f(Math.min(...xs))}–${f(Math.max(...xs))}`) : "—";
  return { gen_range: rng(tg, x => x.toLocaleString("en-US")), fve_range: rng(fv, x => (100 * x).toFixed(1) + "%"),
           abl: rng(ab, x => (100 * x).toFixed(1) + "%") };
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

<!--RESULTS-->

<section>
  <p class="eyebrow">Setup and limits</p>
  <h2>How this was run</h2>
  <div class="tbl"><table><tbody>
    <tr><th>Task</th><td>a · b for a, b ∈ S<sub>5</sub>, (a·b)(i) = a(b(i)); 40% of the 14,400 pairs for training</td></tr>
    <tr><th>Model</th><td>Left and right embeddings (256 each), concatenated, ReLU layer of 128, unembedding to 120 logits</td></tr>
    <tr><th>Training</th><td>Full-batch AdamW, lr 1e-3, weight decay 1.0, β = (0.9, 0.98); 5,000 more epochs after test accuracy reaches 99% (at most 160,000)</td></tr>
    <tr><th>Seeds</th><td><span data-k="n_seeds"></span>, each with its own data split and initialization</td></tr>
    <tr><th>Key irreps</th><td>Those explaining at least 5% of the centered logit variance</td></tr>
  </tbody></table></div>
  <p class="col"><b>Limits.</b> The irrep decomposition uses characters only, so it measures how much of each representation a weight matrix contains, not the exact basis the network chose inside it. Three seeds show whether seeds can differ, not how often each choice occurs.</p>
  <pre class="code">cd entries/04-s5-composition
python train.py       # 3 seeds
python analyze.py     # results/summary.json + s5.png
python build_page.py</pre>
</section>
"""

REFERENCES = ("References: Chughtai, Chan &amp; Nanda (2023), A toy model of universality: reverse engineering how networks learn group operations.")
