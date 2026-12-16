"""Prose for the entry 05 page. Numbers are filled in on the page from results/summary.json
(elements with data-k), so the text and the data can't drift apart."""

DESCRIPTION = ("Toy Model Zoo, entry 05: a small ReLU network learns the XOR of a few hidden bits. "
               "Solve times cluster across seeds, the weights move before the loss does, and odd numbers of bits are harder for a symmetry reason.")

LEDE = ("Give a network a row of random bits and ask for the XOR of three of them, without saying which three. "
        "The loss sits at chance for thousands of steps, then the problem is solved almost at once. "
        "Is the network searching blindly until it gets lucky, or making progress the loss can't see?")

FACTS = [("n_runs", "training runs"), ("cv_range", "spread of solve times, sd ÷ mean"),
         ("slope", "growth exponent in n, k = 3"), ("lead", "weights signal before the solve")]

EXTRA_JS = r"""
window.EXTRA_K = (() => {
  const k3 = D.table.filter(r => r.k === 3 && r.lead_frac_median != null);
  const leads = k3.map(r => r.lead_frac_median).sort((a, b) => a - b);
  const med = leads.length ? leads[Math.floor(leads.length / 2)] : null;
  const nmax = Math.max(...D.table.filter(r => r.k === 3).map(r => r.n));
  const choose3 = n => n * (n - 1) * (n - 2) / 6;
  const kx = (k, b) => (D.kexp || []).find(r => r.k === k && (b ? r.bias_init : !r.bias_init));
  const m = r => r && r.median != null ? Number(r.median).toLocaleString("en-US") : "—";
  return { lead: med == null ? "—" : `${Math.round(100 * med)}% earlier`, nmax, triples: choose3(nmax).toLocaleString("en-US"),
           k3z: m(kx(3, 0)), k4z: m(kx(4, 0)), k5z: m(kx(5, 0)), k6z: m(kx(6, 0)),
           k3b: m(kx(3, 1)), k4b: m(kx(4, 1)), k5b: m(kx(5, 1)), k6b: m(kx(6, 1)) };
})();
"""

BODY = r"""
<section>
  <p class="eyebrow">1 · The task</p>
  <h2>No partial credit</h2>
  <div class="col">
    <p>Each input is a row of n bits, each +1 or −1 at random. The label is the product of the bits at k hidden positions, which is the XOR of those bits. Any single bit, and any pair of bits, is completely uncorrelated with the label: only all k together determine it. So there is no gradual signal from a partly right answer, and with n = <span data-k="nmax"></span> and k = 3 there are <span data-k="triples"></span> possible triples to choose from.</p>
    <p>The model is a two-layer ReLU network with <span data-k="width"></span> hidden units, trained with plain SGD on a fresh batch of <span data-k="batch"></span> random inputs every step (learning rate <span data-k="lr"></span>). A run counts as solved once accuracy on 4,000 held-out inputs reaches 99%.</p>
  </div>
  <div class="fig">
    <div class="controls"><label>Input bits</label><div class="chips" id="nChips"></div></div>
    <div id="curvePlot" class="plot" style="height:380px"></div>
  </div>
  <p class="cap" id="curveCap"></p>
  <p class="cap">The top panel tracks the share of first-layer weight that sits on the hidden bits, shown as how many noise standard deviations it has moved above its level in the first 30% of the run (clipped at 40). The dashed line at 4 is the threshold used in section 3. It crosses well before test accuracy, in the bottom panel, moves.</p>
</section>

<section>
  <p class="eyebrow">2 · Luck or progress?</p>
  <h2>Solve times cluster, so it isn't a lottery</h2>
  <div class="col">
    <p>If learning were a blind search, with the same small chance of stumbling on the answer at every step, solve times across seeds would be spread like an exponential distribution: the standard deviation about as large as the mean. Across ten seeds at each n, the ratio here ranges from <span data-k="cv_range"></span>. Runs finish in a fairly narrow window, which is what you expect if every run moves steadily toward the answer at a similar rate.</p>
    <p>That matches the main claim of Barak et al. (2022): SGD on sparse parity is not stumbling in the dark but steadily amplifying a small, consistent signal in the gradient.</p>
  </div>
  <div class="fig"><div id="cvPlot" class="plot" style="height:280px"></div></div>
  <p class="cap">Coefficient of variation (standard deviation ÷ mean) of the steps to solve, across 10 seeds per n, k = 3. The dashed line marks the value a memoryless search would give.</p>
</section>

<section>
  <p class="eyebrow">3 · Seeing it early</p>
  <h2>The weights move before the loss does</h2>
  <div class="col">
    <p>If progress is steady, something inside the network should change before the loss. The simplest candidate is where the first-layer weights point: as the network homes in on the hidden bits, more of its weight should sit on them. This measure rises clearly above its starting level well before the solve, typically <span data-k="lead"></span> than test accuracy moves, measured as a share of each run's solve time.</p>
    <p>It does not rise from step 0. In the first part of the plateau the change is smaller than the noise from random initialization, so a measure this simple cannot see it. Barak et al. argue the underlying signal is there from the start but tiny; detecting it that early takes a finer instrument than total weight on the hidden bits.</p>
  </div>
  <div class="tbl"><table>
    <thead><tr><th>n</th><th>Runs where the weights rose first</th><th>How much earlier (median, share of solve time)</th></tr></thead>
    <tbody id="leadRows"></tbody>
  </table></div>
  <p class="cap">"Rose first" means the measure went more than 4 noise standard deviations above its level in the first 30% of the run and stayed there until the solve.</p>
</section>

<section>
  <p class="eyebrow">4 · Cost</p>
  <h2>How solve time grows with the number of bits</h2>
  <div class="col">
    <p>Over n = 20 to <span data-k="nmax"></span>, the median steps to solve grow roughly as n to the power <span data-k="slope"></span>. That is far gentler than the n<sup>k</sup> growth that worst-case theory points to for large n. The theory is about how the cost must scale eventually, while at this size the width of the network and constant factors still dominate. The exponent describes this range only.</p>
  </div>
  <div class="fig"><div id="scalePlot" class="plot"></div></div>
  <p class="cap">Each dot is one seed; the line joins the medians. Both axes are logarithmic, so a straight line means a power law.</p>
</section>

<section>
  <p class="eyebrow">5 · An unexpected result</p>
  <h2>Three hidden bits were slower than four</h2>
  <div class="col">
    <p>More hidden bits should mean a harder problem, but with all initial biases at zero, k = 3 took a median of <span data-k="k3z"></span> steps at n = 30 while k = 4 took <span data-k="k4z"></span>. k = 5 (<span data-k="k5z"></span>) was nearly as slow as k = 6 (<span data-k="k6z"></span>). Odd numbers of hidden bits were paying a penalty.</p>
    <p>There is a symmetry reason. With zero bias, a ReLU unit computes relu(w·x) = (w·x)/2 + |w·x|/2. Flip the sign of every input bit and the first part flips while the second stays the same. A parity of an odd number of bits flips too, so it averages to zero against the second part, and against the first part as well, since no linear function carries information about a product of two or more bits. For odd k, every hidden unit starts out exactly uncorrelated with the label and the first-layer weights get no direct gradient signal. Learning has to wait for the biases to move off zero and break the symmetry. Even k has no such problem.</p>
    <p>That makes a prediction: start the biases at random values instead of zero, and odd k should speed up while even k stays about the same. It does. With random initial biases, k = 3 drops to <span data-k="k3b"></span> steps and k = 5 to <span data-k="k5b"></span>, while k = 4 (<span data-k="k4b"></span>) and k = 6 (<span data-k="k6b"></span>) barely move, and difficulty now rises steadily with k.</p>
  </div>
  <div class="fig"><div id="kPlot" class="plot" style="height:300px"></div></div>
  <div class="tbl"><table>
    <thead><tr><th>k</th><th></th><th>All-zero initial biases</th><th>Random initial biases (sd 0.5)</th></tr></thead>
    <tbody id="kRows"></tbody>
  </table></div>
  <p class="cap">Median steps to solve at n = 30 with interquartile range in brackets, 10 seeds per cell, accuracy checked every 50 steps. Same seeds and hidden positions in both columns; only the initial biases differ.</p>
</section>

<section>
  <p class="eyebrow">Setup and limits</p>
  <h2>How this was run</h2>
  <div class="tbl"><table><tbody>
    <tr><th>Task</th><td>x ∈ {−1, +1}<sup>n</sup> uniform, label = product of x at k hidden positions; fresh samples every step</td></tr>
    <tr><th>Model</th><td>Two-layer ReLU network, <span data-k="width"></span> hidden units, first-layer biases initialized to zero unless stated</td></tr>
    <tr><th>Training</th><td>SGD, learning rate <span data-k="lr"></span>, batch <span data-k="batch"></span>, soft-margin (logistic) loss, no weight decay</td></tr>
    <tr><th>Solved</th><td>Accuracy ≥ 99% on a fixed set of 4,000 inputs, checked every 250 steps (every 50 for the k experiment)</td></tr>
    <tr><th>Seeds</th><td>10 per setting; the hidden positions differ by seed</td></tr>
    <tr><th>Compute</th><td><span data-k="cpu"></span> CPU-minutes in total</td></tr>
  </tbody></table></div>
  <p class="col"><b>Limits.</b> Solve times are measured at the checking interval, so they are rounded up to it. The weight-share measure is one simple choice; a more sensitive one could show progress earlier. All runs use one width, learning rate and batch size, and those all affect how long the plateau lasts.</p>
  <pre class="code">cd entries/05-sparse-parity
python train.py                                         # k = 3, n = 20..70, 10 seeds
python train.py --ns 80 100                             # larger n
python train.py --ns 30 --ks 2 3 4 5 6 --eval_every 50 --cap 200000 --out runs_k
python train.py --ns 30 --ks 2 3 4 5 6 --eval_every 50 --cap 200000 --bias_init 0.5 --out runs_k
python analyze.py &amp;&amp; python build_page.py</pre>
</section>
"""

REFERENCES = ("References: Barak, Edelman, Goel, Kakade, Malach &amp; Zhang (2022), Hidden progress in deep learning: "
              "SGD learns parities near the computational limit.")
