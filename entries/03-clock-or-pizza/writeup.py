"""Prose for the entry 03 page. Numbers on the page come from results/summary.json (data-k elements);
statements about the results were written after reading that file."""

DESCRIPTION = ("Toy Model Zoo, entry 03: the same modular-addition task can be solved by two different circuits, "
               "the clock and the pizza. Turning a small transformer's attention up from zero moves it from one toward the other, gradually.")

LEDE = ("Modular addition has more than one good algorithm. Entry 01's model used the clock: turn each number into an angle and add the angles. "
        "Zhong et al. (2023) found models that do something else, which they called the pizza. "
        "Here one knob, how much the model may use its attention, moves it from the pizza toward the clock. It turns out to be a gradual slide rather than a switch.")

FACTS = [("n_runs", "training runs"), ("min_acc", "lowest test accuracy, any run"),
         ("pizza_alpha", "pizza by the paper's rule"), ("gs1", "gradient symmetry at α = 1")]

EXTRA_JS = r"""
window.EXTRA_K = (() => {
  const R = D.runs, mean = xs => xs.reduce((s, x) => s + x, 0) / xs.length;
  const alphas = [...new Set(R.map(r => r.alpha))].sort((a, b) => a - b);
  const pz = alphas.filter(a => R.filter(r => r.alpha === a).every(r => r.algorithm === "pizza"));
  const rng = (xs, d) => { const lo = Math.min(...xs), hi = Math.max(...xs); return lo.toFixed(d) === hi.toFixed(d) ? lo.toFixed(d) : `${lo.toFixed(d)}–${hi.toFixed(d)}`; };
  const at = a => R.filter(r => r.alpha === a);
  return {
    pizza_alpha: pz.length ? (pz.length === 1 ? `α = ${pz[0]} only` : `α ≤ ${pz[pz.length - 1]}`) : "none",
    gs1: rng(at(1).map(r => r.grad_symmetry_random_c), 2), di1: rng(at(1).map(r => r.distance_irrelevance), 2),
    gs025: rng(at(0.25).map(r => r.grad_symmetry_random_c), 3), di025: rng(at(0.25).map(r => r.distance_irrelevance), 2),
    di0: rng(at(0).map(r => r.distance_irrelevance), 2),
  };
})();
"""

BODY = r"""
<section>
  <p class="eyebrow">1 · Two algorithms</p>
  <h2>The clock and the pizza</h2>
  <div class="col">
    <p>Both algorithms start the same way: each number a becomes a point on a circle at angle w·a, for a few frequencies w = 2πk/p. They differ in how they combine the two inputs.</p>
    <p><b>Clock.</b> Multiply the two rotations, which adds the angles: cos(w(a+b)) and sin(w(a+b)) come out of the angle-addition identities. Each candidate answer c then gets logit cos(w(a+b−c)), which peaks at the right answer equally strongly for every input pair. Entry 01's model did this.</p>
    <p><b>Pizza.</b> Add the two points instead of multiplying them. Two unit vectors at angles w·a and w·b sum to a vector pointing at the average angle w(a+b)/2, with length 2|cos(w(a−b)/2)|. The direction says which slice of the pizza the answer lies in, and the length makes the model's confidence depend on how far apart a and b are. A network can only go this way cheaply if it sees the two inputs mostly through their sum.</p>
  </div>
  <div class="eq">clock: logit(c) ∝ cos(w(a + b − c))<br>pizza: logit(c) ∝ |cos(w(a − b)/2)| · cos(w(a + b − c)), roughly</div>
</section>

<section>
  <p class="eyebrow">2 · The knob and the measurements</p>
  <h2>Mixing learned attention with uniform attention</h2>
  <div class="col">
    <p>The model is entry 01's one-layer transformer, trained on (a + b) mod <span data-k="p"></span> with 80% of all pairs, and an attention rate α added as in Zhong et al.: the attention pattern is α times the learned pattern plus (1 − α) times uniform attention over the three positions. At α = 1 this is ordinary attention. At α = 0 the model sees the two numbers only through their sum, which is what the pizza needs.</p>
    <p>Two measurements from the paper tell the algorithms apart:</p>
    <p><b>Gradient symmetry.</b> The cosine similarity between the gradient of a logit with respect to a's embedding and with respect to b's, averaged over input pairs and candidate answers. A model that only sees E<sub>a</sub> + E<sub>b</sub> scores exactly 1. Zhong et al. measured 0.99 for their pizza model and 0.33 for their clock.</p>
    <p><b>Distance irrelevance.</b> The average spread of the correct-answer logit among pairs with the same difference a − b, divided by its spread over all pairs. The clock ignores a − b, so this is near 1; the pizza's confidence follows a − b, so it is lower. They measured 0.85 for their clock and 0.17 for their pizza, and call a model a pizza when gradient symmetry is above 0.98 and distance irrelevance below 0.6.</p>
  </div>
</section>

<section>
  <p class="eyebrow">3 · Result</p>
  <h2>A gradual slide, not a switch</h2>
  <div class="col">
    <p>Every model learned the task perfectly. As α goes up, both measurements move steadily toward the clock. By the paper's rule, only the uniform-attention models count as pizzas (<span data-k="pizza_alpha"></span>): with any learned attention, gradient symmetry falls below 0.98, to <span data-k="gs025"></span> at α = 0.25.</p>
    <p>The rule hides how gradual it is. At α = 0.25 distance irrelevance is still <span data-k="di025"></span>, as low as the uniform-attention models (<span data-k="di0"></span>), so those models behave much like pizzas even though they fail the symmetry test. At the other end, the full-attention models lean clearly toward the clock but are less extreme than the paper's clock model: gradient symmetry <span data-k="gs1"></span> against their 0.33, distance irrelevance <span data-k="di1"></span> against their 0.85.</p>
    <p>The natural reading is that these models run a mixture of the two algorithms, with the mix shifting toward the clock as attention grows. Zhong et al. report the same kind of thing: networks that learn several solutions in parallel.</p>
  </div>
  <div class="fig"><div id="diagPlot" class="plot" style="height:360px"></div></div>
  <p class="cap">Each dot is one trained model, colored from α = 0 (orange) to α = 1 (blue). Gray crosses are the two reference models from Zhong et al. The shaded corner is where their rule calls a model a pizza.</p>
</section>

<section>
  <p class="eyebrow">4 · What the difference looks like</p>
  <h2>Same circles, different readout</h2>
  <div class="col">
    <p>Distance irrelevance compares two kinds of spread, and plotting every input pair shows them directly. Each dot below is one pair (a, b), placed by its difference a − b and by how confident the model is in the right answer. With uniform attention, pairs with the same difference sit in tight columns: knowing a − b tells you most of how confident the model will be, which is the pizza's signature. With full attention the columns are wider, because the confidence also depends on things other than a − b.</p>
    <p>In both models the overall swing is small, a few percent around the average. Each model uses several frequencies, and the weak spots of one are covered by the others.</p>
  </div>
  <div class="pair">
    <div class="fig"><h3>α = 1, full attention · distance irrelevance <span id="diClock"></span></h3><div id="stripClock" class="plot"></div></div>
    <div class="fig"><h3>α = 0, uniform attention · distance irrelevance <span id="diPizza"></span></h3><div id="stripPizza" class="plot"></div></div>
  </div>
  <p class="cap">Correct-answer logit for each of the 3,481 input pairs, divided by its average (seed 0, so both models start from the same initialization). The dark line is the mean at each difference. Dots are spread slightly sideways so they don't hide each other.</p>
  <div class="pair">
    <div class="fig"><h3>Embedding circle, α = 1 (frequency <span id="freqClock"></span>)</h3><div id="circClock" class="plot small"></div></div>
    <div class="fig"><h3>Embedding circle, α = 0 (frequency <span id="freqPizza"></span>)</h3><div id="circPizza" class="plot small"></div></div>
  </div>
  <p class="cap">Token embeddings projected onto the cosine and sine directions of each model's strongest frequency. Both models put the numbers on a circle; what differs is how the rest of the network combines two points on it.</p>
</section>

<section>
  <p class="eyebrow">5 · All runs</p>
  <h2>Numbers for every model</h2>
  <div class="tbl"><table>
    <thead><tr><th style="text-transform:none">α</th><th>Test accuracy</th><th>Gradient symmetry</th><th>Distance irrelevance</th><th>Paper's rule</th><th>Strongest frequencies</th></tr></thead>
    <tbody id="alphaRows"></tbody>
  </table></div>
  <p class="cap">Two seeds per row, separated by "·". Each seed has its own data split and initialization, which is why the two seeds favor different frequencies.</p>
</section>

<section>
  <p class="eyebrow">Setup and limits</p>
  <h2>How this was run</h2>
  <div class="tbl"><table><tbody>
    <tr><th>Task</th><td><span class="mono">[a, b, =] → (a + b) mod <span data-k="p"></span></span>, 80% of all pairs for training</td></tr>
    <tr><th>Model</th><td>Entry 01's transformer (1 layer, d_model 128, 4 heads, MLP 512, no LayerNorm) with attention = α · learned + (1 − α) · uniform</td></tr>
    <tr><th>Training</th><td>Full-batch AdamW, lr 1e-3, weight decay 1.0, until 1,500 epochs after test accuracy reaches 99.9% (at most 5,000)</td></tr>
    <tr><th>Measurements</th><td>Gradient symmetry over all input pairs with a random candidate answer each; distance irrelevance from the raw correct-answer logit</td></tr>
    <tr><th>Runs</th><td>α ∈ {0, 0.25, 0.5, 0.75, 1} × 2 seeds</td></tr>
  </tbody></table></div>
  <p class="col"><b>Limits.</b> Two seeds per setting. At α = 0 gradient symmetry is exactly 1 by construction, so it can only discriminate for α &gt; 0. The architecture differs from Zhong et al.'s, and they report that wider linear layers push models toward the pizza; this model's 512-unit MLP may be why its full-attention runs are less clock-like than theirs. They also vary width and depth and find non-circular algorithms; this entry varies attention only.</p>
  <pre class="code">cd entries/03-clock-or-pizza
python train.py       # 10 runs
python analyze.py     # results/summary.json + clock_or_pizza.png
python build_page.py</pre>
</section>
"""

REFERENCES = ("References: Zhong, Liu, Tegmark &amp; Andreas (2023), The clock and the pizza: two stories in mechanistic explanation of neural networks; "
              "Nanda et al. (2023), Progress measures for grokking via mechanistic interpretability.")
